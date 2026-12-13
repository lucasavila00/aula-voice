"""The Whisper screen: transcribe each clip and measure its word error rate against its text.

The comparison (the data screen and the gate's word error rate use the same one):

- **Raw:** both texts go through Whisper's normalizer. English uses the English normalizer (lower
  case, no punctuation, numbers as digits, British and American spellings made the same), so
  "$250,000" and "250,000 dollars" match. Portuguese uses Whisper's basic normalizer
  (`tokenizer.basic_normalize`). Curly quotes are made plain first.
- **Fixed** (the screen and the gate use it): the raw rules, and also
  1. brackets become commas first, because Whisper's normalizer deletes the words between brackets;
  2. a run of two or more single letters becomes one word, on both sides ("s v g" and "svg");
  3. camelCase and PascalCase names become words ("splitTime" and "split time");
  4. a run of numbers with points becomes one stream of digits ("9.10.12" and "9.1, 0.1.2");
  5. "the 16th of" becomes "16" ("the 16th of September" and "16 September");
  6. a full stop right before a letter (".svg", "index.ts") becomes the word "dot", on both sides:
     Whisper writes ".SVG" for the spoken "dot s v g";
  7. a few names that Whisper does not know: when the text holds the name, the words that Whisper
     writes for it become the name ("aller" or "all or" for "aula").

`NORMALIZATION` names the English version. It is in each English shard's settings and in each
report, so a change to the rules makes the shards again. Portuguese uses `NORMALIZATION_PT`:
the same fixed rules, and Whisper's basic normalizer. The English name stays `fixed-2`.

A clip is refused above 15% word error rate. A text of fewer than 7 words may have one error
(one error in 6 words is 17%).

Short clips (issue #111): a word error rate is not a good measure of one or two words, and one
error in one word is the whole text. With `exact_words` N > 0, a text of N words or fewer must match
the transcript exactly, after the same fixed comparison: no error. A longer text keeps the rule above.
"""

import re
from collections.abc import Callable

import numpy as np

from .pins import (
    LANGUAGE_EN,
    LANGUAGE_PT,
    WHISPER_LANGUAGE_PT,
    WHISPER_PT_REPO,
    WHISPER_PT_REVISION,
    WHISPER_REPO,
    WHISPER_REVISION,
)

NORMALIZATION = "fixed-2"  # change it with any change to the English rules: the shards are made again
# Portuguese: the same fixed rules, Whisper's basic normalizer, language pt, and the numbers, percents,
# amounts in reais and units as words (spell_pt_numbers). A new name, so an English shard keeps the
# hash of fixed-2.
NORMALIZATION_PT = "fixed-pt-2"
SAMPLE_RATE = 16000
MAX_WER = 0.15
SHORT_WORDS = 7  # a reference shorter than this may have one word error
# Whisper's normalizer keeps "ma'am" whole but splits "ma’am": make the quotes plain first.
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
BRACKETS = str.maketrans({b: ", " for b in "()[]{}"})
# A name, and the words that Whisper writes for it (after the normalizer). Keep this small.
NAMES = {
    "aula": ("aller", "auler", "aulla", "ola", "all or"),
}
LETTER = re.compile(r"^[a-z]$")
DOT = re.compile(r"\.(?=[A-Za-z])")
# A lower-case letter after a letter, then a capital and a lower-case letter: "splitTime", "GoTest",
# not "kHz".
CAMEL = re.compile(r"(?<=[A-Za-z][a-z])(?=[A-Z][a-z])")
# A run of numbers with points, apart only by spaces or commas: "9.10.12" or "9.1, 0.1.2".
NUMBERS = re.compile(r"\d+(?:\.\d+)*(?:[ ,]+\d+(?:\.\d+)*)*")
ORDINAL_DATE = re.compile(r"\bthe (\d+)(?:st|nd|rd|th) of ", re.IGNORECASE)
PT_CURRENCY = re.compile(r"R\$\s*(\d+)(\s+(?:mil|milhão|milhões|bilhão|bilhões))?")
PT_NUMBER = re.compile(r"(\d+)(?:,(\d+))?(\s*%)?")
PT_UNITS = {"kHz": "quilohertz", "MHz": "megahertz", "GHz": "gigahertz", "Hz": "hertz", "kcal": "quilocalorias"}
PT_UNIT = re.compile(r"(?<=\d)\s*(" + "|".join(PT_UNITS) + r")\b")
PT_ONES = ["", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove"]
PT_TEENS = ["dez", "onze", "doze", "treze", "quatorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"]
PT_TENS = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"]
PT_HUNDREDS = ["", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos",
               "oitocentos", "novecentos"]


def pt_under_thousand(n: int) -> str:
    """1 to 999 in Portuguese: "cem", "cento e um", "duzentos e trinta e quatro"."""
    if n == 100:
        return "cem"
    hundreds, rest = divmod(n, 100)
    parts = [PT_HUNDREDS[hundreds]] if hundreds else []
    if 0 < rest < 10:
        parts.append(PT_ONES[rest])
    elif 10 <= rest < 20:
        parts.append(PT_TEENS[rest - 10])
    elif rest >= 20:
        tens, ones = divmod(rest, 10)
        parts.append(PT_TENS[tens] + (f" e {PT_ONES[ones]}" if ones else ""))
    return " e ".join(p for p in parts if p)


def pt_cardinal(n: int) -> str:
    """A whole number in Portuguese words: "zero", "vinte e quatro", "mil e cinquenta", "dois milhões"."""
    if n == 0:
        return "zero"
    words = ""
    for scale, one, many in ((10**9, "bilhão", "bilhões"), (10**6, "milhão", "milhões")):
        count, n = divmod(n, scale)
        if count:
            piece = f"{pt_cardinal(count)} {one if count == 1 else many}"
            words = piece if not words else f"{words} {piece}"
    thousands, n = divmod(n, 1000)
    if thousands:
        piece = "mil" if thousands == 1 else f"{pt_cardinal(thousands)} mil"
        words = piece if not words else f"{words} {piece}"
    if n:
        piece = pt_under_thousand(n)
        if not words:
            words = piece
        else:
            words = f"{words} e {piece}" if n < 100 else f"{words} {piece}"
    return words


def spell_pt_numbers(text: str) -> str:
    """Numbers, percents, amounts in reais and units as Portuguese words, so that Whisper's digits and
    the words of the text compare equal: "24 kHz" is "vinte e quatro quilohertz", "60%" is "sessenta
    por cento", "R$ 200 mil" is "duzentos mil reais", "1,5" is "um vírgula cinco"."""
    text = PT_CURRENCY.sub(lambda m: f"{m.group(1)}{m.group(2) or ''} reais", text)

    def spell(m: re.Match) -> str:
        words = pt_cardinal(int(m.group(1)))
        if m.group(2):
            words += f" vírgula {pt_cardinal(int(m.group(2)))}"
        if m.group(3):
            words += " por cento"
        return words

    text = PT_UNIT.sub(lambda m: f" {PT_UNITS[m.group(1)]}", text)
    return PT_NUMBER.sub(spell, text)


def digit_stream(match: re.Match) -> str:
    """A run of numbers with points as one stream of digits; a run with no point stays."""
    span = match.group(0)
    if not re.search(r"\d\.\d", span):
        return span
    return re.sub(r"\D", "", span)


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def refused(errors: int, words: int, exact_words: int = 0) -> bool:
    """The screen's rule: more than 15% of the words wrong, but one error in a short text is allowed.
    A text of `exact_words` words or fewer must have no error (0: no such rule)."""
    if words <= exact_words:
        return errors > 0
    if words < SHORT_WORDS and errors <= 1:
        return False
    return errors > MAX_WER * max(words, 1)


def join_letters(words: list[str]) -> list[str]:
    """A run of two or more single letters as one word: ["dot", "s", "v", "g"] is ["dot", "svg"]."""
    out, run = [], []
    for word in [*words, ""]:
        if LETTER.match(word):
            run.append(word)
            continue
        out.extend(["".join(run)] if len(run) > 1 else run)
        run = []
        if word:
            out.append(word)
    return out


def replace_words(words: list[str], variants: list[list[str]], name: str) -> list[str]:
    """`words`, with each run of words that is one of `variants` replaced by `name`."""
    out, i = [], 0
    while i < len(words):
        for variant in sorted(variants, key=len, reverse=True):
            if words[i : i + len(variant)] == variant:
                out.append(name)
                i += len(variant)
                break
        else:
            out.append(words[i])
            i += 1
    return out


class Normalizer:
    """The comparison of a text and a transcript. `english` is Whisper's normalizer: the English
    one, or the basic one for Portuguese. `version` is `fixed-2` for English."""

    version = NORMALIZATION

    def __init__(
        self,
        english: Callable[[str], str],
        version: str | None = None,
        spell: Callable[[str], str] | None = None,
    ):
        self.english = english
        self.spell = spell
        if version is not None:
            self.version = version

    def raw(self, text: str) -> list[str]:
        return self.english(text.translate(QUOTES)).split()

    def fixed(self, text: str) -> list[str]:
        text = NUMBERS.sub(digit_stream, text.translate(QUOTES).translate(BRACKETS))
        text = ORDINAL_DATE.sub(r"\1 ", text)
        if self.spell is not None:
            text = self.spell(text)
        text = CAMEL.sub(" ", DOT.sub(" dot ", text))
        return join_letters(self.english(text).split())

    def pair(self, reference: str, heard: str) -> tuple[list[str], list[str]]:
        """The fixed words of the reference and of the transcript, with the known names mapped."""
        ref, hyp = self.fixed(reference), self.fixed(heard)
        for name, heard_as in NAMES.items():
            if name in ref:
                # A variant that the text itself holds ("all or" in "all or most") is not the name.
                variants = [v.split() for v in heard_as if f" {v} " not in f" {' '.join(ref)} "]
                hyp = replace_words(hyp, variants, name)
        return ref, hyp

    def compare(self, reference: str, heard: str) -> dict:
        """Errors and words, raw and fixed."""
        raw = self.raw(reference), self.raw(heard)
        fixed = self.pair(reference, heard)
        return {
            "words": len(fixed[0]),
            "errors": edit_distance(*fixed),
            "raw_words": len(raw[0]),
            "raw_errors": edit_distance(*raw),
        }


class Whisper:
    def __init__(self, device: str = "cuda", language: str | None = None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging

        logging.set_verbosity_error()
        logging.disable_progress_bar()

        self.torch = torch
        self.device = device
        self.language = language or LANGUAGE_EN
        # English: whisper-small.en, the English normalizer, no language on generate.
        # Portuguese: whisper-small, the basic normalizer, language pt, task transcribe.
        self.portuguese = self.language == LANGUAGE_PT
        self.repo = WHISPER_PT_REPO if self.portuguese else WHISPER_REPO
        self.revision = WHISPER_PT_REVISION if self.portuguese else WHISPER_REVISION
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(self.repo, revision=self.revision)
        if self.portuguese:
            self.normalizer = Normalizer(
                self.processor.tokenizer.basic_normalize, version=NORMALIZATION_PT, spell=spell_pt_numbers
            )
        else:
            self.normalizer = Normalizer(self.processor.tokenizer.normalize)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(self.repo, revision=self.revision, dtype=self.dtype)
            .to(device)
            .eval()
        )

    def generate_options(self) -> dict:
        """The language arguments of `generate`. English passes none."""
        if not self.portuguese:
            return {}
        return {"language": WHISPER_LANGUAGE_PT, "task": "transcribe"}

    def normalize(self, text: str) -> list[str]:
        """The raw words (Whisper's normalizer only)."""
        return self.normalizer.raw(text)

    def transcribe(self, waves: list[np.ndarray], sample_rate: int) -> list[str]:
        import librosa

        audio = [librosa.resample(w, orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type="soxr_hq") for w in waves]
        inputs = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True
        )
        with self.torch.inference_mode():
            tokens = self.model.generate(
                inputs.input_features.to(self.device, self.dtype),
                attention_mask=inputs.attention_mask.to(self.device),
                num_beams=1,
                do_sample=False,
                max_new_tokens=200,
                **self.generate_options(),
            )
        decoded = self.processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return [t.strip() for t in decoded]

    def screen(self, waves: list[np.ndarray], texts: list[str], sample_rate: int) -> list[tuple[str, dict]]:
        """The transcript of each clip, and its comparison with its text (see `Normalizer.compare`)."""
        heard = self.transcribe(waves, sample_rate)
        return [(h, self.normalizer.compare(t, h)) for h, t in zip(heard, texts)]
