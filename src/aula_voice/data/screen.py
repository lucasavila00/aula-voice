"""The Whisper screen: transcribe each clip and measure its word error rate against its text.

The comparison (the data screen and the gate's word error rate use the same one):

- **Raw:** both texts go through Whisper's normalizer. English uses the English normalizer (lower
  case, no punctuation, numbers as digits, British and American spellings made the same), so
  "$250,000" and "250,000 dollars" match. Portuguese and Spanish use Whisper's basic normalizer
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
report, so a change to the rules makes the shards again. Portuguese uses `NORMALIZATION_PT` and
Spanish `NORMALIZATION_ES`: the same fixed rules, and Whisper's basic normalizer. The English
name stays `fixed-2` and the Portuguese one `fixed-pt-2`.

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
    LANGUAGE_ES,
    LANGUAGE_PT,
    WHISPER_ES_REPO,
    WHISPER_ES_REVISION,
    WHISPER_LANGUAGE_ES,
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
# Spanish: the same fixed rules, Whisper's basic normalizer, language es, and the numbers, percents,
# amounts in pesos and dollars and units as words (spell_es_numbers). Its own name, so the English
# and Portuguese hashes stay as they were.
NORMALIZATION_ES = "fixed-es-1"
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


ES_ONES = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]
ES_10_19 = ["diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho",
            "diecinueve"]
ES_20_29 = ["veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis",
            "veintisiete", "veintiocho", "veintinueve"]
ES_TENS = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
ES_HUNDREDS = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos",
               "setecientos", "ochocientos", "novecientos"]
# A Spanish number: groups of three digits joined by a dot ("24.000") or plain digits, and an
# optional decimal part after a comma ("1,5", "1.102,50"). A dot pattern that is not groups of
# three ("9.10.12") is not a number here: the digit stream of the fixed rules keeps it.
ES_TOKEN = r"\d{1,3}(?:\.\d{3})+|\d+"
ES_CURRENCY = re.compile(
    r"(US\$|\$)\s*(" + ES_TOKEN + r")(?:,(\d+))?"
    r"(\s+(?:mil\s+millones|millón|millones|billón|billones|mil))?",
    re.IGNORECASE,
)
ES_UNITS = {
    "hz": ("hercio", "hercios"),
    "khz": ("kilohercio", "kilohercios"),
    "mhz": ("megahercio", "megahercios"),
    "ghz": ("gigahercio", "gigahercios"),
    "kcal": ("kilocaloría", "kilocalorías"),
}
ES_NUMBER_UNIT = re.compile(
    r"(?<![\d.,])(" + ES_TOKEN + r")(?:,(\d+))?\s*(kHz|MHz|GHz|Hz|kcal)\b", re.IGNORECASE
)
ES_NUMBER = re.compile(r"(?<![\d.,])(" + ES_TOKEN + r")(?:,(\d+))?(\s*%)?(?![\d]|\.\d|,\d)")


def es_under_thousand(n: int) -> str:
    """1 to 999 in Spanish: "cien", "ciento uno", "doscientos treinta y cuatro"."""
    if n == 100:
        return "cien"
    hundreds, rest = divmod(n, 100)
    parts = [ES_HUNDREDS[hundreds]] if hundreds else []
    if rest:
        if rest < 10:
            parts.append(ES_ONES[rest])
        elif rest < 20:
            parts.append(ES_10_19[rest - 10])
        elif rest < 30:
            parts.append(ES_20_29[rest - 20])
        else:
            tens, ones = divmod(rest, 10)
            parts.append(ES_TENS[tens] + (f" y {ES_ONES[ones]}" if ones else ""))
    return " ".join(parts)


def es_cardinal(n: int) -> str:
    """A whole number in Spanish words: "cero", "veinticuatro", "mil cincuenta", "dos mil
    veintiséis", "un millón", "mil millones". The groups join with a space."""
    if n == 0:
        return "cero"
    if n < 1000:
        return es_under_thousand(n)
    pieces = []
    for scale, one, many in ((10**12, "billón", "billones"), (10**9, None, None), (10**6, "millón", "millones")):
        count, n = divmod(n, scale)
        if not count:
            continue
        if one is None:  # 10**9: "mil millones", with no "un" before "mil"
            pieces.append("mil millones" if count == 1 else f"{es_cardinal(count)} mil millones")
        else:
            pieces.append(f"{'un' if count == 1 else es_cardinal(count)} {one if count == 1 else many}")
    thousands, n = divmod(n, 1000)
    if thousands:
        pieces.append("mil" if thousands == 1 else f"{es_cardinal(thousands)} mil")
    if n:
        pieces.append(es_under_thousand(n))
    return " ".join(pieces)


def _es_number_words(integer: str, decimal: str | None) -> str:
    """A Spanish number token as words: "24.000" is "veinticuatro mil", "1,5" is "uno coma cinco"."""
    words = es_cardinal(int(integer.replace(".", "")))
    if decimal is not None:
        words += f" coma {es_cardinal(int(decimal))}"
    return words


def _es_is_one(integer: str, decimal: str | None) -> bool:
    return decimal is None and integer == "1"


def spell_es_numbers(text: str) -> str:
    """Numbers, percents, amounts and units in Spanish words, so that Whisper's digits and the
    words of the text compare equal. The words are the ones aula's Spanish rules say: `US$` is
    dollars ("US$ 20" is "veinte dólares", "US$ 1" is "uno dólar") and `$` is pesos ("$ 3,5
    millones" is "tres coma cinco millones de pesos"), as in aula's lexicon; a scale word goes
    before "de". A unit is singular only for one ("1 kHz" is "uno kilohercio", "24 kHz" is
    "veinticuatro kilohercios"); `kcal` is "kilocalorías". A thousands dot joins groups of three
    ("12.500" is "doce mil quinientos") and a comma is the decimal mark ("1,5" is "uno coma
    cinco", "60%" is "sesenta por ciento")."""
    def currency(m: re.Match) -> str:
        dollars = m.group(1).upper().startswith("US")
        one, more = ("dólar", "dólares") if dollars else ("peso", "pesos")
        words = _es_number_words(m.group(2), m.group(3))
        scale = m.group(4)
        if scale:
            scale = " ".join(scale.split())
            if words == "uno" and scale in ("millón", "billón"):
                words = "un"
            return f"{words} {scale} de {more}"
        return f"{words} {one if _es_is_one(m.group(2), m.group(3)) else more}"

    def unit(m: re.Match) -> str:
        one, more = ES_UNITS[m.group(3).lower()]
        word = one if _es_is_one(m.group(1), m.group(2)) else more
        return f"{_es_number_words(m.group(1), m.group(2))} {word}"

    def spell(m: re.Match) -> str:
        words = _es_number_words(m.group(1), m.group(2))
        return words + " por ciento" if m.group(3) else words

    text = ES_CURRENCY.sub(currency, text)
    text = ES_NUMBER_UNIT.sub(unit, text)
    return ES_NUMBER.sub(spell, text)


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
    one, or the basic one for Portuguese and Spanish. `version` is `fixed-2` for English."""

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
        text = text.translate(QUOTES).translate(BRACKETS)
        if self.spell is spell_es_numbers:
            # Spanish spells its numbers first: the digit stream would join "1.102,50" (a thousands
            # dot and a decimal comma) into 110250 and lose the comma. The Spanish spelling reads
            # both marks itself. English and Portuguese keep the old order, so their rules do not
            # change: the Portuguese spelling needs the stream first for its thousands dots.
            text = self.spell(text)
        text = NUMBERS.sub(digit_stream, text)
        text = ORDINAL_DATE.sub(r"\1 ", text)
        if self.spell is not None and self.spell is not spell_es_numbers:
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
        # Spanish: the same multilingual whisper-small at the same pinned revision, the basic
        # normalizer, language es, task transcribe.
        self.portuguese = self.language == LANGUAGE_PT
        self.spanish = self.language == LANGUAGE_ES
        if self.portuguese:
            self.repo, self.revision = WHISPER_PT_REPO, WHISPER_PT_REVISION
        elif self.spanish:
            self.repo, self.revision = WHISPER_ES_REPO, WHISPER_ES_REVISION
        else:
            self.repo, self.revision = WHISPER_REPO, WHISPER_REVISION
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(self.repo, revision=self.revision)
        if self.portuguese:
            self.normalizer = Normalizer(
                self.processor.tokenizer.basic_normalize, version=NORMALIZATION_PT, spell=spell_pt_numbers
            )
        elif self.spanish:
            self.normalizer = Normalizer(
                self.processor.tokenizer.basic_normalize, version=NORMALIZATION_ES, spell=spell_es_numbers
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
        if self.portuguese:
            return {"language": WHISPER_LANGUAGE_PT, "task": "transcribe"}
        if self.spanish:
            return {"language": WHISPER_LANGUAGE_ES, "task": "transcribe"}
        return {}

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
