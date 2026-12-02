"""Kokoro v1.0's front end: eSpeak NG `en-gb` phonemes and Kokoro's token table.

The table is the vocabulary of the pinned Kokoro export (aula's `packages/aula-narration/src/model.ts`).
Id 0 (`$`) is the pad token that Kokoro puts at both ends of each batch. Stress marks, spaces and
punctuation are tokens too, each with a duration.
"""

import json
import re
import threading
from pathlib import Path

VOCAB_JSON = Path(__file__).with_name("kokoro_vocab.json")
VOCAB: dict[str, int] = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
VOCAB_SIZE = max(VOCAB.values()) + 1
PAD = 0
# Vowels of Kokoro's British phonemes, with its diphthong letters (A eɪ, I aɪ, O oʊ, Q əʊ, W aʊ, Y ɔɪ).
VOWELS = set("aeiouɑɐɒæɔəɚɛɜɪʊʌᵻɨøœɤɯᵊAIOQWY")
VOWEL_IDS = sorted(VOCAB[v] for v in VOWELS if v in VOCAB)


def tokenize(phonemes: str) -> list[int]:
    """Token ids of `phonemes`, without the pads; symbols outside the table are dropped."""
    return [VOCAB[p] for p in phonemes if p in VOCAB]


# English text to Kokoro phonemes, near to how aula reads it at run time: a port of aula's
# `packages/aula-narration/src/phonemize.ts` (`readNumbers` and `britishPhonemizer`). It follows
# kokoro-onnx's `Tokenizer.phonemize(text, "en-gb")`: eSpeak NG with stress marks, the punctuation
# kept in place, and only the phonemes in the table. Numbers are read whole first.
#
# The data pipeline does not use this port: it gets its token ids from aula's own code
# (aula_text.py). The port's eSpeak NG build stresses some short words before a mark differently
# (2% of the training texts, issue #15). Use it only for estimates and tests.

_MARKS = ';:,!?¡¿—…"«»“”(){}[]'
# A full stop is punctuation, but not a decimal point between digits.
_PUNCTUATION = re.compile(r"(?:\s*(?:[" + re.escape(_MARKS) + r"]|\.(?!\d)|(?<!\d)\.)+\s*)+")
_CURRENCIES = {"$": ("dollar", "dollars"), "€": ("euro", "euros"), "£": ("pound", "pounds")}
_AMOUNT = re.compile(r"([$€£])?(\d{1,3}(?:,\d{3})+(?!\d)|\d+)(\.\d+)?(\s+(?:thousand|million|billion|trillion)\b)?")


def read_numbers(text: str) -> str:
    """`text` with each number read as one: no thousands separators, and the currency after the
    number ("$250,000" is "250000 dollars"), as eSpeak NG reads it."""

    def replace(match: re.Match) -> str:
        sign, whole, decimals, scale = match.group(1), match.group(2), match.group(3) or "", match.group(4) or ""
        number = whole.replace(",", "") + decimals + scale
        names = _CURRENCIES.get(sign) if sign else None
        if not names:
            return number
        return f"{number} {names[0] if number == '1' else names[1]}"

    return _AMOUNT.sub(replace, text)


_espeak_lock = threading.Lock()
_backend = None


def _espeak(text: str) -> str:
    """eSpeak NG `en-gb` phonemes of `text` (a piece with no punctuation), with stress marks."""
    global _backend
    with _espeak_lock:
        if _backend is None:
            import espeakng_loader
            from phonemizer.backend import EspeakBackend
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            _backend = EspeakBackend("en-gb", with_stress=True, preserve_punctuation=False)
        return " ".join(_backend.phonemize([text], strip=True)[0].split())


def phonemize(text: str) -> str:
    """Kokoro phonemes of English text, as aula's British narrators read it."""
    pieces: list[str] = []
    at = 0
    trimmed = read_numbers(text.strip())
    for match in _PUNCTUATION.finditer(trimmed):
        if match.start() > at:
            pieces.append(_espeak(trimmed[at : match.start()]))
        pieces.append(match.group(0))
        at = match.end()
    if at < len(trimmed):
        pieces.append(_espeak(trimmed[at:]))
    return "".join(p for p in "".join(pieces) if p in VOCAB).strip()
