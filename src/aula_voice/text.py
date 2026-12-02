"""Kokoro v1.0's token table. The phonemes come from aula's own text code (`aula tokens`, in
aula_text.py): misaki's British G2P with eSpeak NG, as Kokoro's own pipeline reads English.

The table is the vocabulary of the pinned Kokoro export (aula's `packages/aula-narration/src/model.ts`).
Id 0 (`$`) is the pad token that Kokoro puts at both ends of each batch. Stress marks, spaces and
punctuation are tokens too, each with a duration.
"""

import json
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
