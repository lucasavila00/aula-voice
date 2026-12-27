"""How lively a reading is: how much the pitch level changes from word to word (Config.lively)."""

import math

import torch

from .text import VOCAB

BREAKS = {VOCAB[mark] for mark in "$;:,.!?—…\"()“” -" if mark in VOCAB}   # what is not a part of a word
FRAMES, WORDS = 6, 5   # a word counts with 6 voiced frames, and a clip with 5 such words


def liveliness(tokens, durations, pitch, voicing):
    """The standard deviation of the mean pitch of the words, in semitones, or None for a clip with too few words.
    `pitch` is log F0 of each frame."""
    levels, first = [], None
    ends = durations.cumsum(0).tolist()
    for token, start, end in zip([*tokens.tolist(), min(BREAKS)], [0, *ends], [*ends, ends[-1]]):
        if token not in BREAKS:
            first = start if first is None else first
        elif first is not None:
            word = pitch[first:start][voicing[first:start] > 0.5]
            if len(word) >= FRAMES:
                levels.append(word.mean())
            first = None
    return float(torch.stack(levels).std(correction=0)) * 12 / math.log(2) if len(levels) >= WORDS else None


def scores(values):
    """The liveliness of all the clips of a set as numbers with the mean 0 and the standard deviation 1. A clip with None has 0."""
    known = torch.tensor([value for value in values if value is not None])
    mean, scale = known.mean(), known.std()
    return torch.tensor([0.0 if value is None else float((value - mean) / scale) for value in values]), float(mean), float(scale)
