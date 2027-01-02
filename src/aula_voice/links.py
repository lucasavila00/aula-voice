"""Where a word ends in a vowel and the next one starts with a vowel ("the end"), a voice can stop between the two, and that sounds like two recordings.

Such a link is smooth in a take when the voice goes on through it, and the loudness has no deep dip there. It is measured on the curves, so the rule is the
same for the takes of a voice and for the recordings of its teacher (aula_voice.align).
"""

import math

import torch

from .config import Config
from .text import VOCAB, VOWEL_IDS

DIP = 6.0   # dB: a deeper dip between the two vowels is a stop
DECIBELS = 20 / math.log(10) * Config.energy_scale   # a unit of the energy of a take
NEAR = 5, 4   # frames before and after the start of the second word
SPACE, STRESS, VOWELS = VOCAB[" "], frozenset(VOCAB[mark] for mark in "ˈˌ"), frozenset((*VOWEL_IDS, VOCAB["ː"]))


def links(tokens):
    """[(the first token of the vowel that ends a word, the space after it, the token after the vowel that starts the next word)]. A diphthong is one vowel."""
    out = []
    for space in (place for place, token in enumerate(tokens) if token == SPACE):
        first, after = space, space + 1
        while tokens[first - 1] in VOWELS:
            first -= 1
        while tokens[after] in STRESS:
            after += 1
        end = after
        while tokens[end] in VOWELS:
            end += 1
        if first < space and end > after:
            out.append((first, space, end))
    return out


def smooth(takes, tokens, lengths):
    """[takes]: does each take [takes, frames, 3: pitch, voicing, energy] go on through all its links? `lengths`: the whole frames of each token."""
    good, loud = torch.ones(len(takes), dtype=torch.bool), takes[..., 2].float() * DECIBELS
    ends = [0, *torch.as_tensor(lengths).cumsum(0).tolist()]
    middle = lambda first, last: loud[:, first:max(first + 1, last)].quantile(0.5, dim=1)   # noqa: E731
    for places in links(tokens):
        first, space, end = (ends[place] for place in places)
        near = slice(max(first + 1, space - NEAR[0]), min(end - 1, space + NEAR[1]))
        one, two = space - first, end - space
        beside = torch.minimum(middle(first + one * 3 // 10, first + one * 65 // 100), middle(space + two * 35 // 100, space + two * 8 // 10))
        good &= (takes[:, near, 1] > 0).all(1) & (beside - loud[:, near].amin(1) <= DIP)
    return good
