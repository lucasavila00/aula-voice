"""How far the melody of a voice is from that of its teacher: the pitch from word to word.

Two takes of one text have different melodies, and that is no fault. So each take of the voice is compared with each take of the teacher, and then the
distance between two takes of one speaker is taken out. The rest (`excess`) is 0 when the voice chooses its melodies as the teacher does.
"""

from itertools import combinations, product

import torch

from .links import SPACE

LEAST = 3   # voiced frames of a word that has a pitch


def words(tokens, lengths, curves):
    """[words]: the mean pitch of each word, in the units of `curves` [frames, curves]. It is not a number for a word with almost no voice."""
    ends = [0, *torch.as_tensor(lengths).long().cumsum(0).tolist()]
    cuts = [1, *(place + 1 for place, token in enumerate(tokens) if token == SPACE), len(tokens)]
    said = [curves[ends[first]:ends[min(after, len(tokens) - 1)]].float() for first, after in zip(cuts, cuts[1:])]
    voiced = [row[row[:, 1] > 0, 0] for row in said]
    return torch.stack([row.mean() if len(row) >= LEAST else torch.tensor(torch.nan) for row in voiced])


def distance(pairs):
    """The mean distance of two takes [words]: the root mean square over the words, without the difference of their levels."""
    away = [(one - two)[~(one - two).isnan()] for one, two in pairs]
    return sum(float(row.std(correction=0)) for row in away if len(row) > 1) / max(1, sum(len(row) > 1 for row in away))


def excess(voice, teacher):
    """The distance of the takes of the voice from those of the teacher, less the mean distance of two takes of one of them."""
    return distance(product(voice, teacher)) - (distance(combinations(voice, 2)) + distance(combinations(teacher, 2))) / 2
