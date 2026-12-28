"""The states of the G2P for the tokens of a clip (aula_voice.g2p.states)."""

from collections import Counter

import torch

from aula_voice.g2p.states import carry


def test_each_token_gets_the_states_of_its_sound_or_of_its_word():
    old, new = "ðə rˈɛd kˈæt, sˈæt.", "ðə rˈiːd kˈæt-sˈæt."
    count = Counter()
    states = torch.arange(1.0, len(old) + 1)[:, None]
    got = carry(old, states, new, count)[:, 0].tolist()
    assert got[:3] == [1, 2, 3]
    assert got[3:8] == [sum(range(4, 8)) / 4] * 5   # "read" with another sound: the mean of the word
    assert got[8:13] == [8, 9, 10, 11, 12]
    assert got[13] == 0   # a hyphen where the G2P has a comma and a space
    assert got[14:] == [15, 16, 17, 18, 19]
    assert count["words with other phonemes"] == 1 and count["words with the same phonemes"] == 3 and count["spaces and marks with 0"] == 1

    assert carry("æ bˈiː", states[:6], "æ", Counter())[:, 0].tolist() == [1]
    count = Counter()
    assert carry("æ", states[:1], "æ bˈiː", count)[1:].eq(0).all() and count["words that the G2P does not have"] == 1
