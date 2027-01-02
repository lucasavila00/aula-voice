"""A link of two vowels (aula_voice.links) and the melody of a voice against its teacher (aula_voice.melody)."""

import torch

from aula_voice import links, melody
from aula_voice.text import tokenize


def test_a_link_is_a_vowel_at_the_end_of_a_word_before_one_at_the_start_of_the_next():
    ids = [0, *tokenize("ðɪ ˈɒbʤɛkt ɡˈəʊz ˈəʊvə ðə tˈuː ˈɪnz."), 0]
    said = "$ðɪ ˈɒbʤɛkt ɡˈəʊz ˈəʊvə ðə tˈuː ˈɪnz.$"
    assert [(said[a:b], said[b:c]) for a, b, c in links.links(ids)] == [("ɪ", " ˈɒ"), ("uː", " ˈɪ")]


def test_a_take_with_no_voice_or_a_deep_dip_between_the_vowels_stops():
    ids = [0, *tokenize("ðɪ ˈɒb"), 0]
    lengths = torch.tensor([2, 4, 10, 1, 1, 10, 4, 2])
    takes = torch.stack((torch.zeros(3, 34), torch.ones(3, 34), torch.zeros(3, 34)), dim=-1)
    takes[1, 16:18, 1] = -1
    takes[2, 15:17, 2] = -7 / links.DECIBELS
    assert links.smooth(takes, ids, lengths).tolist() == [True, False, False]
    takes[:, 3, 1] = -1   # a consonant with no voice is no stop
    takes[2, 15:17, 2] = -5 / links.DECIBELS
    assert links.smooth(takes, ids, lengths).tolist() == [True, False, True]


def test_the_melody_is_the_pitch_of_the_words_and_not_the_level_of_the_take():
    ids, lengths = [0, *tokenize("ma na la"), 0], [2, 5, 5, 1, 5, 5, 1, 5, 5, 2]

    def take(*pitch):
        rows = [0] * 2 + [pitch[0]] * 11 + [pitch[1]] * 11 + [pitch[2]] * 12
        return melody.words(ids, lengths, torch.tensor([[value, 1.0, 0.0] for value in rows], dtype=torch.float32))

    one, other = take(3, 1, 2), take(1, 3, 2)
    assert one.tolist() == [3, 1, 2]
    assert melody.excess([one, one + 5], [one, one - 2]) == 0
    assert melody.excess([one, other], [one, other]) < melody.excess([other, other], [one, one])
