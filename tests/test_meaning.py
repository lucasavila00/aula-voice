"""The words of a text for the phonemes of the G2P (aula_voice.meaning)."""

from collections import Counter

import torch

from aula_voice.g2p.states import carry
from aula_voice.meaning import of_span, places


def test_places():
    # "a hundred-one." is "ə hˈʌndɹəd ənd-wˈʌn.": the G2P adds a word at the end of "hundred".
    text, count = "a hundred-one.", Counter()
    given = [("ə", 0), (" ", 1), *((s, 2) for s in "hˈʌndɹəd"), (" ", 8), *((s, 8) for s in "ənd"), ("-", 9), *((s, 10) for s in "wˈʌn"), (".", 13)]
    ipa, spans = places(text, [(s, n) for n, (s, _) in enumerate(given)], torch.arange(len(given)), torch.tensor([at for _, at in given]), count)
    assert ipa == "ə hˈʌndɹəd ənd-wˈʌn."
    assert [span and text[slice(*span)] for span in spans] == ["a", None, *["hundred"] * 8, None, *["hundred"] * 3, "-", *["one"] * 4, "."]
    assert count["words of the G2P"] == 4 and not any(count[name] for name in count if name != "words of the G2P")


def test_of_span():
    pieces, values, count = [(0, 3), (3, 7), (8, 9)], torch.tensor([[1.0], [3.0], [9.0]]), Counter()
    assert of_span((0, 7), pieces, values, count) == 2 and not count
    assert of_span((7, 8), pieces, values, count) == 0 and count["places with no piece of the model"] == 1


def test_a_word_after_an_opening_mark_has_its_own_states():
    # The G2P gives "¿" and "¡", and the voice has no token for them.
    read, said, count = "sˈi, ¿la kˈasa? ¡nˈo!", "sˈi, la kˈasa? nˈo!", Counter()
    states = torch.arange(len(read)).float()[:, None]
    assert carry(read, states, said, count)[:, 0].tolist() == [at for at, symbol in enumerate(read) if symbol not in "¿¡"]
    assert not count["words with other phonemes"] and not count["spaces and marks with 0"]
