"""The labels of the Portuguese and Spanish recordings in the symbols of the G2P (g2p/romance/espeak.py, data/romance.py)."""

import unicodedata

import numpy as np
import pytest
from aula_voice.data.romance import labels
from aula_voice.g2p.romance import espeak
from aula_voice.text import tokenize

# (language, the text, what the teacher read, our symbols for the same sounds)
SAID = [
    ("pt-BR", "Eu jogo o jogo.", "eʊ ʒˈɔɡʊ ʊ ʒˈoɡʊ.", "ew ʒˈɔɡʊ ʊ ʒˈoɡʊ."),
    ("pt-BR", "O filho da Itália.", "ʊ fˈiljʊ da itˈaljæ.", "ʊ fˈiʎʊ da itˈaljɐ."),
    # the teacher's own sound stays, also where eSpeak NG is wrong
    ("pt-BR", "É muito bom.", "ɛ mwˈiŋtʊ bˈoŋ.", "ɛ mwˈĩtʊ bˈõ."),
    ("pt-BR", "Quarenta e cinco leites.", "kwaɾˈAŋtæisˈiŋkʊ lˈAʧys.", "kwaɾˈẽtɐ i sˈĩkʊ lˈejʧɪs."),
    ("pt-BR", "O pão.", "ʊ pˈɐ̃ʊ̃.", "ʊ pˈɐ̃w̃."),
    ("es-419", "La ciudad abre.", "la sjuðˈad ˈaβɾe.", "la sjudˈad ˈabɾe."),
    ("es-419", "Un banco rojo.", "ˈum bˈaŋko rˈoxo.", "ˈun bˈanko rˈoxo."),
]


@pytest.mark.parametrize("code, text, read, ours", SAID)
def test_the_label_is_the_sound_that_the_teacher_read(code, text, read, ours):
    read, ours = (unicodedata.normalize("NFD", t) for t in (read, ours))  # the nasal mark is its own symbol
    durations = np.array([3, *range(2, 2 + len(tokenize(read))), 4], np.int16)
    found, ids, spread = labels({"id": "a", "text": text, "phonemes": read}, durations, code)
    assert found == ours
    assert ids.tolist() == [0, *tokenize(ours), 0]  # no symbol is lost
    assert spread.sum() == durations.sum() and spread.min() >= 1  # each frame of the audio has one symbol


def test_a_sound_with_no_symbol_leaves_the_clip_out():
    assert espeak.convert("pˈaɪθən", "pt-BR") is None


@pytest.mark.parametrize("code, text, ours", [
    ("pt-BR", "É muito simples não é", "ɛ mˈũj̃tʊ sĩplˈez — nˌɐ̃w̃ ɛ?"), ("pt-BR", "A mãe do meu filho sem gente", "a mˈɐ̃j̃ dʊ mˈew fˈiʎʊ, sẽj̃ ʒˈẽʧɪ…"), ("pt-BR", "Normalmente bom", "nˌɔrmawmˈẽʧɪ bˈõ."),
    ("es-419", "Los niños bien un banco", "los nˈiɲos bjˈen (ˈun bˈanko)."), ("es-419", "Es verdad el hielo es grande", "ˈes berdˈad, el ʝˈelo ˈes ɡɾˈande."),
])
def test_the_teacher_reads_our_symbols_as_we_mean_them(code, text, ours):
    ours = unicodedata.normalize("NFD", ours)
    read = espeak.teacher(ours, code)
    assert len(tokenize(read)) == len(read)  # each letter is in Kokoro's table
    assert espeak.text(espeak.convert(read, code, text.split())) == ours
