"""The texts that aula gives to the G2P."""

import pytest

from aula_voice.g2p.front import inputs, refuse


def test_the_model_gets_the_texts_of_aula():
    texts = ["D3.js  costs $5... Mr. Smith has Python 3.12.", "—", "See No. 5, e.g. the last."]
    assert inputs(texts, "en-GB") == [
        ["D three dot J S costs five dollars…", "Mr Smith has Python three point one two."],
        [],
        ["See number five, for example the last."],
    ]
    assert inputs(["São R$ 20. Já?"], "pt-BR") == [["São vinte reais.", "Já?"]]
    assert inputs(["¿Son 2? Sí."], "es-419") == [["¿Son dos?", "Sí."]]


def test_a_text_that_aula_does_not_give_is_an_error():
    refuse(["It has twenty bars.", "D three dot js"], "en")
    for text in ("It has 20 bars.", "One. Two.", "a & b"):
        with pytest.raises(SystemExit, match="1 texts"):
            refuse(["Fine.", text], "en")
