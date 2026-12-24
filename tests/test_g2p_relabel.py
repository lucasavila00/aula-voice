"""A labelled row gets the text that aula gives to the G2P, and keeps what its old label says."""

import pytest

from aula_voice.g2p.data import english

WORDS = {"cats": "kˈæts", "three": "θɹˈiː", "five": "fˈaɪv", "sat": "sˈæt", "point": "pˈɔɪnt", "one": "wˈʌn", "dot": "dˈɒt", "main": "mˈeɪn", "bass": "bˈeɪs|bˈæs",
         "dollars": "dˈɒləz", "km": "", "read": "ɹˈiːd|ɹˈɛd", "twenty": "twˈɛnti", "four": "fˈɔː", "seven": "sˈɛvən", "open": "ˈəʊpən"}
DICTIONARY = {word: {"readings": [{"ipa": ipa, "pos": ["noun"], "gloss": ""} for ipa in given.split("|")], "sure": True, "derived": False} for word, given in WORDS.items() if given}
STEP = english(DICTIONARY)


def row(text: str, ipa: str, **more) -> dict:
    return {"text": text, "ipa": ipa, "source": "x", **more}


@pytest.mark.parametrize(("old", "new"), [
    (("The 3 bass sat.", "ðə θɹˈiː bˈæs sˈæt."), ("The three bass sat.", "ðə θɹˈiː bˈæs sˈæt.")),  # the old label decides the open word
    (("Main.js sat.", "mˈeɪn dˈɒt ʤˌeɪˈɛs sˈæt."), ("Main dot J S sat.", "mˈeɪn dˈɒt ʤˌeɪˈɛs sˈæt.")),
])
def test_a_changed_text_has_a_new_label(old, new):
    out, _ = STEP.through([row(*old)])
    assert out == [row(*new)]


def test_each_sentence_is_a_row_and_a_word_with_no_answer_takes_its_sentence_out():
    out, counts = STEP.through([row("The cats sat. The 3 zorp sat. The 5 cats sat.", "ðə kˈæts sˈæt. ðə θɹˈiː zˈɔːp sˈæt. ðə fˈaɪv kˈæts sˈæt.")])
    assert [r["text"] for r in out] == ["The cats sat.", "The three zorp sat.", "The five cats sat."]
    assert STEP.through([row("The 3 bass.", "ðə θɹˈiː kˈæts.")])[1]["out: no certain label"] == 1


@pytest.mark.parametrize(("text", "why"), [
    ("Open 24/7.", "out: a digit or a sign that aula cannot read"), ("The @cats/main sat.", "out: a digit or a sign that aula cannot read"),
    ("Main dot j s sat.", "out: a form that aula does not write"), ("The cats sat at five pm.", "out: a form that aula does not write"),
])
def test_a_text_that_is_no_text_for_the_model_goes_out(text, why):
    out, counts = STEP.through([row(text, "any label")])
    assert out == [] and counts[why] == 1


def test_a_text_that_aula_gives_stays_as_it_is():
    rows = [row("The cats sat.", "any label"), row("cats", "kˈæts")]
    assert STEP.through(rows) == (rows, STEP.through(rows)[1])


def test_rows_that_differ_only_in_a_number_are_one_row():
    rows = [row("The 3 cats sat.", "ðə θɹˈiː kˈæts sˈæt."), row("The 5 cats sat.", "ðə fˈaɪv kˈæts sˈæt."), row("The 3 dollars.", "ðə θɹˈiː dˈɒləz.")]
    assert [r["text"] for r in STEP.through(rows)[0]] == ["The three cats sat.", "The three dollars."]
    assert len(STEP.test(rows)) == 3


def test_a_heteronym_keeps_its_place():
    old = row("$5. The bass sat.", "fˈaɪv dˈɒləz. ðə bˈæs sˈæt.", heteronyms=[["bass", "bˈæs", 3, ["bˈeɪs", "bˈæs"]]])
    assert STEP.test([old])[1]["heteronyms"] == [["bass", "bˈæs", 1, ["bˈeɪs", "bˈæs"]]]
