"""The LLM label script, with a fake LLM."""

import importlib.util
import json
from pathlib import Path

import pytest

from aula_voice.g2p.sentences import label

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("g2p_label", ROOT / "scripts" / "g2p_label.py")
g2p_label = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g2p_label)


def entry(*readings):
    return {"readings": [{"ipa": ipa, "pos": ["noun"], "gloss": gloss} for ipa, gloss in readings], "sure": True,
            "derived": False}


DICTIONARY = {
    "bass": entry(("bˈeɪs", "low sounds"), ("bˈæs", "a fish")), "sat": entry(("sˈæt", "")), "swam": entry(("swˈæm", "")),
    "twenty": entry(("twˈɛnti", "")), "cats": entry(("kˈæts", "")),
}


@pytest.fixture
def folder(tmp_path):
    def rows(name, lines):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")

    rows("unsure", [{"text": text, "source": "tatoeba", "reasons": label(text, DICTIONARY).reasons}
                    for text in ("The bass sat.", "The bass swam.", "The 20 cats sat.")])
    rows("train", [{"text": "The 20 cats.", "ipa": "ðə twˈɛnti kˈæts.", "source": "digits"}])
    g2p_label.plan(tmp_path, DICTIONARY)
    return tmp_path


def answer(folder, choose):
    with (folder / "label" / "answers.jsonl").open("w", encoding="utf-8") as stream:
        for batch in g2p_label.read(folder / "label" / "batches.jsonl"):
            lines = [f"{n}. {choose(question)}" for n, question in enumerate(batch["questions"], 1)]
            stream.write(json.dumps({"id": batch["id"], "model": "fake", "answer": "\n".join(lines)}) + "\n")
    g2p_label.accept(folder, DICTIONARY)
    return {row["text"]: row["ipa"] for row in g2p_label.read(folder / "label" / "labelled.jsonl")}


def test_right_answers_make_labels(folder):
    found = answer(folder, lambda q: "twenty" if q["kind"] == "written" else "A")
    assert found["The 20 cats sat."] == "ðə twˈɛnti kˈæts sˈæt."


def test_wrong_controls_refuse_the_kind_of_question(folder):
    assert "The 20 cats sat." not in answer(folder, lambda q: "cats" if q["kind"] == "written" else "A")
    assert g2p_label.read(folder / "label" / "review.jsonl")


@pytest.mark.parametrize("text", ["20", "zorp", ""])
def test_a_written_answer_must_have_known_words(folder, text):
    assert "The 20 cats sat." not in answer(folder, lambda q: text if q["kind"] == "written" else "A")


def test_an_answer_in_another_form_is_dropped():
    assert g2p_label.parse("1. A\n2 B\n2 C\nThe answer is A\n9 A", 3) == {1: "A"}
