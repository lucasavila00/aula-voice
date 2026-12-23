"""The Claude label script, with a fake API."""

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace as N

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
    "tear": entry(("tˈɛə", "low sounds"), ("tˈɪə", "a fish")), "sat": entry(("sˈæt", "")), "swam": entry(("swˈæm", "")),
    "twenty": entry(("twˈɛnti", "")), "cats": entry(("kˈæts", "")), "old": entry(("ˈəʊld", "")),
}


class FakeAPI:
    """Batches that end at once. `answer` gives the text for the parameters of a request."""

    def __init__(self, answer):
        self.answer, self.sent, self.batches, self.stop_after_send = answer, [], [], False
        self.messages = N(batches=self)

    def with_options(self, **_):
        return self

    def create(self, requests):
        self.sent += [r["custom_id"] for r in requests]
        batch = N(id=f"batch-{len(self.batches)}", requests=requests, created_at=datetime.now(UTC), processing_status="ended",
                  request_counts=N(processing=0, succeeded=len(requests), errored=0, canceled=0, expired=0))
        self.batches.append(batch)
        if self.stop_after_send:
            raise KeyboardInterrupt
        return batch

    def retrieve(self, batch_id):
        return next(b for b in self.batches if b.id == batch_id)

    def list(self, limit):
        return self.batches

    def results(self, batch_id):
        for r in self.retrieve(batch_id).requests:
            message = N(stop_reason="end_turn", usage=N(input_tokens=10, output_tokens=5),
                        content=[N(type="text", text=self.answer(r["params"]["messages"][0]["content"]))])
            yield N(custom_id=r["custom_id"], result=N(type="succeeded", message=message))


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "en-GB"
    folder.mkdir()
    texts = [("The tear sat.", "tatoeba"), ("The old tear swam.", "tatoeba"), ("The 20 cats sat.", "tatoeba"),
             ("Our own tear sat.", "aula-style")]
    g2p_label.write(folder / "unsure.jsonl", [{"text": t, "source": s, "reasons": label(t, DICTIONARY).reasons} for t, s in texts])
    g2p_label.write(folder / "train.jsonl", [])
    g2p_label.collect(folder, DICTIONARY)
    return folder


def pack(folder, controls):
    """The group `reading` with these controls."""
    rows = g2p_label.read(folder / "label" / "questions.jsonl")
    asked = g2p_label.by_key(rows, "reading")
    requests = g2p_label.pack("reading", {k: v + controls for k, v in asked.items()}, {}, DICTIONARY, g2p_label.random.Random(1))
    g2p_label.write(folder / "label" / "reading.requests.jsonl", requests)


def says(ipa):
    """An API that always chooses this reading."""
    def answer(prompt):
        letter = next(line[0] for line in prompt.splitlines() if ipa in line)
        return "\n".join(f"{line.split('.')[0]} {letter}" for line in prompt.splitlines() if line[:1].isdigit())
    return FakeAPI(answer)


CONTROLS = [{"text": "The tear swam.", "n": 2, "word": "tear", "certain": "tˈɪə"}] * 12


def labelled(folder):
    g2p_label.accept(folder, DICTIONARY)
    return {row["text"]: row["ipa"] for row in g2p_label.read(folder / "label" / "labelled.jsonl")}


def test_our_own_texts_are_never_asked(folder):
    everything = "".join(p.read_text(encoding="utf-8") for p in (folder / "label").glob("*"))
    assert "old tear" in everything
    assert "own tear" not in everything


def test_right_controls_accept_the_labels(folder):
    pack(folder, CONTROLS)
    g2p_label.ask(folder, "reading", says("tˈɪə"))
    assert labelled(folder)["The tear sat."] == "ðə tˈɪə sˈæt."


def test_wrong_controls_refuse_the_labels(folder):
    pack(folder, CONTROLS)
    g2p_label.ask(folder, "reading", says("tˈɛə"))
    assert not labelled(folder)
    assert g2p_label.read(folder / "label" / "review.jsonl")


def test_two_different_answers_are_no_label(folder):
    pack(folder, CONTROLS)
    g2p_label.plan(folder, DICTIONARY, "reading-2")
    g2p_label.ask(folder, "reading", says("tˈɪə"))
    g2p_label.ask(folder, "reading-2", says("tˈɛə"))
    assert not labelled(folder)


def test_a_stop_after_the_send_does_not_send_again(folder):
    pack(folder, CONTROLS)
    api = says("tˈɪə")
    api.stop_after_send = True
    with pytest.raises(KeyboardInterrupt):
        g2p_label.ask(folder, "reading", api)
    api.stop_after_send = False
    g2p_label.ask(folder, "reading", api)
    g2p_label.ask(folder, "reading", api)
    assert len(api.sent) == len(set(api.sent)) == 1
    assert len(g2p_label.read(folder / "label" / "reading.answers.jsonl")) == 1


def test_a_sent_group_cannot_change(folder):
    pack(folder, CONTROLS)
    g2p_label.ask(folder, "reading", says("tˈɪə"))
    with pytest.raises(SystemExit, match="sent already"):
        g2p_label.plan(folder, DICTIONARY, "reading")


def test_the_limit_stops_the_send(folder, monkeypatch):
    pack(folder, CONTROLS)
    monkeypatch.setattr(g2p_label, "LIMIT_USD", 0)
    api = says("tˈɪə")
    with pytest.raises(SystemExit, match="limit"):
        g2p_label.ask(folder, "reading", api)
    assert not api.sent


@pytest.mark.parametrize(("text", "spoken", "good"), [
    ("The 20 cats sat.", "The twenty cats sat.", True),
    ("The 20 cats sat.", "The 20 cats sat.", False),
    ("The 20 cats sat.", "The twenty dogs sat.", False),
    ("The 20 cats sat.", "The twenty cats sat?", False),
])
def test_the_spoken_form_changes_only_the_numbers(text, spoken, good):
    assert (g2p_label.read_aloud(text, spoken, DICTIONARY) is not None) == good


def test_letters_are_one_word_with_the_stress_on_the_last():
    found, questions = g2p_label.analyse("The G P U sat.", DICTIONARY)
    assert not questions
    assert found.ipa == "ðə ʤˌiːpˌiːjˈuː sˈæt."
    assert g2p_label.analyse("The G P Us sat.", DICTIONARY)[0].ipa == "ðə ʤˌiːpˌiːjˈuːz sˈæt."


@pytest.mark.parametrize(("text", "spoken", "wanted"), [
    ("A GPU sat.", "A G P U sat.", "ə ʤˌiːpˌiːjˈuː sˈæt."),
    ("AGP cats sat.", "A G P cats sat.", "ˌeɪʤˌiːpˈiː kˈæts sˈæt."),
    ("A U-cat sat.", "A U-cat sat.", "ə jˈuː kˈæt sˈæt."),
    ("A4 cats sat.", "A twenty cats sat.", "ˈeɪ twˈɛnti kˈæts sˈæt."),
    ("A V Cats sat.", "A V Cats sat.", None),
])
def test_the_written_form_parts_the_article_from_an_abbreviation(text, spoken, wanted):
    result = g2p_label.analyse(spoken, DICTIONARY | {"cat": entry(("kˈæt", ""))}, text)
    assert (result and result[0].ipa) == wanted


def test_an_answer_in_another_form_is_dropped():
    assert g2p_label.parse("1. A\n2 B\n2 C\nThe answer is A\n9 A", 3) == {1: "A"}


