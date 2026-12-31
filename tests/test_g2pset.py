"""A voice that reads the phonemes of the neural G2P: its set, its start and its texts (issue #189)."""

import json

import numpy as np
import pytest
import torch
from test_george import FakeMingTools, _render

from aula_voice.config import Config
from aula_voice.data import g2pset, sound_times
from aula_voice.data.build import ensure
from aula_voice.data.testset import TestSet
from aula_voice.dataset import Clips
from aula_voice.g2p import model as g2p_model
from aula_voice.g2p import evaluate
from aula_voice.g2p.start import NEW, START, main, start_rows
from aula_voice.g2p.symbols import SYMBOLS
from aula_voice.text import VOCAB, VOCAB_SIZE, tokenize

LABELS = {"<pad>": 0, **{s: n for n, s in enumerate(["k", "t", "b", "d", "s", "m", "ð", "ə", "æ", "eɪ", "aɪ", "ɛ", "iː", "oʊ"], 1)}}


def spoken(phonemes, frames):
    """Log probabilities of an aligner that hears `phonemes`."""
    _, labels = sound_times.sounds([0, *tokenize(phonemes), 0], LABELS)
    path = np.zeros(frames, int)
    path[2 : 2 + 2 * len(labels) : 2] = labels
    out = np.full((frames, len(LABELS)), -10.0, np.float32)
    out[np.arange(frames), path] = 0.0
    return out


def test_each_symbol_of_the_g2p_has_a_token():
    letters = "".join(SYMBOLS)
    assert len(tokenize(letters)) == len(letters)


def test_the_texts_keep_their_order_and_join_their_sentences():
    torch.manual_seed(0)
    config = g2p_model.Config(characters="abcdefghijklmnopqrstuvwxyzT .", symbols=SYMBOLS, channels=32, feedforward=64,
                              layers=1, heads=2)
    model = g2p_model.G2P(config).eval()
    one, two = evaluate.read_texts(model, ["The cat.", "The dog."], "en")
    assert evaluate.read_texts(model, ["The dog. The cat.", "The cat."], "en") == [f"{two} {one}", one]


def test_a_diphthong_of_two_tokens_has_the_window_of_its_one_letter():
    ours, theirs = ([0, *tokenize(p), 0] for p in ("bˈeɪk mˈaɪt.", "bˈAk mˈIt."))
    (places, labels), (letters, same) = (sound_times.sounds(ids, LABELS) for ids in (ours, theirs))
    assert labels == same and len(places) == len(letters)
    log_rms = np.full(100, -2.0)
    spans = [(6 + 8 * n, 9 + 8 * n) for n in range(len(labels))]
    new, old = sound_times.durations(ours, spans, places, log_rms), sound_times.durations(theirs, spans, letters, log_rms)
    assert new.min() >= 1 and new.sum() == old.sum() == 100
    for k, letter in zip(places, letters, strict=True):
        pair = "".join(sound_times.SYMBOL[i] for i in ours[k : k + 2]) in sound_times.PAIR
        assert new[k : k + 1 + pair].sum() == old[letter]


@pytest.mark.parametrize(("new", "old", "wanted"), [
    ("ðə kˈæt.", "ðə kˈat.", []),
    ("ðət kˈæt", "ðat kˈat", []),  # a weak form is a way to write
    ("bˈætən", "bˈatᵊn", []),
    ("bˈeɪk", "bˈak", [(0, 1, "bˈæk")]),
    ("ðə bˈˌk tˈæk", "ðə bˈIk tˈak", [(1, 2, "bˈaɪk")]),  # bad output is never the same sound
    ("ˌeɪmˈæk", "ɐ mˈak", [(0, 1, "ə mˈæk")]),
    ("sˈæm bˈæk tˈæk", "sˈam tˈak", [(0, 2, "sˈæm")]),
])
def test_differences_are_other_sounds(new, old, wanted):
    assert g2pset.differences(new, old) == wanted


def test_the_audio_decides_between_two_sounds():
    new, places = "ðə bˈeɪk tˈæk", [(1, 2, "bˈæk")]

    def after(heard, other="bˈæk"):
        found = [(1, 2, other)]
        return g2pset.choose(new, found, g2pset.fit(spoken(heard, 40), LABELS, new, found))

    assert after("ðə bˈeɪk tˈæk")[0] == new
    text, notes = after("ðə bˈæk tˈæk")
    assert text == "ðə bˈæk tˈæk" and [n["use"] for n in notes] == ["misaki"]
    assert [n["use"] for n in after("ðə sˈiːsaɪdsˈiːd tˈæk")[1]] == ["left out"]
    # Equal in the audio: the G2P's sound, but not when no dictionary has it.
    assert g2pset.choose(new, places, [(1.0, 1.0)])[0] == new
    assert g2pset.choose(new, places, [(1.0, 1.0)], {1})[0] == "ðə bˈæk tˈæk"
    assert g2pset.choose("ðə bˈauːk tˈæk", places, [(0.0, 1.0)])[0] == "ðə bˈæk tˈæk"  # not the sounds of a word


@pytest.mark.parametrize(("lost", "whole"), [("bˈæ", "bˈæk"), ("ˈæk", "bˈæk")])
def test_a_sound_that_the_word_lost_counts_against_it(lost, whole):
    for text, said in ((lost, whole), (f"ðə {lost}", f"ðə {whole}"), (f"{lost} tˈiː", f"{whole} tˈiː")):
        place = text.split().index(lost)
        found = [(place, place + 1, whole)]
        (new, old), = g2pset.fit(spoken(said, 60), LABELS, text, found)
        assert old + g2pset.MARGIN <= new
        assert g2pset.choose(text, found, [(new, old)])[0] == said


def test_a_mix_of_two_pronunciations_is_in_no_entry():
    dictionary = {"router": {"sure": True, "readings": [{"ipa": i, "pos": [], "gloss": ""} for i in ("ɹˈuːtə", "ɹˈaʊtə")]}}
    for sound, wanted in (("ɹˈuːtə", set()), ("ɹˈaʊtə", set()), ("ɹˈuːtaʊ", {1})):
        assert g2pset.unknown("The router.", f"ðə {sound}.", dictionary) == wanted
    assert g2pset.unknown("The zorp.", "ðə zˈɔːp.", dictionary) == {1}


def test_the_start_changes_only_the_rows_of_the_new_sounds():
    table = torch.randn(VOCAB_SIZE, 8)
    rows = start_rows(table)
    changed = {n for n in range(VOCAB_SIZE) if not torch.equal(rows[n], table[n])}
    assert changed == {VOCAB[s] for s in START["en-GB"]}
    assert torch.equal(rows[VOCAB["æ"]], table[VOCAB["a"]])


def test_a_spanish_voice_starts_from_george(tmp_path):
    table, config = torch.randn(VOCAB_SIZE, 8), {"g2p": "aula-en", "text_states": 4}
    model = {"tokens.weight": table, "reading_tokens.weight": table + 1, "text_states.weight": torch.ones(8, 4), "head.out.bias": torch.ones(2)}
    torch.save({"format": 1, "config": config, "model": model, "step": 9}, tmp_path / "george.pt")
    main([str(tmp_path / "george.pt"), str(tmp_path / "start.pt"), "--language", "es-419"])
    made = torch.load(tmp_path / "start.pt", weights_only=True)
    assert made["config"] == {**config, "language": "es-419", "g2p": "aula-es"}
    for name in ("tokens.weight", "reading_tokens.weight"):
        assert {n for n in range(VOCAB_SIZE) if not torch.equal(made["model"][name][n], model[name][n])} == {VOCAB[s] for s in NEW["es-419"]}
    assert not made["model"]["text_states.weight"].any() and made["model"]["head.out.bias"].all()


def test_the_new_set_keeps_the_audio_and_the_split_and_resumes(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    texts = _render(tmp_path, monkeypatch)
    tools = FakeMingTools(tmp_path / "render")
    first = ensure(old, texts, None, None, tools=tools,
                   testset=TestSet([]), shard_size=2, log=lambda _: None, teacher=tools.settings())
    before = {p: p.read_bytes() for p in old.rglob("*") if p.is_file()}
    said = "ðə kˈæt sˈæt."

    class FakeAligner:
        vocab, blank = LABELS, 0

        def log_probs(self, audio, rate):
            return spoken(said, len(audio) // 480)

    monkeypatch.setattr("aula_voice.g2p.model.load_model", lambda path: torch.nn.Identity())
    monkeypatch.setattr(evaluate, "read_texts", lambda model, texts, language: [said] * len(texts))
    monkeypatch.setattr(g2pset, "differences", lambda new, old: [])
    (tmp_path / "g2p").write_bytes(b"one")
    run = lambda: g2pset.relabel(old, tmp_path / "g2p", {}, new, "cpu", FakeAligner(), log=lambda _: None)  # noqa: E731
    made = run()
    assert made["complete"] and made["made_now"] == made["shards"] == 2 and made["clips"] == first["clips"]
    assert {p: p.read_bytes() for p in before} == before
    config = Config(voiced_vowels=False, duration_labels="own-sound")
    for split in first["clips"]:
        a, b = (Clips(root, split, config, pitch_labels="exact") for root in (old, new))
        assert [r["id"] for r in a.rows] == [r["id"] for r in b.rows]
        for one, two in zip(a, b, strict=False):
            assert torch.equal(one["wave"], two["wave"]) and torch.equal(one["prosody"], two["prosody"])
            assert two["tokens"].tolist() == [0, *tokenize(said), 0]
    assert run()["made_now"] == 0
    (new / "shards" / "00001" / "done.json").unlink()
    assert run()["made_now"] == 1
    (tmp_path / "g2p").write_bytes(b"two")  # another G2P: the set is made again
    assert run()["made_now"] == 2
    assert json.loads((new / "manifest.json").read_text())["settings"]["text"]["g2p"] == g2pset.sha256(b"two")
