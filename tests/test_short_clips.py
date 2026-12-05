"""Issue #111: short clips (single words, headings, phrases of 2 to 4 words) with the labels of full-012."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from aula_voice.config import Config
from aula_voice.data.build import ensure, iter_clips, labels_sha256
from aula_voice.data.durfix import correct
from aula_voice.data.durfix import relabel as durfix
from aula_voice.data.merge import merge
from aula_voice.data.phonevoice import relabel as phonevoice
from aula_voice.data.phonevoice import relabel_clip
from aula_voice.data.screen import refused
from aula_voice.data.testset import TestSet, chapter_cues, normalize
from aula_voice.dataset import Clips
from aula_voice.train import Trainer

from test_data import CHAPTER, TEXTS
from test_kokoro_f0 import FakeKokoroTools
from test_train import arguments, fake_data

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import short_texts  # noqa: E402

SHORT = ["Pitch", "Energy", "Voicing", "garble", "Phase noise", "a slow river bend", "Spectrum"]


class ShortTools(FakeKokoroTools):
    """The Kokoro-F0 fakes, with a screen that counts the words of the text: "garble" is heard wrong."""

    def screen(self, waves, texts):
        return [(t, {"words": len(t.split()), "errors": int("garble" in t), "raw_words": len(t.split()),
                     "raw_errors": 0}) for t in texts]


def write(path, texts, prefix):
    path.write_text("".join(json.dumps({"id": f"{prefix}{i}", "text": t, "source": prefix}) + "\n"
                            for i, t in enumerate(texts)))
    return path


def build(tmp_path, name, texts, prefix, **options):
    return ensure(tmp_path / name, write(tmp_path / f"{name}.jsonl", texts, prefix), options.pop("hours", None),
                  None, tools=ShortTools(), testset=TestSet(chapter_cues(CHAPTER)), shard_size=4, device="cpu",
                  log=lambda _: None, pitch_tracker="kokoro", **options)


def labelled(tmp_path, name, texts, prefix, **options):
    """A Kokoro-F0 set, then the voicing from the phonemes, then the durations on their own sound: full-012's labels."""
    build(tmp_path, name, texts, prefix, **options)
    phonevoice(tmp_path / name, tmp_path / f"{name}-pv", log=lambda _: None)
    durfix(tmp_path / f"{name}-pv", tmp_path / f"{name}-fix", log=lambda _: None)
    return tmp_path / f"{name}-fix"


def test_the_exact_rule():
    # 1 or 2 words: no error allowed.
    assert refused(1, 1, exact_words=2) and refused(1, 2, exact_words=2)
    assert not refused(0, 1, exact_words=2) and not refused(0, 2, exact_words=2)
    # 3 words or more: the word error rate rule, one error allowed under 7 words.
    assert not refused(1, 3, exact_words=2) and refused(2, 3, exact_words=2)
    # Off: the old rule lets one error in one word through.
    assert not refused(1, 1)


def test_a_single_word_gets_through(tmp_path):
    # The old rules refuse a one-word clip by its length (under 1 s).
    old = build(tmp_path, "old", ["Pitch"], "o", hours=1.0)
    assert old["refused"] == {"length": 1} and not old["clips"]
    manifest = build(tmp_path, "short", SHORT, "s", min_seconds=0.0, exact_words=2)
    assert manifest["complete"] and manifest["goal_hours"] is None
    assert manifest["settings"]["exact_words"] == 2 and manifest["settings"]["min_seconds"] == 0.0
    kept = {row["text"]: row for row, _ in iter_clips(tmp_path / "short")}
    assert {"Pitch", "Energy", "Voicing", "Phase noise", "a slow river bend", "Spectrum"} <= set(kept)
    assert kept["Pitch"]["seconds"] < 1.0
    assert manifest["refused"] == {"wer": 1}  # "garble": one word, one error
    # Every text of the list is made: no hours goal.
    assert manifest["shards"] == 2


def test_the_old_settings_stay_the_same(tmp_path):
    # Without exact_words, the settings have no such key: the shards of older sets stay valid.
    manifest = build(tmp_path, "plain", TEXTS[:2], "p", hours=1.0)
    assert "exact_words" not in manifest["settings"]


def check_clip(row, arrays):
    """The rules of every labelled clip of full-012."""
    ids, durations, labels = (np.asarray(arrays[k]) for k in ("ids", "durations", "prosody"))
    frames = len(labels)
    assert labels.shape == (frames, 3) and labels.dtype == np.float32
    assert len(arrays["audio"]) == frames * 300 == int(durations.sum()) * 300
    assert len(ids) == len(durations) and ids[0] == ids[-1] == 0 and durations.min() >= 1
    assert labels_sha256(ids, durations) == row["labels_sha256"]
    # Unvoiced frames have pitch 0; the voicing is 0 or 1.
    assert set(np.unique(labels[:, 1]).tolist()) <= {0.0, 1.0}
    assert (labels[labels[:, 1] == 0, 0] == 0).all()


def test_short_clips_get_the_same_labels_as_long_ones(tmp_path):
    long = labelled(tmp_path, "long", TEXTS, "t")
    short = labelled(tmp_path, "short", SHORT, "s", min_seconds=0.0, exact_words=2)
    assert json.loads((long / "manifest.json").read_text())["settings"]["durations"] == \
           json.loads((short / "manifest.json").read_text())["settings"]["durations"]
    kokoro = {row["id"]: arrays for row, arrays in iter_clips(tmp_path / "short")}
    count = 0
    for row, arrays in [*iter_clips(long), *iter_clips(short)]:
        check_clip(row, arrays)
    for row, arrays in iter_clips(short):
        count += 1
        # The durations on their own sound and the voicing from the phonemes, from the Kokoro run.
        source = kokoro[row["id"]]
        assert np.array_equal(arrays["durations"], correct(source["ids"], source["durations"]))
        assert np.array_equal(arrays["prosody"], relabel_clip(source["ids"], source["durations"], source["prosody"]))
    assert count == 6


def test_merge_and_train(tmp_path):
    long = labelled(tmp_path, "long", TEXTS, "t")
    short = labelled(tmp_path, "short", SHORT, "s", min_seconds=0.0, exact_words=2)
    out = tmp_path / "joined"
    manifest = merge(long, [short], out, log=lambda _: None)
    base = json.loads((long / "manifest.json").read_text())
    part = json.loads((short / "manifest.json").read_text())
    assert manifest["shards"] == base["shards"] + part["shards"]
    assert manifest["settings"] == base["settings"]
    assert [p["set"] for p in manifest["parts"]] == ["long-fix", "short-fix"]
    assert manifest["parts"][1]["settings"]["exact_words"] == 2
    total = {k: base["clips"].get(k, 0) + part["clips"].get(k, 0) for k in set(base["clips"]) | set(part["clips"])}
    assert manifest["clips"] == total
    # The clips are the same bytes, in order: the base, then the part. The base files are hard links.
    before = [(r["id"], {k: np.asarray(a[k]).tobytes() for k in a}) for s in (long, short) for r, a in iter_clips(s)]
    after = [(r["id"], {k: np.asarray(a[k]).tobytes() for k in a}) for r, a in iter_clips(out)]
    assert after == before
    assert os.path.samefile(long / base["shard_dirs"][0] / "audio.npy", out / manifest["shard_dirs"][0] / "audio.npy")
    last = json.loads((out / manifest["shard_dirs"][-1] / "done.json").read_text())
    assert last["shard"] == manifest["shards"] - 1 and last["merged"]["from"] == "short-fix"
    # A part with other labels is refused.
    with pytest.raises(ValueError, match="other settings"):
        merge(long, [tmp_path / "short-pv"], tmp_path / "bad", log=lambda _: None)
    # The same clips twice are refused.
    with pytest.raises(ValueError, match="clip ids"):
        merge(long, [long], tmp_path / "twice", log=lambda _: None)

    # Training reads the joined set, with the short clips.
    rows = [json.loads(line) for line in (out / manifest["shard_dirs"][0] / "rows.jsonl").read_text().splitlines()]
    kept = [r for r in rows if r["kept"]]
    kept[0]["split"] = "validation"  # the fake set is too small for a validation split
    (out / manifest["shard_dirs"][0] / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    clips = Clips(out, "train", Config(voiced_vowels=False, duration_labels="own-sound"), pitch_labels="kokoro")
    assert {"Pitch", "Energy"} <= {r["text"] for r in clips.rows}
    trainer = Trainer(arguments(out, tmp_path / "run", "--pitch-labels", "kokoro"), log=lambda _: None)
    for _ in range(2):
        assert np.isfinite(trainer.train_step()["loss"])


def test_switch_data_on_resume(tmp_path):
    old = fake_data(tmp_path / "old")
    out = tmp_path / "run"
    trainer = Trainer(arguments(old, out), log=lambda _: None)
    for _ in range(3):
        trainer.train_step()
    trainer.save()
    # New data: more clips.
    new = fake_data(tmp_path / "new", clips=9)
    manifest = json.loads((new / "manifest.json").read_text())
    manifest["shard_sha256"] = {"0": "other"}
    (new / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="other data"):
        Trainer(arguments(new, out), log=lambda _: None)
    logged = []
    resumed = Trainer(arguments(new, out, "--switch-data"), log=logged.append)
    # The step, the weights, the critics and the optimizer go on; the data is the new one.
    assert resumed.step == 3 and resumed.resumed_from == "checkpoint-00000003.pt"
    assert len(resumed.train_set) == 8
    for a, b in zip(trainer.system.state_dict().values(), resumed.system.state_dict().values()):
        assert torch.equal(a, b)
    for a, b in zip(trainer.critics.state_dict().values(), resumed.critics.state_dict().values()):
        assert torch.equal(a, b)
    assert resumed.optimizer.state_dict()["state"].keys() == trainer.optimizer.state_dict()["state"].keys()
    assert any("switch_data" in line for line in logged)
    assert np.isfinite(resumed.train_step()["loss"])
    resumed.save()
    # The checkpoints after the switch hold the new data: a later resume needs no flag.
    again = Trainer(arguments(new, out), log=lambda _: None)
    assert again.step == 4


def test_short_texts_are_short_and_new():
    texts = TEXTS[:1] + ["Pitch"]
    rows, left = short_texts.build(TestSet(chapter_cues(CHAPTER)), {normalize(t) for t in texts}, words=50, count=50)
    assert rows
    seen = set()
    for source, text, speed in rows:
        assert 1 <= len(text.split()) <= 4 and text[-1] not in ".!?"
        assert normalize(text) not in seen and normalize(text) != "pitch"  # no repeats, nothing of the base
        seen.add(normalize(text))
        if speed != 1.0:
            assert speed == 0.9 and text[0].isupper()  # a heading
    assert {s for s, *_ in rows} == {"short-tech", "short-heading", "short-word", "short-phrase"}
    assert left["short-tech: base set"] == 1  # "Pitch"
    # The same list on each run.
    assert short_texts.build(TestSet(chapter_cues(CHAPTER)), {normalize(t) for t in texts}, words=50, count=50)[0] \
        == rows
