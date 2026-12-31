"""The sets at 48 kHz of George and Jorge from the takes of the teacher (scripts/set_48k.py), and the cut to 24 kHz (aula_voice.rate)."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import set_48k  # noqa: E402
from test_george import FakeMingTools  # noqa: E402

from aula_voice.config import Config  # noqa: E402
from aula_voice.data import ming  # noqa: E402
from aula_voice.data.build import from_pcm, npy_bytes, to_pcm  # noqa: E402
from aula_voice.dataset import Clips  # noqa: E402
from aula_voice.rate import half_rate  # noqa: E402
from aula_voice.text import tokenize  # noqa: E402

CLIPS = {"a": "validation", "b": "train", "c": "train", "d": "train"}


def _wave(seed: int, seconds: float) -> np.ndarray:
    """A take at 48 kHz: noise."""
    return (0.1 * np.random.default_rng(seed).standard_normal(int(48000 * seconds))).astype(np.float32)


def _base(root: Path, **more) -> set_48k.Base:
    """A 24 kHz set of four clips of 1.5 s, cut from the takes 0 to 3."""
    shard = root / "shards" / "00000"
    shard.mkdir(parents=True)
    ids = np.array([0, *tokenize("ə kˈat."), 0], np.int16)
    durations = np.full(len(ids), 10, np.int16)
    durations[-1] = 120 - durations[:-1].sum()
    rows, audio = [], []
    for n, (name, split) in enumerate(CLIPS.items()):
        audio.append(to_pcm(half_rate(torch.from_numpy(_wave(n, 1.5))).numpy()))
        rows.append({"id": name, "source": "a", "text": "A cat.", "kept": True, "seconds": 1.5, "speed": 1.0, "phonemes": "ə kˈat.", "split": split,
                     "audio": [n * 36000, (n + 1) * 36000], "tokens": [n * len(ids), (n + 1) * len(ids)], "frames": [n * 120, (n + 1) * 120]})
    rows[3]["sounds"] = [{"g2p": "kˈat"}]
    for name, value in (("audio", np.concatenate(audio)), ("ids", np.tile(ids, 4)), ("durations", np.tile(durations, 4)),
                        ("prosody", np.tile(np.array([0.5, 1, 0], np.float32), (480, 1)))):
        (shard / f"{name}.npy").write_bytes(npy_bytes(value))
    (shard / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (shard / "done.json").write_text('{"settings": {}}')
    c = Config()
    settings = {"audio": {k: getattr(c, k) for k in ("sample_rate", "hop", "n_fft")}, "pitch": {"labels": "exact"}, "durations": {},
                "teacher": {"voice": "UK_George"}, **more}
    (root / "manifest.json").write_text(json.dumps({"settings": settings, "testset": {}, "excluded_ids": [], "shard_dirs": ["shards/00000"]}))
    (root / "g2p.safetensors").write_bytes(b"g2p")
    return set_48k.Base(root)


def test_half_rate_keeps_the_sound_below_its_filter():
    t = torch.arange(48000) / 48000
    low, high = torch.sin(2 * torch.pi * 1000 * t), torch.sin(2 * torch.pi * 15000 * t)
    cut = half_rate(torch.stack((low, high)))
    assert cut.shape == (2, 24000)
    assert (cut[0, 100:-100] - low[::2][100:-100]).abs().max() < 1e-3 and cut[1, 100:-100].abs().max() < 0.01


def test_the_same_take_keeps_its_labels_and_a_new_one_gets_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(ming, "SHARD_SIZE", 2)
    base, work, out = _base(tmp_path / "base"), tmp_path / "work", tmp_path / "set"
    monkeypatch.setattr(set_48k, "CHECK", {"longest": 1, "base": 2, "patterns": 1})
    work.mkdir()
    set_48k.write_texts(base, work)
    order = [r["id"] for r in ming.read_rows(work / "texts.jsonl")]
    assert order[0] == "a" and sorted(order) == list(CLIPS)

    # The takes a and b are the stored ones. The takes c and d are new: c is longer, and d has a word with two readings.
    takes = {"a": _wave(0, 1.5), "b": _wave(1, 1.5), "c": _wave(8, 1.7), "d": _wave(9, 1.5)}

    def speak(shard):
        directory = ming.shard_dir(work / "render", shard)
        directory.mkdir(parents=True)
        for index, name in enumerate(order[2 * shard : 2 * shard + 2]):
            ming.write_clip(directory, index, takes[name], {"id": name, "seed": 1, "seconds": 1.5, "nan": 0})
        (directory / "done.json").write_text(json.dumps({"texts": 2, "settings": {"teacher": "ming", "sample_rate": 48000}}))

    tools = FakeMingTools(work / "render")
    speak(0)
    set_48k.make(base, [work], out, tools, tmp_path / "base" / "g2p.safetensors")
    assert not json.loads((out / "manifest.json").read_text())["complete"]
    speak(1)
    set_48k.make(base, [work], out, tools, tmp_path / "base" / "g2p.safetensors")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["complete"] and manifest["takes"] == {"same": 2, "new": 2} and manifest["refused"] == {"readings": 1}

    config = Config(voiced_vowels=False, duration_labels="own-sound", sample_rate=48000, hop=600, n_fft=2400)
    clips = {row["id"]: c[n] for c in (Clips(out, s, config, pitch_labels="exact") for s in ("train", "validation")) for n, row in enumerate(c.rows)}
    assert sorted(clips) == ["a", "b", "c"]
    for name, take in takes.items():
        if name in clips:
            assert np.array_equal(clips[name]["wave"].numpy(), from_pcm(to_pcm(take)))
    assert float(clips["a"]["prosody"][0, 0]) == 0.5 and abs(float(clips["c"]["prosody"][0, 0]) - 0.1) < 1e-6
    assert len(clips["c"]["prosody"]) == 136 == int(clips["c"]["durations"].sum())


def test_the_texts_of_another_teacher_get_new_takes_and_new_phonemes(tmp_path, monkeypatch):
    base, work, out = _base(tmp_path / "base", language="es-419", teacher={}), tmp_path / "work", tmp_path / "set"
    monkeypatch.setattr(set_48k, "words", lambda texts, _: texts)
    monkeypatch.setattr(set_48k, "said", lambda texts, _: [f"{t} (said)" for t in texts])
    for _, row in base.rows.values():
        row["text"] = "Un gato."
    work.mkdir()
    set_48k.write_texts(base, work)
    texts = ming.read_rows(work / "texts.jsonl")
    assert not (work / "check.jsonl").exists() and texts[0]["split"] == "validation" and {t["said"] for t in texts} == {"Un gato. (said)"}

    directory = ming.shard_dir(work / "render", 0)
    directory.mkdir(parents=True)
    for index, text in enumerate(texts):
        ming.write_clip(directory, index, _wave(index, 1.2), {"id": text["id"], "seed": 1, "seconds": 1.2, "nan": 0})
    (directory / "done.json").write_text(json.dumps({"texts": 4, "settings": {"teacher": "ming", "language": "es", "sample_rate": 48000}}))
    tools = FakeMingTools(work / "render", language="es-419")
    set_48k.make(base, [work], out, tools, tmp_path / "base" / "g2p.safetensors")
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["takes"] == {"new": 4} and manifest["clips"] == {"validation": 1, "train": 3}
    assert manifest["settings"]["language"] == "es-419" and manifest["settings"]["teacher"]["language"] == "es"
    config = Config(voiced_vowels=False, duration_labels="own-sound", sample_rate=48000, hop=600, n_fft=2400)
    clip = Clips(out, "validation", config, pitch_labels="exact")[0]
    assert clip["tokens"].tolist() == [0, *tokenize("un gato."), 0]
