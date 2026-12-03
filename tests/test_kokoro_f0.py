"""Run 4 (issue #63): the pitch and voicing labels from Kokoro's own F0 curve, and the training
option that uses them without the corrections of tracker errors."""

import json

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper

from aula_voice.config import Config
from aula_voice.data.build import Tools, ensure, iter_clips, relabel, settings
from aula_voice.data.kokoro import F0_TENSOR, F0_VOICED_HZ, with_f0_output
from aula_voice.data.prosody import KokoroF0, prosody
from aula_voice.data.testset import TestSet, chapter_cues
from aula_voice.dataset import Clips, continuous_pitch
from aula_voice.model import Student
from aula_voice.release import release_config
from aula_voice.text import VOWEL_IDS
from aula_voice.train import Trainer

from test_data import CHAPTER, FakeTools, write_texts
from test_train import arguments, fake_data

HOP = 300


def test_the_f0_output_adds_an_output_and_changes_nothing_else(tmp_path):
    """A small graph with a tensor of the F0 name: it becomes a third output, the others stay."""
    nodes = [
        helper.make_node("Identity", ["x"], [F0_TENSOR]),
        helper.make_node("Mul", [F0_TENSOR, "two"], ["waveform"]),
        helper.make_node("Identity", ["x"], ["durations"]),
    ]
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "n"])],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, "n"]) for n in ("waveform", "durations")],
        [helper.make_tensor("two", TensorProto.FLOAT, [], [2.0])],
    )
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    model = onnx.load_from_string(with_f0_output(path))
    assert [o.name for o in model.graph.output] == ["waveform", "durations", F0_TENSOR]
    assert [i.name for i in model.graph.initializer] == ["two"]
    import onnxruntime as ort

    x = np.array([[1.0, 5.0, 300.0]], np.float32)
    plain = ort.InferenceSession(str(path)).run(None, {"x": x})
    extra = ort.InferenceSession(model.SerializeToString()).run(None, {"x": x})
    assert len(extra) == 3 and all(np.array_equal(a, b) for a, b in zip(plain, extra))
    assert np.array_equal(extra[2], x)

    other = tmp_path / "other.onnx"
    graph.node[0].output[0] = "renamed"
    graph.node[1].input[0] = "renamed"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), other)
    with pytest.raises(RuntimeError):
        with_f0_output(other)


def test_kokoro_f0_labels():
    """Voiced where F0 > 10 Hz (strict); the pitch is log(F0 / 200 Hz); the energy is the same RMS."""
    frames = 8
    curve = np.array([0.0, -1.0, 10.0, 10.5, 100.0, 200.0, 400.0, 0.2], np.float32)
    t = np.arange(frames * HOP) / 24000
    wave = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    labels = prosody(wave, frames, tracker=KokoroF0(curve))
    assert labels[:, 1].tolist() == [0, 0, 0, 1, 1, 1, 1, 0]
    assert np.allclose(labels[3:7, 0], np.log(curve[3:7] / 200.0))
    assert (labels[[0, 1, 2, 7], 0] == 0).all()
    assert np.array_equal(labels[:, 2], prosody(wave, frames)[:, 2])
    assert F0_VOICED_HZ == 10.0
    with pytest.raises(ValueError):
        prosody(wave, frames, tracker=KokoroF0(curve[:-1]))


class FakeKokoroTools(FakeTools):
    """FakeTools whose Kokoro also gives an F0 curve; the labels go through Tools' Kokoro path."""

    def __init__(self):
        super().__init__()
        self.pitch_tracker = "kokoro"

    def speak(self, ids, speed):
        audio, frames = super().speak(ids, speed)
        n = int(frames.sum()) * 2
        self._f0 = np.where(np.arange(n) % 5 == 0, 0.0, 150.0 + np.arange(n)).astype(np.float32)
        return audio, frames

    prosody = Tools.prosody  # the real Kokoro path, not the fake labels


def test_build_with_kokoro_f0(tmp_path):
    manifest = ensure(tmp_path / "set", write_texts(tmp_path / "texts.jsonl"), 1.0, None, tools=FakeKokoroTools(),
                      testset=TestSet(chapter_cues(CHAPTER)), shard_size=4, device="cpu", log=lambda _: None,
                      pitch_tracker="kokoro")
    assert manifest["settings"]["pitch"] == {"tracker": "kokoro", "tensor": F0_TENSOR, "hop": 300,
                                             "voicing_threshold_hz": 10.0}
    clips = list(iter_clips(tmp_path / "set"))
    assert clips
    for _, arrays in clips:
        labels = np.asarray(arrays["prosody"])
        n = len(labels)
        expected_voiced = np.arange(n) % 5 != 0
        assert np.array_equal(labels[:, 1] > 0.5, expected_voiced)
        assert np.allclose(labels[expected_voiced, 0], np.log((150.0 + np.arange(n))[expected_voiced] / 200))
    # The other settings are those of a pYIN set: only the pitch changes.
    assert {k: v for k, v in manifest["settings"].items() if k != "pitch"} == settings(1.0, 15.0, 4)
    with pytest.raises(ValueError):
        relabel(tmp_path / "set", tmp_path / "again", "kokoro", tools=FakeTools(), log=lambda _: None)


def test_config_keeps_old_checkpoints():
    """voiced_vowels is written only when it is off, so runs 0 to 3 keep their config dict."""
    assert "voiced_vowels" not in Config().to_dict()
    off = Config(voiced_vowels=False)
    assert off.to_dict()["voiced_vowels"] is False and Config.from_dict(off.to_dict()) == off
    assert Config.from_dict(Config().to_dict()) == Config()
    assert Student(Config()).vowel_tokens[list(VOWEL_IDS)].all()
    assert not Student(off).vowel_tokens.any()
    state = {"w": torch.zeros(2)}
    assert release_config(Config(), state, "x")["tokens"]["vowel_ids"] == list(VOWEL_IDS)
    assert release_config(off, state, "x")["tokens"]["vowel_ids"] == []


def test_continuous_pitch_without_the_outlier_test():
    pitch = torch.tensor([0.0, 0.1, 0.1, 1.0, 0.1, 0.0, 0.2])
    voiced = torch.tensor([0.0, 1, 1, 1, 1, 0, 1])
    curve, trusted = continuous_pitch(pitch, voiced)
    assert trusted[3] == 0 and curve[3] != 1.0  # the tracker rule: an outlier is not trusted
    curve, trusted = continuous_pitch(pitch, voiced, tolerance=None)
    assert torch.equal(trusted, voiced) and curve[3] == 1.0  # Kokoro: every voiced frame as it is
    assert torch.allclose(curve[5], torch.tensor(0.15))  # an unvoiced frame is still filled


def kokoro_data(root):
    fake_data(root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["settings"]["pitch"] = {"tracker": "kokoro"}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_clips_with_kokoro_labels(tmp_path):
    data = kokoro_data(tmp_path / "data")
    off = Config(voiced_vowels=False)
    clips = Clips(data, "train", off, pitch_labels="kokoro")
    raw = np.load(data / "shards/00000/prosody.npy")
    for index in range(len(clips)):
        item, row = clips[index], clips.rows[index]
        labels = torch.from_numpy(raw[slice(*row["frames"])])
        # No vowel rule: the voicing is the label; every voiced frame is trusted, at its own value.
        assert torch.equal(item["prosody"][:, 1], labels[:, 1])
        assert torch.equal(item["pitch_trusted"], labels[:, 1])
        voiced = labels[:, 1] > 0.5
        assert torch.equal(item["prosody"][voiced, 0], labels[voiced, 0])
    # The labels and the option must match.
    with pytest.raises(ValueError):
        Clips(data, "train", off)
    with pytest.raises(ValueError):
        Clips(data, "train", Config(), pitch_labels="kokoro")
    with pytest.raises(ValueError):
        Clips(fake_data(tmp_path / "pyin"), "train", off, pitch_labels="kokoro")


def test_a_step_with_kokoro_labels(tmp_path):
    data = kokoro_data(tmp_path / "data")
    trainer = Trainer(arguments(data, tmp_path / "run", "--pitch-labels", "kokoro"), log=lambda _: None)
    assert trainer.config.voiced_vowels is False and not trainer.system.model.vowel_tokens.any()
    assert "pitch_labels" not in trainer.recipe
    for _ in range(2):
        assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    assert Trainer(arguments(data, tmp_path / "run", "--pitch-labels", "kokoro"), log=lambda _: None).step == 2
    # The old recipe and config: a run with tracker labels has neither the option nor the setting.
    old = Trainer(arguments(fake_data(tmp_path / "pyin"), tmp_path / "old"), log=lambda _: None)
    assert "pitch_labels" not in old.recipe and "voiced_vowels" not in old.config.to_dict()


def test_the_harmonic_head_with_kokoro_labels(tmp_path):
    """The two options of PRs #68 and #80 together: each writes its own settings, and a step runs."""
    both = Config(head="harmonic", voiced_vowels=False)
    assert both.to_dict()["voiced_vowels"] is False and Config.from_dict(both.to_dict()) == both
    data = kokoro_data(tmp_path / "data")
    trainer = Trainer(arguments(data, tmp_path / "run", "--head", "harmonic", "--pitch-labels", "kokoro"),
                      log=lambda _: None)
    assert trainer.config == both and not trainer.system.model.vowel_tokens.any()
    assert np.isfinite(trainer.train_step()["loss"])
