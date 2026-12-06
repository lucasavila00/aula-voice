import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper

from aula_voice.config import Config
from aula_voice.data.kokoro import F0_TENSOR
from aula_voice.data.ownpitch import F0_INPUT, own_prosody, relabel, with_f0_input
from aula_voice.dataset import Clips
from aula_voice.model import Student

from test_train import fake_data


def toy_kokoro():
    """A graph shaped like Kokoro's around the F0 curve: x -> F0 (x * 2) -> waveform (F0 + 1)."""
    nodes = [helper.make_node("Mul", ["x", "two"], [F0_TENSOR]), helper.make_node("Add", [F0_TENSOR, "one"], ["waveform"])]
    graph = helper.make_graph(
        nodes, "toy", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor("two", TensorProto.FLOAT, [], [2.0]), helper.make_tensor("one", TensorProto.FLOAT, [], [1.0])])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_the_decoder_reads_the_given_f0_curve():
    model = with_f0_input(toy_kokoro())
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.ones((1, 4), np.float32)
    f0 = np.array([[100.0, 0.0, 150.0, 200.0]], np.float32)
    (wave,) = session.run(["waveform"], {"x": x, F0_INPUT: f0})
    assert wave.tolist() == (f0 + 1).tolist()   # not x * 2 + 1


def student():
    torch.manual_seed(0)
    return Student(Config()).eval()


def test_own_prosody_is_the_hard_prosody_and_its_f0():
    m, c = student(), Config()
    ids = np.array([0, 5, 17, 40, 0])
    durations = np.array([2, 3, 4, 2, 1])
    condition, f0 = own_prosody(m, ids, durations)
    assert condition.shape == (12, 3) and f0.shape == (12,)
    assert set(np.unique(condition[:, 1])) <= {0.0, 1.0}
    voiced = condition[:, 1] == 1
    assert (f0[~voiced] == 0).all()
    np.testing.assert_allclose(f0[voiced], np.clip(c.pitch_reference_hz * np.exp(condition[voiced, 0]), c.f0_min, c.f0_max),
                               rtol=1e-5)


def test_relabel_writes_new_audio_and_the_condition(tmp_path):
    source = fake_data(tmp_path / "source")
    shard = source / "shards" / "00000"
    (shard / "done.json").write_text(json.dumps({"shard": 0, "files": {f"{a}.npy": "x" for a in ("audio", "ids", "durations", "prosody")}}))
    calls = []

    def speak(ids, f0, speed):
        calls.append((ids, f0.copy(), speed))
        return np.full(len(f0) * 300, 0.25, np.float32)

    m = student()
    relabel(source, tmp_path / "out", m, speak, log=lambda _: None)
    out = tmp_path / "out" / "shards" / "00000"
    rows = [json.loads(line) for line in (shard / "rows.jsonl").read_text().splitlines()]
    assert len(calls) == len(rows)
    for (ids, f0, speed), row in zip(calls, rows):
        assert ids == np.load(shard / "ids.npy")[slice(*row["tokens"])][1:-1].tolist()   # no pads
        assert len(f0) == row["frames"][1] - row["frames"][0]
        assert speed == row["speed"]
    for name in ("ids", "durations", "prosody"):
        assert np.array_equal(np.load(out / f"{name}.npy"), np.load(shard / f"{name}.npy"))
    assert (np.load(out / "audio.npy") == np.load(out / "audio.npy")[0]).all()   # every sample is the new audio
    condition = np.load(out / "condition.npy")
    row = rows[1]
    expected, _ = own_prosody(m, np.load(shard / "ids.npy")[slice(*row["tokens"])],
                              np.load(shard / "durations.npy")[slice(*row["tokens"])])
    np.testing.assert_array_equal(condition[slice(*row["frames"])], expected)
    clips = Clips(tmp_path / "out", "train", Config(), preload=False)
    assert clips[0]["condition"].shape == (clips[0]["prosody"].shape[0], 3)
