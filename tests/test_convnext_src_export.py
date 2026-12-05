"""The ONNX export of the head convnext-src (issue #90): the source is in the graph."""

import json
import math
import warnings

import numpy as np
import onnxruntime as ort
import pytest
import torch
from test_train import arguments, fake_data
from torch import nn

from aula_voice.config import Config
from aula_voice.export import SourceGraph, export, export_head
from aula_voice.model import Student
from aula_voice.train import EXPORT_MIN_SNR_DB_SOURCE, Trainer, snr_db

SRC = Config(head="convnext-src", source_phase="seeded")


def tokens(length, seed):
    ids = torch.randint(16, 170, (1, length), generator=torch.Generator().manual_seed(seed))
    ids[0, 0] = ids[0, -1] = 0
    return ids


def session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def gliding_condition(frames, seed=0):
    """A pitch curve that moves over most of the range (50 to 600 Hz), voiced."""
    steps = torch.randn(1, frames, generator=torch.Generator().manual_seed(seed)) * 0.08
    condition = torch.zeros(1, frames, 3)
    condition[..., 0] = torch.cumsum(steps, 1).clamp(-1.4, 1.1)
    condition[..., 1] = 1.0
    return condition


class Source(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.source = SourceGraph(config)

    def forward(self, f0):
        return self.source.wave(f0)


def test_the_source_in_the_graph_is_the_source_of_the_head(tmp_path):
    head = Student(SRC).head.eval()
    condition = gliding_condition(300)
    # The input is F0 in Hz: a rounding difference in exp() would change F0 by 1e-7, and the phase of the
    # high harmonics adds that up over the utterance.
    f0 = head.frequency(condition[..., 0])
    path = tmp_path / "source.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(Source(SRC), (f0,), str(path), input_names=["f0"],
                          dynamic_axes={"f0": {1: "frames"}}, opset_version=17, dynamo=False)
    wave, = session(path).run(None, {"f0": f0.numpy()})
    with torch.no_grad():
        expected = head.source(condition, None).numpy()
    # The sum of up to 226 harmonics with unit power: rounding of float32 only.
    assert wave.shape == expected.shape and np.abs(wave - expected).max() < 1e-4


def test_the_head_graph_gives_the_audio_of_pytorch(tmp_path):
    torch.manual_seed(0)
    model = Student(SRC).eval()
    path = export_head(model, tmp_path / "head.onnx")
    hidden, condition = torch.randn(1, 80, SRC.channels), gliding_condition(80, seed=1)
    audio, = session(path).run(None, {"hidden": hidden.numpy(), "condition": condition.numpy()})
    with torch.no_grad():
        expected = model.head(hidden, condition).numpy()
    assert audio.shape == expected.shape and snr_db(expected, audio) >= EXPORT_MIN_SNR_DB_SOURCE


@pytest.mark.parametrize("length", [12, 40])
def test_the_whole_graph_gives_the_audio_and_durations_of_pytorch(tmp_path, length):
    torch.manual_seed(0)
    model = Student(SRC).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = export(model, tmp_path / "student.onnx")
    ids = tokens(length, seed=length)
    audio, durations = session(path).run(None, {"input_ids": ids.numpy(), "voice": np.array([0]),
                                                 "speed": np.array([1.0], dtype=np.float32)})
    wave, _, expected = model.synthesize(ids, torch.tensor([length]), torch.tensor([0]))
    assert np.array_equal(durations, expected.numpy())
    assert audio.shape == tuple(wave.shape) and snr_db(wave.numpy(), audio) >= EXPORT_MIN_SNR_DB_SOURCE
    # The same graph gives the same bytes on every run: no noise.
    again, _ = session(path).run(None, {"input_ids": ids.numpy(), "voice": np.array([0]),
                                        "speed": np.array([1.0], dtype=np.float32)})
    assert np.array_equal(audio, again)


def test_the_pulse_source_does_not_export(tmp_path):
    with pytest.raises(ValueError, match="seeded"):
        export(Student(Config(head="convnext-src")), tmp_path / "student.onnx")


def test_the_lowest_pitch_has_all_its_harmonics():
    graph = SourceGraph(SRC)
    assert graph.top == math.ceil(SRC.harmonic_limit * SRC.sample_rate / SRC.f0_min)


def test_the_training_export_check_passes(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    args = arguments(data, out, "--head", "convnext-src", "--source-phase", "seeded", "--sample-every", "1",
                     "--eval-every", "0", "--log-every", "1")
    args.steps, args.export_check = 1, True
    assert Trainer(args, log=lambda _: None).run() == 0
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    check = next(r for r in records if "export_snr_db" in r)
    assert check["export_durations_equal"] and check["export_pass"]
