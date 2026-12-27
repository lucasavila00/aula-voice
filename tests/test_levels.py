"""The levels of the highs of the voiced frames (Config.high_levels, aula_voice.levels)."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from test_breath_noise import BREATH

from aula_voice.avw2 import dtype_of
from aula_voice.config import FLOW, Config
from aula_voice.export import export
from aula_voice.flow import CURVES, LEVEL_SEED, ProsodyFlow, noise
from aula_voice.learn_flow import start
from aula_voice.levels import BANDS, FLOOR, MEAN, SCALE, high_levels
from aula_voice.model import Student
from aula_voice.release import CONFIG, load, release

VOICE = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW)
IDS = [0, *[50, 60, 70, 176] * 10, 0]
CALL = torch.tensor([IDS]), torch.tensor([len(IDS)]), torch.tensor([0])


def voice(config):
    """A voice with random weights."""
    torch.manual_seed(1)
    model = Student(config).eval()
    torch.nn.init.normal_(model.prosody_flow.out.weight, std=0.1)
    model.prosody_flow.mean[0] = -1.0
    if config.high_levels:
        torch.nn.init.normal_(model.head.level_in.weight, std=0.2)
        torch.nn.init.normal_(model.head.level_out.weight, std=0.1)
    return model


def test_the_levels_are_the_log_power_of_35_bands_of_the_voiced_frames():
    frames, at = 40, torch.arange(40 * 300) / 24000
    voicing = (torch.arange(frames) < 30).float()[None]
    levels = high_levels(0.1 * torch.sin(2 * math.pi * 6100 * at)[None], voicing)
    assert levels.shape == (1, frames, BANDS) == (1, frames, 35)
    assert (levels[0, 1:29].argmax(-1) == 5).all()   # 6,000 to 6,200 Hz
    assert not levels[0, 30:].any()   # unvoiced
    silence = high_levels(torch.zeros(1, frames * 300), voicing)
    assert silence[0, :30].numpy() == pytest.approx((math.log(FLOOR) - MEAN) / SCALE)


def test_the_levels_have_their_own_noise():
    flow = ProsodyFlow(dataclasses.replace(VOICE, high_levels=True))
    got = flow.noise(50, 7)
    assert torch.equal(got[:, :CURVES], noise(50, 7)) and torch.equal(got[:, CURVES:], noise(50, 7 + LEVEL_SEED, BANDS))


def test_a_voice_that_gets_the_levels_sounds_the_same_at_the_start(tmp_path):
    before = voice(VOICE)
    torch.save({"format": 1, "config": VOICE.to_dict(), "model": before.state_dict()}, tmp_path / "start.pt")
    after, _ = start(tmp_path / "start.pt", high_levels=True)
    assert after.config == dataclasses.replace(VOICE, high_levels=True)
    # Another size of a matrix gives another rounding, and the phase of the source makes it larger.
    assert torch.allclose(after.synthesize(*CALL)[0], before.synthesize(*CALL)[0], atol=5e-3)


def test_an_unvoiced_frame_has_no_levels():
    model, got = voice(dataclasses.replace(VOICE, high_levels=True)), []
    sample, decode = model.predict_prosody, model.decode

    def half_voiced(*inputs, **plan):
        states, curves = sample(*inputs, **plan)
        curves[:, ::2, 1], curves[:, 1::2, 1] = -1, 1
        return states, curves

    model.predict_prosody = half_voiced
    model.decode = lambda *inputs: got.append(inputs[3]) or decode(*inputs)
    model.synthesize(*CALL)
    assert not got[0][0, ::2].any() and got[0][0, 1::2].all()


def test_the_release_has_the_levels(tmp_path):
    """config.json has the setting, and the ONNX graph makes the levels and the sound of the model."""
    onnxruntime = pytest.importorskip("onnxruntime")
    assert "high_levels" not in VOICE.to_dict()
    config = dataclasses.replace(VOICE, high_levels=True)
    model = voice(config)
    torch.save({"config": config.to_dict(), "model": model.state_dict()}, tmp_path / "voice.pt")
    release(tmp_path / "voice.pt", tmp_path / "out", onnx=False)
    assert json.loads((tmp_path / "out" / CONFIG).read_text())["student_config"]["high_levels"] is True
    assert load(tmp_path / "out").config == Config.from_dict(config.to_dict()) == config

    session = onnxruntime.InferenceSession(str(export(model, tmp_path / "voice.onnx")), providers=["CPUExecutionProvider"])
    audio, durations = session.run(None, {"input_ids": np.array([IDS]), "voice": np.array([0]), "speed": np.array([1.0], dtype=np.float32)})
    wave, _, wanted = model.synthesize(*CALL)
    assert np.array_equal(durations, wanted.numpy())
    error = audio[0] - wave[0].numpy()
    assert 10 * np.log10(np.square(wave[0].numpy()).sum() / np.square(error).sum()) > 40


def test_the_weights_of_the_levels_have_the_storage_of_their_part():
    assert dtype_of("model.head.level_in.weight", (35, 256)) == dtype_of("model.head.level_out.weight", (35, 301)) == "i8"
    assert dtype_of("model.prosody_flow.curves.weight", (38, 128)) == dtype_of("model.prosody_flow.out.weight", (128, 38)) == "f16"
