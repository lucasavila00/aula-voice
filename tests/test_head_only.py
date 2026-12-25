"""aula_voice.train --head-only and --quiet-s, and the head convnext-vocos."""

import dataclasses

import pytest
import torch
from test_breath_noise import BREATH
from test_flow import exact_data
from test_train import arguments

from aula_voice import vocos
from aula_voice.config import FLOW
from aula_voice.model import Student
from aula_voice.quiet_s import hissing, quiet_s
from aula_voice.text import VOCAB
from aula_voice.train import Trainer

HEAD = ("--pitch-labels", "exact", "--source-phase", "seeded", "--source-aperiodic", "--harmonic-limit", "0.1042",
        "--source-fade", "1", "--head-fft", "600", "--unvoiced-noise", "4000", "--breath-noise")


def random_vocos():
    """The network with random weights: no download."""
    model = vocos.Vocos()
    model.filters.uniform_(0, 0.01)
    return model


@pytest.mark.parametrize("head, target", [("convnext-src", True), ("convnext-vocos", False)])
def test_head_only_trains_the_head_of_a_voice_that_samples(tmp_path, monkeypatch, head, target):
    monkeypatch.setattr(vocos, "load", random_vocos)
    torch.manual_seed(1)
    config = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW)
    start = Student(config).state_dict()
    voice = str(tmp_path / "voice.pt")
    torch.save({"format": 1, "config": config.to_dict(), "model": start}, voice)
    args = arguments(exact_data(tmp_path / "data"), tmp_path / "run", *HEAD, "--head", head, "--init-from", voice, "--head-only",
                     *(("--quiet-s", voice) if target else ()), "--phase-loss", "2.0", "--gan-start", "0")
    trainer = Trainer(args, log=lambda _: None)
    trainer.train_step()
    state = trainer.system.model.state_dict()
    changed = {name for name in start if not torch.equal(state[name], start[name])}
    assert changed and all(name.startswith("head.") for name in changed)
    if head == "convnext-vocos":   # both parts
        assert trainer.optimizer.state[trainer.system.model.head.vocos.out.weight]["exp_avg"].abs().sum() > 0
    assert trainer.state()["config"]["prosody"] == FLOW and trainer.recipe["head_only"]
    assert not any("teacher" in name for name in trainer.system.state_dict())
    assert trainer.validate()["validation_teacher_forced_stft"] > 0


def test_a_hiss_is_not_the_silence_or_the_burst_of_a_stop():
    tokens = torch.tensor([[VOCAB[s] for s in "sætʧ"]])
    power = torch.tensor([[1., 1, 9, 9, 0, 5, 0, 0, 8, 4, 1]])   # two frames of each token, and five of the last
    assert hissing(tokens, torch.tensor([[2, 2, 2, 5]]), power)[0].tolist() == [True] * 2 + [False] * 7 + [True] * 2


def test_quiet_s_changes_only_an_s_between_1500_and_4000_hz():
    torch.manual_seed(2)
    head = Student(BREATH).eval().head
    frames = 60
    tokens, durations = torch.tensor([[VOCAB["s"], VOCAB["æ"], VOCAB["t"]]] * 2), torch.tensor([[20, 20, 20]] * 2)
    condition = torch.zeros(2, frames, 3)
    condition[:, 20:40, 1] = 1.0
    mask = torch.ones(2, frames, dtype=torch.bool)
    time = torch.arange(frames * 300) / 24000
    wave = (0.1 * torch.sin(2 * torch.pi * 440 * time) + 0.1 * torch.sin(2 * torch.pi * 2500 * time)).expand(2, -1)
    quiet = quiet_s(wave, head, tokens, durations, condition, mask)
    assert torch.allclose(quiet[:, 21 * 300:], wave[:, 21 * 300:], atol=1e-4)   # the vowel, and the t

    def power(x, low, high):
        spectrum = torch.fft.rfft(x[:, 1200:4800] * torch.hann_window(3600)).abs().square()
        frequency = torch.arange(spectrum.shape[1]) * 24000 / 3600
        return spectrum[:, (frequency > low) & (frequency < high)]

    assert torch.allclose(power(quiet, 400, 480).sum(1), power(wave, 400, 480).sum(1), rtol=0.02)   # under 1,500 Hz: the same
    before, after = power(wave, 2000, 3000), power(quiet, 2000, 3000)
    assert (after.amax(1) / after.sum(1) < 0.3 * before.amax(1) / before.sum(1)).all()   # the tone is a noise now
    assert ((10 * torch.log10(after.sum(1) / before.sum(1))).abs() < 3).all()            # at its level
