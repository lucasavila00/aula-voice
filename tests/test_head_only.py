"""aula_voice.train --head-only and --through-vocos."""

import dataclasses

import pytest
import torch
from test_breath_noise import BREATH
from test_flow import exact_data
from test_train import arguments

from aula_voice import vocos
from aula_voice.config import FLOW
from aula_voice.model import Student, noise_limit
from aula_voice.train import Trainer

HEAD = ("--pitch-labels", "exact", "--source-phase", "seeded", "--source-aperiodic", "--harmonic-limit", "0.1042",
        "--source-fade", "1", "--head-fft", "600", "--unvoiced-noise", "4000", "--breath-noise")


@pytest.mark.parametrize("head", ["convnext-src", "convnext-wave"])
def test_head_only_trains_the_head_of_a_voice_that_samples(tmp_path, monkeypatch, head):
    monkeypatch.setattr(vocos, "load", vocos.Vocos)   # the network with random weights: no download
    torch.manual_seed(1)
    config = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW, head=head)
    start = Student(config).state_dict()
    torch.save({"format": 1, "config": config.to_dict(), "model": start}, tmp_path / "voice.pt")
    args = arguments(exact_data(tmp_path / "data"), tmp_path / "run", *HEAD, "--head", head, "--init-from", str(tmp_path / "voice.pt"), "--head-only",
                     "--through-vocos", str(tmp_path / "voice.pt"), "--phase-loss", "2.0", "--gan-start", "0")
    trainer = Trainer(args, log=lambda _: None)
    trainer.train_step()
    changed = {name for name, value in trainer.system.model.state_dict().items() if not torch.equal(value, start[name])}
    assert changed and all(name.startswith("head.") for name in changed)
    assert trainer.state()["config"]["prosody"] == FLOW and trainer.recipe["head_only"]
    assert not any("vocos" in name or "teacher" in name for name in trainer.system.state_dict())
    assert trainer.validate()["validation_teacher_forced_stft"] > 0


def test_quiet_s_changes_only_the_frames_with_no_voice_between_1500_and_4000_hz():
    torch.manual_seed(2)
    head = Student(BREATH).eval().head
    frames = 60
    condition = torch.zeros(2, frames, 3)
    condition[:, 20:40, 1] = 1.0
    mask = torch.ones(2, frames, dtype=torch.bool)
    mask[1, 50:] = False
    assert bool((noise_limit(head.config, condition, mask) == 4000).any())
    time = torch.arange(frames * 300) / 24000
    wave = (0.1 * torch.sin(2 * torch.pi * 440 * time) + 0.1 * torch.sin(2 * torch.pi * 2500 * time)).expand(2, -1).clone()
    wave[1, 50 * 300:] = 0
    quiet = vocos.quiet_s(wave, head, condition, mask)
    assert torch.allclose(quiet[:, 21 * 300:39 * 300], wave[:, 21 * 300:39 * 300], atol=1e-4)   # with a voice

    def power(x, low, high):
        spectrum = torch.fft.rfft(x[:, 1200:4800] * torch.hann_window(3600)).abs().square()
        frequency = torch.arange(spectrum.shape[1]) * 24000 / 3600
        return spectrum[:, (frequency > low) & (frequency < high)]

    assert torch.allclose(power(quiet, 400, 480).sum(1), power(wave, 400, 480).sum(1), rtol=0.02)   # under 1,500 Hz: the same
    before, after = power(wave, 2000, 3000), power(quiet, 2000, 3000)
    assert (after.amax(1) / after.sum(1) < 0.3 * before.amax(1) / before.sum(1)).all()   # the tone is a noise now
    assert ((10 * torch.log10(after.sum(1) / before.sum(1))).abs() < 3).all()            # at its level
