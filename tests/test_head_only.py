"""aula_voice.train --head-only and --through-vocos."""

import dataclasses

import pytest
import torch
from test_breath_noise import BREATH
from test_flow import exact_data
from test_train import arguments

from aula_voice import vocos
from aula_voice.config import FLOW
from aula_voice.model import Student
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
