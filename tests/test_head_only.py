"""aula_voice.train --head-only, --quiet-s and --vocos-recipe, and the head convnext-vocos."""

import dataclasses

import pytest
import torch
from test_breath_noise import BREATH
from test_flow import exact_data
from test_train import arguments

from aula_voice import bigvgan_critics, critics, vocos
from aula_voice.config import FLOW
from aula_voice.model import Student
from aula_voice.quiet_s import quiet_s
from aula_voice.train import Trainer

HEAD = ("--pitch-labels", "exact", "--source-phase", "seeded", "--source-aperiodic", "--harmonic-limit", "0.1042",
        "--source-fade", "1", "--head-fft", "600", "--unvoiced-noise", "4000", "--breath-noise")


def random_vocos():
    """The network with random weights: no download."""
    model = vocos.Vocos()
    model.filters.uniform_(0, 0.01)
    return model


def random_bigvgan(_):
    model = bigvgan_critics.Critics()
    for critic in model.mrd:
        for buffer in critic.buffers():
            buffer.normal_(0, 0.1).abs_()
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
                     *(("--quiet-s", voice, "--unvoiced-noise", "1500") if target else ()), "--phase-loss", "2.0", "--gan-start", "0")
    trainer = Trainer(args, log=lambda _: None)
    trainer.train_step()
    state = trainer.system.model.state_dict()
    changed = {name for name in start if not torch.equal(state[name], start[name])}
    assert changed and all(name.startswith("head.") for name in changed)
    if head == "convnext-vocos":   # both parts
        assert trainer.optimizer.state[trainer.system.model.head.vocos.out.weight]["exp_avg"].abs().sum() > 0
    assert trainer.state()["config"]["unvoiced_noise"] == (1500 if target else 4000)
    assert trainer.state()["config"]["prosody"] == FLOW and trainer.recipe["head_only"]
    assert not any("teacher" in name for name in trainer.system.state_dict())
    assert trainer.validate()["validation_teacher_forced_stft"] > 0


def test_quiet_s_changes_only_the_frames_with_no_voice_between_1500_and_4000_hz():
    torch.manual_seed(2)
    head = Student(BREATH).eval().head
    frames = 60
    condition = torch.zeros(2, frames, 3)
    condition[:, 20:40, 1] = 1.0
    mask = torch.ones(2, frames, dtype=torch.bool)
    time = torch.arange(frames * 300) / 24000
    wave = (0.1 * torch.sin(2 * torch.pi * 440 * time) + 0.1 * torch.sin(2 * torch.pi * 2500 * time)).expand(2, -1)
    quiet = quiet_s(wave, head, condition, mask)
    assert torch.allclose(quiet[:, 21 * 300:39 * 300], wave[:, 21 * 300:39 * 300], atol=1e-4)   # with a voice

    def power(x, low, high):
        spectrum = torch.fft.rfft(x[:, 1200:4800] * torch.hann_window(3600)).abs().square()
        frequency = torch.arange(spectrum.shape[1]) * 24000 / 3600
        return spectrum[:, (frequency > low) & (frequency < high)]

    assert torch.allclose(power(quiet, 400, 480).sum(1), power(wave, 400, 480).sum(1), rtol=0.02)   # under 1,500 Hz: the same
    before, after = power(wave, 2000, 3000), power(quiet, 2000, 3000)
    assert (after.amax(1) / after.sum(1) < 0.3 * before.amax(1) / before.sum(1)).all()   # the tone is a noise now
    assert ((10 * torch.log10(after.sum(1) / before.sum(1))).abs() < 3).all()            # at its level


@pytest.mark.parametrize("head, judge", [("convnext-src", "vocos"), ("convnext-vocos", "vocos"), ("convnext-src", "bigvgan"), ("convnext-src", "both")])
def test_the_recipe_of_vocos_trains_the_critics_alone_and_then_only_the_sound_part(tmp_path, monkeypatch, head, judge):
    monkeypatch.setattr(vocos, "load", random_vocos)
    monkeypatch.setattr(critics, "load", critics.Critics)
    monkeypatch.setattr(bigvgan_critics, "load", random_bigvgan)
    torch.manual_seed(1)
    config = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW)
    voice = str(tmp_path / "voice.pt")
    torch.save({"format": 1, "config": config.to_dict(), "model": Student(config).state_dict()}, voice)
    args = arguments(exact_data(tmp_path / "data"), tmp_path / "run", *HEAD, "--head", head, "--init-from", voice, "--head-only",
                     "--sound-part", "--vocos-recipe", "--gan-start", "1", "--crop-samples", "4096", "--crops", "1",
                     *(() if judge == "vocos" else ("--critics", judge, "--critics-from", "x", "--critic-weights", *("0.5", "0.1")[judge == "bigvgan":])))
    trainer = Trainer(args, log=lambda _: None)

    def changed(module, before):
        return {name for name, value in module.state_dict().items() if not torch.equal(value, before[name])}

    start, judges = ({k: v.clone() for k, v in m.state_dict().items()} for m in (trainer.system.model, trainer.critics))
    first = trainer.train_step()
    assert not changed(trainer.system.model, start) and changed(trainer.critics, judges)
    second = trainer.train_step()
    assert {name.split(".")[0] for name in changed(trainer.system.model, start)} == {"acoustic_stack", "head"}
    assert all(torch.isfinite(torch.tensor(value)) for step in (first, second) for value in step.values())
    assert second["adversarial"] > 0 and second["feature_matching"] > 0
    trainer.save()
    again = Trainer(args, log=lambda _: None)
    assert again.step == 2 and not changed(again.critics, trainer.critics.state_dict())
    for old, new in ((trainer.optimizer, again.optimizer), (trainer.critic_optimizer, again.critic_optimizer)):
        old, new = old.state_dict()["state"], new.state_dict()["state"]
        assert old and all(torch.equal(value, new[i][name]) for i, values in old.items() for name, value in values.items())
