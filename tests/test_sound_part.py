"""aula_voice.pretrain --sound-part"""

import dataclasses

import pytest
import torch
from test_breath_noise import BREATH
from test_flow import exact_data
from test_pretrain import arguments

from aula_voice import bigvgan_critics, critics
from aula_voice.config import FLOW
from aula_voice.model import Student
from aula_voice.pretrain import Trainer

HEAD = ("--head", "convnext-src", "--pitch-labels", "exact", "--source-phase", "seeded", "--source-aperiodic",
        "--harmonic-limit", "0.1042", "--source-fade", "1", "--head-fft", "600", "--unvoiced-noise", "4000", "--breath-noise")


def random_bigvgan(sample_rate):
    """The critics with random weights and random filters: no download."""
    model = bigvgan_critics.Critics(sample_rate)
    for critic in model.mrd:
        for buffer in critic.buffers():
            buffer.normal_(0, 0.1).abs_()
    return model


@pytest.fixture
def flags(tmp_path, monkeypatch):
    """The arguments of a run on a voice that samples its pitch"""
    monkeypatch.setattr(critics, "load", critics.Critics)
    monkeypatch.setattr(bigvgan_critics, "load", random_bigvgan)
    torch.manual_seed(1)
    config = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW)
    voice = str(tmp_path / "voice.pt")
    torch.save({"format": 1, "config": config.to_dict(), "model": Student(config).state_dict()}, voice)
    return (exact_data(tmp_path / "data"), tmp_path / "run", *HEAD, "--init-from", voice, "--sound-part",
            "--critic-weights", "0.5", "0.1", "--crop-samples", "4096", "--crops", "1")


def changed(module, before):
    return {name for name, value in module.state_dict().items() if not torch.equal(value, before[name])}


def test_the_critics_train_alone_and_then_only_the_sound_part_trains_with_them(flags):
    args = arguments(*flags)   # --gan-start 1
    trainer = Trainer(args, log=lambda _: None)
    voice, judges = ({k: v.clone() for k, v in m.state_dict().items()} for m in (trainer.system.model, trainer.critics))
    first = trainer.train_step()
    assert not changed(trainer.system.model, voice)
    assert {name.split(".")[1] for name in changed(trainer.critics, judges)} == {"0", "1"}   # both sets
    second = trainer.train_step()
    assert {name.split(".")[0] for name in changed(trainer.system.model, voice)} == {"acoustic_stack", "head"}
    assert all(torch.isfinite(torch.tensor(value)) for step in (first, second) for value in step.values())
    assert second["adversarial"] > 0 and second["feature_matching"] > 0
    assert trainer.state()["config"]["prosody"] == FLOW
    assert trainer.validate()["validation_teacher_forced_mel"] > 0

    trainer.save()
    again = Trainer(args, log=lambda _: None)
    assert again.step == 2 and not changed(again.critics, trainer.critics.state_dict())
    for old, new in ((trainer.optimizer, again.optimizer), (trainer.critic_optimizer, again.critic_optimizer)):
        old, new = old.state_dict()["state"], new.state_dict()["state"]
        assert old and all(torch.equal(value, new[i][name]) for i, values in old.items() for name, value in values.items())


def test_the_text_part_trains_too_for_another_language(flags):
    trainer = Trainer(arguments(*flags, "--text-part"), log=lambda _: None)
    voice = {k: v.clone() for k, v in trainer.system.model.state_dict().items()}
    trainer.train_step()
    assert not changed(trainer.system.model, voice)
    trainer.train_step()
    assert {name.split(".")[0] for name in changed(trainer.system.model, voice)} == {"acoustic_stack", "head", "tokens", "encoder", "prosody_stack"}


@pytest.mark.parametrize("extra, message", [(("--phase-loss", "2"), "its own losses"), (("--head-fft", "0"), "other settings")])
def test_flags_that_do_not_fit_are_an_error(flags, extra, message):
    with pytest.raises(ValueError, match=message):
        Trainer(arguments(*flags, *extra), log=lambda _: None)
