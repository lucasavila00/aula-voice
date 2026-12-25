"""The loss on the frames of the head that clash in their overlap (losses.frame_agreement), and --head-only."""

import dataclasses

import pytest
import torch
from test_breath_noise import BREATH
from test_flow import exact_data
from test_train import arguments

from aula_voice.config import FLOW, Config
from aula_voice.losses import AGREEMENT_BANDS, frame_agreement
from aula_voice.model import ConvNeXtSourceHead, Student
from aula_voice.train import Trainer

HEAD = ("--pitch-labels", "exact", "--head", "convnext-src", "--source-phase", "seeded", "--source-aperiodic", "--harmonic-limit", "0.1042",
        "--source-fade", "1", "--head-fft", "600", "--unvoiced-noise", "4000", "--breath-noise")


def clash(head, frames, limit=None, mask=None):
    mask = torch.ones(frames.shape[:2], dtype=torch.bool) if mask is None else mask
    return frame_agreement(frames, head.source_spectrum(head.sound(frames, mask), frames.shape[1]), mask, limit, 24000)


def test_only_frames_that_clash_count_and_a_lower_level_does_not_help():
    torch.manual_seed(1)
    head = ConvNeXtSourceHead(Config(head="convnext-src", head_fft=600))
    whole = head.source_spectrum(torch.randn(2, 80 * 300), 80)   # the frames of one sound
    assert clash(head, whole).max() < 1e-6
    mixed = torch.polar(whole.abs(), 6.2832 * torch.rand(whole.shape))   # nothing in common
    shares = clash(head, mixed)
    assert len(shares) == len(AGREEMENT_BANDS) - 1 and ((shares > 0.4) & (shares < 0.6)).all()
    assert torch.allclose(clash(head, mixed * 0.01), shares, rtol=1e-3)
    high = torch.arange(301) * 40 > 4000
    limit = torch.full((2, 80), 4000.0)
    assert torch.allclose(clash(head, torch.where(high, mixed, whole), limit)[3:], torch.zeros(2))   # noise by a rule does not count
    mask = torch.arange(80)[None] < torch.tensor([[80], [40]])
    assert torch.allclose(clash(head, mixed * mask[..., None], mask=mask)[1:], shares[1:], atol=0.06)


def test_head_only_trains_the_head_of_a_voice_that_samples(tmp_path):
    torch.manual_seed(1)
    config = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW)
    start = Student(config).state_dict()
    torch.save({"format": 1, "config": config.to_dict(), "model": start}, tmp_path / "voice.pt")
    args = arguments(exact_data(tmp_path / "data"), tmp_path / "run", *HEAD, "--init-from", str(tmp_path / "voice.pt"), "--head-only",
                     "--agreement", "1", "--phase-loss", "2.0", "--gan-start", "0")
    trainer = Trainer(args, log=lambda _: None)
    metrics = trainer.train_step()
    assert 0 < metrics["clash"] < 3 and metrics["clash"] == pytest.approx(sum(metrics[f"clash_{low}"] for low in AGREEMENT_BANDS[:-1]) / 5)
    changed = {name for name, value in trainer.system.model.state_dict().items() if not torch.equal(value, start[name])}
    assert changed and all(name.startswith("head.") for name in changed)
    assert trainer.state()["config"]["prosody"] == FLOW and trainer.recipe["head_only"]
    assert "validation_teacher_forced_clash" in trainer.validate()
