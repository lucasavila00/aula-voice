"""A larger inverse STFT in the head (issue #90, arm 15): Config.head_fft, the hop stays 300."""

import json
import math

import numpy as np
import pytest
import torch
from test_train import arguments, fake_data

from aula_voice.config import Config
from aula_voice.model import Student, hann, parameter_counts
from aula_voice.train import EXPORT_MIN_SNR_DB, Trainer

WIDE = Config(head_fft=2400)
HOP = WIDE.hop


def test_the_configuration():
    assert Config.from_dict(WIDE.to_dict()) == WIDE and WIDE.istft_fft == 2400
    # Off by default: the configuration of every older model has no new key.
    assert "head_fft" not in Config().to_dict() and Config().istft_fft == Config().n_fft
    assert Config(head_fft=600).istft_fft == 600   # issue #122: a 25 ms window
    for bad in (2500, 450, 300):
        with pytest.raises(ValueError, match="head_fft"):
            Config(head_fft=bad)
    with pytest.raises(ValueError, match="head_fft"):
        Config(head="source-filter", head_fft=2400)
    counts, default = parameter_counts(Student(WIDE)), parameter_counts(Student(Config()))
    # Twice the bins, each with a log magnitude and a phase.
    assert counts["head"] - default["head"] == 2 * (1201 - 601) * (256 + 1)


def frames_of(wave, size, hop, frames):
    """The windowed spectrum [1, frames, size/2 + 1] of frame t over samples
    [t*hop - (size - hop)/2, t*hop + (size + hop)/2): the frames that istft_crop puts back."""
    pad = (size - hop) // 2
    segments = torch.nn.functional.pad(wave, (pad, pad)).unfold(-1, size, hop)[:, :frames]
    return torch.fft.rfft(segments * hann(size), dim=-1)


@pytest.mark.parametrize("size", [600, 1200, 2400, 3600])
def test_the_inverse_stft_round_trips(size):
    """The head's inverse STFT gives back a signal from its own windowed spectrum."""
    torch.manual_seed(0)
    config = Config(head_fft=size if size != 1200 else 0)
    head = Student(config).head.eval()
    frames = 40
    t = torch.arange(frames * HOP, dtype=torch.float64) / config.sample_rate
    wave = (0.3 * torch.sin(2 * math.pi * 220 * t) + 0.1 * torch.sin(2 * math.pi * 5130 * t)).float()[None]
    wave = wave + 0.01 * torch.randn(wave.shape)
    spectrum = frames_of(wave, size, HOP, frames)
    assert spectrum.shape[-1] == head.bins == size // 2 + 1
    head.spectrum = lambda hidden, condition, mask: (spectrum.real, spectrum.imag)
    with torch.no_grad():
        out = head(torch.zeros(1, frames, config.channels), torch.zeros(1, frames, 3))
    assert out.shape == wave.shape
    torch.testing.assert_close(out, wave, atol=1e-5, rtol=0)


def test_a_training_step_saves_and_resumes(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    trainer = Trainer(arguments(data, out, "--head-fft", "2400"), log=lambda _: None)
    assert trainer.system.model.head.bins == 1201
    for _ in range(2):   # the second step is in the adversarial phase
        assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    assert Trainer(arguments(data, out, "--head-fft", "2400"), log=lambda _: None).step == 2
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out), log=lambda _: None)


def test_the_export_matches_pytorch(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    args = arguments(data, out, "--head-fft", "2400", "--sample-every", "1", "--eval-every", "0", "--log-every", "1")
    args.steps, args.export_check = 1, True
    assert Trainer(args, log=lambda _: None).run() == 0
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    check = next(r for r in records if "export_snr_db" in r)
    assert check["export_pass"] and check["export_snr_db"] >= EXPORT_MIN_SNR_DB


def test_init_from_keeps_all_but_the_head_bins():
    """--init-from a model with the default head into a 600 head (issue #122): every weight loads, except the
    head's weights whose shape follows the bins, which start fresh. A change outside the head is an error."""
    from aula_voice.train import load_matching

    torch.manual_seed(0)
    old = Student(Config(head="convnext-src", source_aperiodic=True))
    new = Student(Config(head="convnext-src", source_aperiodic=True, head_fft=600))
    before = {k: v.clone() for k, v in new.state_dict().items()}
    fresh = load_matching(new, old.state_dict())
    assert fresh == ["head.out.bias", "head.out.weight", "head.source_in.weight"]
    for name, value in new.state_dict().items():
        assert torch.equal(value, before[name] if name in fresh else old.state_dict()[name]), name
    with pytest.raises(ValueError, match="does not fit"):
        load_matching(Student(Config(head="convnext-src", source_aperiodic=True, channels=128)), old.state_dict())
