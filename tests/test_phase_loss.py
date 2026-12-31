"""The phase loss (issue #90, arm 13): instantaneous frequency and group delay against the target."""

import math

import numpy as np
import torch
from test_pretrain import arguments, fake_data

from aula_voice.losses import PhaseLoss
from aula_voice.pretrain import Trainer

RATE = 24000


def harmonics(f0=180.0, seconds=0.5, phases=None, count=40):
    """A sum of harmonics of f0 with a falling level, [1, samples]."""
    t = torch.arange(int(seconds * RATE), dtype=torch.float64) / RATE
    phases = torch.zeros(count + 1) if phases is None else phases
    wave = sum(math.exp(-k / 15) * torch.cos(2 * math.pi * k * f0 * t + phases[k]) for k in range(1, count + 1))
    return (0.1 * wave / wave.abs().max()).float()[None]


def lengths(wave):
    return torch.tensor([wave.shape[-1]])


def test_equal_audio_gives_zero():
    loss = PhaseLoss()
    wave = harmonics()
    frequency, delay = loss(wave, wave.clone(), lengths(wave))
    assert float(frequency) < 1e-12 and float(delay) < 1e-12


def test_other_start_phases_give_a_positive_loss():
    """The same harmonics at the same levels (the same magnitude), with other start phases."""
    loss = PhaseLoss()
    target = harmonics()
    phases = torch.rand(41, generator=torch.Generator().manual_seed(0)) * 2 * math.pi
    predicted = harmonics(phases=phases)
    frequency, delay = loss(predicted, target, lengths(target))
    # The magnitudes are near equal, so the magnitude losses would see almost nothing. Inside the main
    # lobe of a harmonic a start phase moves all bins the same, so only the bins between harmonics see it.
    assert float(delay) > 0.05
    # The phase steps from frame to frame stay those of each harmonic: the IF changes less.
    assert float(frequency) < float(delay)


def test_a_shifted_pitch_moves_the_instantaneous_frequency():
    loss = PhaseLoss()
    target, predicted = harmonics(180.0), harmonics(183.0)
    frequency, _ = loss(predicted, target, lengths(target))
    assert float(frequency) > 0.1


def test_random_phase_is_far():
    """Each bin of each frame at a random phase, with the target's magnitude. Not 1: the inverse STFT and
    the STFT again make neighbouring bins and frames partly agree."""
    loss = PhaseLoss(resolutions=((512, 128),))
    target = harmonics(seconds=1.0)
    spectrum = torch.stft(target, 512, 128, window=torch.hann_window(512), center=True, return_complex=True)
    random = torch.rand(spectrum.shape, generator=torch.Generator().manual_seed(1)) * 2 * math.pi
    predicted = torch.istft(torch.polar(spectrum.abs(), random), 512, 128, window=torch.hann_window(512),
                            center=True, length=target.shape[-1])
    frequency, delay = loss(predicted, target, lengths(target))
    assert float(frequency) > 0.4 and float(delay) > 0.3


def test_silent_bins_do_not_count():
    """Noise far below the loud harmonics changes the loss very little."""
    loss = PhaseLoss()
    target = harmonics()
    noise = 1e-6 * torch.randn(target.shape, generator=torch.Generator().manual_seed(2))
    frequency, delay = loss(target + noise, target, lengths(target))
    assert float(frequency) < 1e-3 and float(delay) < 1e-3


def test_padding_changes_the_loss_very_little():
    loss = PhaseLoss()
    target = harmonics()
    phases = torch.rand(41, generator=torch.Generator().manual_seed(3)) * 2 * math.pi
    predicted = harmonics(phases=phases)
    alone = loss(predicted, target, lengths(target))
    pad = torch.nn.functional.pad
    # Zeros after the end of the row (a batch's padding) change the loss very little.
    zeros = loss(pad(predicted, (0, 4096)), pad(target, (0, 4096)), lengths(target))
    for a, b in zip(alone, zeros):
        assert abs(float(a) - float(b)) < 0.02 * float(a)


def test_the_gradient_is_finite_on_silence():
    loss = PhaseLoss()
    target = harmonics()
    predicted = torch.zeros_like(target, requires_grad=True)
    frequency, delay = loss(predicted, target, lengths(target))
    (frequency + delay).backward()
    assert torch.isfinite(predicted.grad).all()


def test_a_training_step_with_the_phase_loss(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    trainer = Trainer(arguments(data, out, "--phase-loss", "1.0"), log=lambda _: None)
    metrics = trainer.train_step()
    assert np.isfinite(metrics["loss"]) and 0 < metrics["phase"] < 2
    assert {"phase_if", "phase_gd"} <= set(metrics)
    assert "validation_predicted_phase" in trainer.validate()
    trainer.save()
    assert Trainer(arguments(data, out, "--phase-loss", "1.0"), log=lambda _: None).step == 1


def test_off_by_default(tmp_path):
    data = fake_data(tmp_path / "data")
    trainer = Trainer(arguments(data, tmp_path / "run"), log=lambda _: None)
    # The recipe of a run without it has no new key, so older checkpoints still resume.
    assert "phase_loss" not in trainer.recipe
    assert "phase" not in trainer.train_step()
