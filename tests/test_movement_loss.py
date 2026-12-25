"""The loss on the size of the fast movement of the envelope (losses.MovementLoss, --movement-loss)."""

import numpy as np
import torch
from test_time_noise import FLAGS, TIME
from test_train import arguments, fake_data

from aula_voice.losses import MovementLoss
from aula_voice.train import Trainer

FRAMES = 80


def glide(depth, phase=0.0):
    """Noise whose level below and above 1 kHz moves 16 times a second, in opposite directions, by `depth` dB."""
    generator = torch.Generator().manual_seed(1)
    spectrum = torch.fft.rfft(torch.randn(FRAMES * TIME.hop, generator=generator))
    high = torch.fft.rfftfreq(FRAMES * TIME.hop, 1 / TIME.sample_rate) > 1000
    parts = [torch.fft.irfft(spectrum * keep) for keep in (~high, high)]
    time = torch.arange(FRAMES * TIME.hop) / TIME.sample_rate
    level = 10 ** (depth * torch.sin(2 * torch.pi * 16 * time + phase) / 20)
    return (0.1 * (parts[0] * level + parts[1] / level))[None]


def test_the_loss_sees_the_size_and_not_the_time_of_the_movement():
    loss, voiced = MovementLoss(TIME), torch.ones(1, FRAMES, dtype=torch.bool)
    target = glide(6)
    assert float(loss(target, target, voiced)[0]) == 0
    late, small, large = (loss(wave, target, voiced) for wave in (glide(6, 1.5), glide(2), glide(12)))
    assert float(late[0]) < 0.35 * min(float(small[0]), float(large[0]))
    assert float(small[1]) < 0.8 < float(late[1]) < 1.2 < float(large[1])


def test_the_loss_makes_a_small_movement_larger_and_ignores_unvoiced_frames():
    loss, voiced = MovementLoss(TIME), torch.ones(1, FRAMES, dtype=torch.bool)
    depth = torch.tensor(2.0, requires_grad=True)
    loss(glide(depth), glide(6), voiced)[0].backward()
    assert float(depth.grad) < 0
    voiced[:, 40:] = False
    changed = glide(6)
    changed[:, 45 * TIME.hop:] = 0
    assert float(loss(changed, glide(6), voiced)[0]) < 1e-3


def test_training_with_the_loss(tmp_path):
    data = fake_data(tmp_path / "data")
    trainer = Trainer(arguments(data, tmp_path / "run", *FLAGS, "--movement-loss", "3"), log=lambda _: None)
    values = trainer.train_step()
    assert np.isfinite(list(values.values())).all() and values["movement"] > 0
    assert trainer.recipe["movement_loss"] == 3
    assert "movement_loss" not in Trainer(arguments(data, tmp_path / "off", *FLAGS), log=lambda _: None).recipe


def test_a_goal_above_the_target_adds_most_to_a_small_movement():
    voiced = torch.ones(1, FRAMES, dtype=torch.bool)
    plain, more = MovementLoss(TIME), MovementLoss(TIME, 1.1)
    small, large = (1 / float(more(glide(d), glide(d), voiced)[1]) for d in (1, 6))
    assert small > large > 1
    assert float(plain(glide(1), glide(1), voiced)[1]) == 1
