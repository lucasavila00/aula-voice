"""harmonic_train sums its harmonics in blocks (model.harmonic_sum), not one at a time: only the rounding of
the sum changes. The reference is the loop of commit cdf0e0e (issue #138), written out here."""

import math

import pytest
import torch

from aula_voice.model import SEEDED_PHASES, fade_level, harmonic_train

RATE, HOP = 24000, 240
# The largest difference allowed: the source is a sum of about 100 terms near 1 in float32, times
# sqrt(2 / H) (about 0.14 at the lowest F0 and fade 1). One harmonic at a time gives a rounding error of
# about 1e-6; a different order of the same sum gives a difference of that size.
TOLERANCE = 2e-5


def loop_harmonic_train(f0, sample_rate, hop, limit, phases, fade=0.0):
    """harmonic_train of commit cdf0e0e: one harmonic at a time."""
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = torch.remainder(2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1), 2 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    present = (limit * 2.0 ** fade * sample_rate / frequency).clamp_min(1.0) if fade else harmonics
    top = int(math.ceil(float(present.max()))) if present.numel() else 0
    if top >= len(phases):
        raise ValueError("F0 too low for the table of start phases")
    theta, harmonics, present = theta.float(), harmonics.float(), present.float()
    full = int(math.floor(float(harmonics.min()))) if harmonics.numel() else 0
    wave = torch.zeros_like(theta)
    for k in range(1, top + 1):
        part = torch.cos(k * theta + phases[k])
        if k <= full:
            wave += part
        elif fade:
            wave += (present - (k - 1)).clamp(0.0, 1.0) * fade_level(k, harmonics, fade) * part
        else:
            wave += (harmonics - (k - 1)).clamp(0.0, 1.0) * part
    return wave * torch.sqrt(2.0 / harmonics)


def curves():
    """F0 curves [B, T] in Hz: flat low and high, a glide over the whole range, random walks, a batch."""
    generator = torch.Generator().manual_seed(0)
    walk = 150 * torch.exp(torch.cumsum(torch.randn(3, 80, generator=generator) * 0.08, 1)).clamp(0.3, 4)
    return {
        "flat 50 Hz": torch.full((1, 40), 50.0),
        "flat 600 Hz": torch.full((1, 40), 600.0),
        "glide 50 to 600 Hz": torch.exp(torch.linspace(math.log(50), math.log(600), 120))[None],
        "random walks": walk.clamp(50, 600),
    }


def biggest_difference(device):
    worst = 0.0
    for f0 in curves().values():
        f0 = f0.to(device)
        for limit in (0.1042, 0.2, 0.47):
            for fade in (0.0, 0.5, 1.0):
                if fade and limit * 2 ** fade >= 0.5:
                    continue   # the soft edge must stay below Nyquist (Config.source_fade)
                new = harmonic_train(f0, RATE, HOP, limit, SEEDED_PHASES, fade)
                old = loop_harmonic_train(f0, RATE, HOP, limit, SEEDED_PHASES, fade)
                assert new.shape == old.shape and new.dtype == old.dtype == torch.float32
                worst = max(worst, float((new - old).abs().max()))
    return worst


def test_the_blocks_give_the_loop_up_to_rounding():
    worst = biggest_difference("cpu")
    print(f"max abs difference (cpu): {worst:.3g}")
    assert worst < TOLERANCE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_the_blocks_give_the_loop_up_to_rounding_on_the_gpu():
    worst = biggest_difference("cuda")
    print(f"max abs difference (cuda): {worst:.3g}")
    assert worst < TOLERANCE


def test_same_numbers_on_every_run_and_zero_phases_give_the_loop():
    f0 = curves()["glide 50 to 600 Hz"]
    first = harmonic_train(f0, RATE, HOP, 0.1042, SEEDED_PHASES, 1.0)
    assert torch.equal(first, harmonic_train(f0, RATE, HOP, 0.1042, SEEDED_PHASES, 1.0))
    zero = [0.0] * len(SEEDED_PHASES)
    torch.testing.assert_close(harmonic_train(f0, RATE, HOP, 0.1042, zero),
                               loop_harmonic_train(f0, RATE, HOP, 0.1042, zero), atol=TOLERANCE, rtol=0)


def test_an_empty_curve_gives_an_empty_source():
    assert harmonic_train(torch.zeros(1, 0), RATE, HOP, 0.1042, SEEDED_PHASES, 1.0).shape == (1, 0)
