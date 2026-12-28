"""The noise that beats with the voice (Config.pulse_noise)."""

import dataclasses
import math

import torch

from aula_voice.config import Config
from aula_voice.model import ConvNeXtSourceHead, length_mask

PLAIN = Config(head="convnext-src", head_fft=600, source_aperiodic=True, harmonic_limit=0.1042, source_fade=1.0, unvoiced_noise=4000.0)
PULSED = dataclasses.replace(PLAIN, pulse_noise=True)
FRAMES = 60


def heads():
    """(a head with no beat, the same head with the new part, its inputs)"""
    torch.manual_seed(0)
    plain = ConvNeXtSourceHead(PLAIN).eval()
    pulsed = ConvNeXtSourceHead(PULSED).eval()
    pulsed.load_state_dict(plain.state_dict(), strict=False)
    condition = torch.zeros(1, FRAMES, 3)
    condition[..., 0] = math.log(120 / PLAIN.pitch_reference_hz)
    condition[..., 1] = 1.0
    return plain, pulsed, torch.randn(1, FRAMES, PLAIN.channels), condition


@torch.no_grad()
def test_a_voice_that_gets_the_beat_sounds_the_same_at_the_start():
    plain, pulsed, hidden, condition = heads()
    torch.testing.assert_close(pulsed(hidden, condition), plain(hidden, condition), rtol=0, atol=0)
    assert "pulse_noise" not in PLAIN.to_dict() and Config.from_dict(PULSED.to_dict()) == PULSED


@torch.no_grad()
def test_the_noise_beats_at_the_pitch_and_only_in_voiced_frames():
    _, head, hidden, condition = heads()
    head.out.weight.zero_()
    head.out.bias[:head.bins] = -30.0   # no harmonic part, and an even level of the noise
    head.pulse_out.bias[:head.bins] = 0.9   # 1 + 0.9 cos(theta)
    wave = head(hidden, condition)[0].double()
    power = wave[1200:-1200] ** 2

    def beat(x, hz):
        return abs((x * torch.exp(-2j * math.pi * hz * torch.arange(len(x)) / PLAIN.sample_rate)).sum() / x.sum())

    assert beat(power, 120.0) > 0.4 and beat(power, 95.0) < 0.1
    condition[..., 1] = 0.0
    even = head(hidden, condition)
    head.pulse_out.bias.zero_()
    torch.testing.assert_close(head(hidden, condition), even, rtol=0, atol=0)


@torch.no_grad()
def test_a_row_of_a_batch_sounds_as_alone():
    _, head, hidden, condition = heads()
    torch.nn.init.normal_(head.pulse_out.weight, std=0.01)
    alone = head(hidden[:, :40], condition[:, :40])
    mask = length_mask(torch.tensor([40, FRAMES]), FRAMES)
    batch = head(hidden.expand(2, -1, -1), condition.expand(2, -1, -1), mask)
    torch.testing.assert_close(batch[:1, :40 * PLAIN.hop], alone, rtol=0, atol=2e-4)
