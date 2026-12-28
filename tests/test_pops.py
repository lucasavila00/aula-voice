"""The pulses in the highs of the voiced frames (Config.pops)."""

import dataclasses
import math

import torch

from aula_voice.config import Config
from aula_voice.model import ConvNeXtSourceHead, length_mask

PLAIN = Config(head="convnext-src", head_fft=600, source_aperiodic=True, harmonic_limit=0.1042, source_fade=1.0, unvoiced_noise=4000.0)
POPS = dataclasses.replace(PLAIN, pops=True)
FRAMES = 60
PERIOD = 200


def inputs():
    condition = torch.zeros(1, FRAMES, 3)
    condition[..., 0] = math.log(PLAIN.sample_rate / PERIOD / PLAIN.pitch_reference_hz)
    condition[..., 1] = 1.0
    return torch.randn(1, FRAMES, PLAIN.channels), condition


def heads():
    torch.manual_seed(0)
    plain, pops = ConvNeXtSourceHead(PLAIN).eval(), ConvNeXtSourceHead(POPS).eval()
    pops.load_state_dict(plain.state_dict(), strict=False)
    return plain, pops


def highs(wave):
    spectrum = torch.fft.rfft(wave.double())
    spectrum[:int(6000 * len(wave) / PLAIN.sample_rate)] = 0
    return torch.fft.irfft(spectrum, len(wave))


@torch.no_grad()
def test_the_highs_have_one_sharp_pulse_in_each_period():
    _, head = heads()
    head.out.weight.zero_()
    head.pop_out.bias[:head.bins] = 20.0   # all of the power
    hidden, condition = inputs()
    power = highs(head(hidden, condition)[0])[4800:9600].square().reshape(-1, PERIOD).mean(0)
    top = int(power.argmax())
    near = torch.arange(top - 10, top + 11) % PERIOD
    assert power[near].sum() > 0.8 * power.sum()


@torch.no_grad()
def test_an_unvoiced_frame_and_a_share_of_0_sound_as_before():
    plain, head = heads()
    hidden, condition = inputs()
    assert not torch.allclose(head(hidden, condition), plain(hidden, condition), atol=1e-4)
    unvoiced = condition.clone()
    unvoiced[..., 1] = 0.0
    torch.testing.assert_close(head(hidden, unvoiced), plain(hidden, unvoiced), rtol=0, atol=0)
    head.pop_out.bias[:head.bins] = -60.0
    torch.testing.assert_close(head(hidden, condition), plain(hidden, condition), rtol=0, atol=1e-5)


@torch.no_grad()
def test_a_row_of_a_batch_sounds_as_alone():
    _, head = heads()
    hidden, condition = inputs()
    alone = head(hidden[:, :40], condition[:, :40])
    mask = length_mask(torch.tensor([40, FRAMES]), FRAMES)
    batch = head(hidden.expand(2, -1, -1), condition.expand(2, -1, -1), mask)
    torch.testing.assert_close(batch[:1, :40 * PLAIN.hop], alone, rtol=0, atol=2e-4)


def test_the_config_of_a_voice_without_them_is_as_it_was():
    assert "pops" not in PLAIN.to_dict() and Config.from_dict(POPS.to_dict()) == POPS
