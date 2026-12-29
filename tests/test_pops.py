"""The pulses in the highs of the voiced frames (Config.pops)."""

import dataclasses
import math

import pytest
import torch

from aula_voice.config import Config
from aula_voice.model import POP_PHASES, POP_PLACE, ConvNeXtSourceHead, harmonic_train, length_mask, running_phase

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


@torch.no_grad()
@pytest.mark.parametrize("hz", (50.0, 131.0))
def test_a_voice_at_48_khz_has_the_same_pulses_up_to_its_own_top(hz):
    wide = dataclasses.replace(POPS, sample_rate=48000, hop=600, n_fft=2400, head_fft=1200, harmonic_limit=0.0521)
    condition = torch.zeros(1, FRAMES, 3)
    condition[..., 0] = math.log(hz / PLAIN.pitch_reference_hz)
    levels = []
    for c in (POPS, wide):
        f0 = torch.full((1, FRAMES), hz)
        wave = harmonic_train(f0, c.sample_rate, c.hop, Config.harmonic_limit, POP_PHASES)[0]
        theta = running_phase(f0, c.sample_rate, c.hop)[0][0]
        step = 2 * math.pi * hz / c.sample_rate
        first = int(wave[:round(c.sample_rate / hz)].argmax())
        assert abs(float(torch.remainder(theta[first] - POP_PLACE + math.pi, 2 * math.pi)) - math.pi) <= 0.51 * step
        levels.append(ConvNeXtSourceHead(c).pop_spectrum(condition, None)[0, 5:-5].abs().square().mean(0))
    low, high = levels
    band = slice(65, 275)   # above the limit of the source, up to 11 kHz
    assert float(high[band].mean() / low[band].mean()) == pytest.approx(1, abs=0.01)
    assert float(high[500:555].mean() / high[band].mean()) == pytest.approx(1, abs=0.05)   # 20 to 22 kHz
