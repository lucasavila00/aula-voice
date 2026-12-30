"""A voice at 24 kHz as the start of a voice at 48 kHz (aula_voice.to_48k), and what hears 48 kHz in its training."""

import dataclasses
import math

import pytest
import torch
from test_levels import CALL, VOICE, voice
from test_sound_part import random_bigvgan

from aula_voice import bigvgan_critics, critics, to_48k
from aula_voice.config import Config
from aula_voice.levels import bands, high_levels
from aula_voice.model import Student
from aula_voice.rate import half_rate

LEVELS = dataclasses.replace(VOICE, high_levels=True, pops=True)


def both():
    """(a voice at 24 kHz, the same voice at 48 kHz)"""
    old = voice(LEVELS)
    with torch.no_grad():   # levels as in speech
        old.head.out.bias[:] = -1.0
        torch.nn.init.normal_(old.head.pop_out.weight, std=0.01)
    config, weights = to_48k.convert(old.config, old.state_dict())
    new = Student(config).eval()
    new.load_state_dict(weights)
    return old, new


def test_the_new_voice_has_twice_the_samples_in_a_frame():
    old, new = both()
    c = new.config
    assert (c.sample_rate, c.hop, c.n_fft, c.istft_fft, c.harmonic_limit * c.sample_rate) == (48000, 600, 2400, 1200, pytest.approx(2500.8))
    assert Config.from_dict(c.to_dict()) == c and (bands(24000), bands(48000)) == (35, 43)
    with pytest.raises(SystemExit):
        to_48k.convert(c, new.state_dict())


@torch.no_grad()
def test_below_12_khz_the_new_voice_sounds_as_the_old_one():
    old, new = both()
    # The same pitch, voicing and energy: only the levels of the highs have other noise.
    states, mask = torch.randn(1, 160, old.config.channels), torch.ones(1, 160, dtype=torch.bool)
    condition = torch.zeros(1, 160, 3)
    condition[..., 0], condition[..., 1] = -0.7, (torch.arange(160) % 40 < 25).float()
    levels = torch.randn(1, 160, 35)
    before = old.decode(states, condition, mask, levels)[0]
    after = new.decode(states, condition, mask, torch.cat((levels, torch.zeros(1, 160, 8)), dim=-1))[0]
    assert len(after) == 2 * len(before)

    def power(wave, rate, low, high):
        size = rate // 40
        spectrum = (torch.fft.rfft(wave.unfold(0, size, size // 2) * torch.hann_window(size)).abs() * 24000 / rate).square().mean(0)
        return 10 * math.log10(spectrum[low // 40:high // 40].sum())

    for low, high in ((80, 1000), (1000, 2500), (2500, 5000), (5000, 8000), (8000, 11600)):
        assert power(after, 48000, low, high) == pytest.approx(power(before, 24000, low, high), abs=0.7)
    assert power(after, 48000, 16000, 20000) < power(after, 48000, 8000, 12000) - 10


def test_the_new_voice_has_the_same_pitch_and_lengths():
    old, new = both()
    states, mask = torch.randn(1, 50, old.config.channels), torch.ones(1, 50, dtype=torch.bool)
    noise = torch.randn(1, 50, 38)
    with torch.inference_mode():
        before = old.prosody_flow(noise, states, torch.tensor([0.5]), mask)
        after = new.prosody_flow(torch.cat((noise, torch.randn(1, 50, 8)), dim=-1), states, torch.tensor([0.5]), mask)
    assert torch.allclose(after[..., :38], before, atol=1e-5)
    assert torch.equal(new.synthesize(*CALL)[2], old.synthesize(*CALL)[2])


def test_a_sound_has_the_same_levels_at_both_rates():
    at = torch.arange(48000) / 48000
    wave = (0.1 * torch.sin(2 * math.pi * 6100 * at) + 0.1 * torch.sin(2 * math.pi * 14300 * at))[None]
    voiced = torch.ones(1, 80)
    wide, narrow = high_levels(wave, voiced, 48000), high_levels(half_rate(wave), voiced)
    assert wide.shape == (1, 80, 43) and wide[0, 40, 35:].argmax() == 2   # 14 to 15 kHz
    assert abs(float(wide[0, 40, 5] - narrow[0, 40, 5])) < 0.02


def test_the_critics_of_vocos_hear_24_khz_and_those_of_bigvgan_all():
    wave = torch.randn(2, 8192)
    assert critics.Critics(48000).hear(wave).shape == (2, 4096) and critics.Critics().hear(wave) is wave
    wide = random_bigvgan(48000)
    assert wide.hear(wave) is wave and wide.mrd[0].cqt_transform.cqt_kernels_real.shape[-1] == 512
    assert set(bigvgan_critics.SOURCES) == {24000, 48000}
    torch.manual_seed(0)
    push = critics.advise(critics.Weighted((critics.Critics(48000), wide), (0.6, 1.3)), wave, wave * 0.5, lambda: torch.autocast("cpu", enabled=False), lambda x: x)[2]
    assert push.shape == wave.shape and push.abs().sum() > 0


def test_the_mel_loss_hears_the_highs_and_keeps_its_bands_below_12_khz():
    low, wide = critics.MelLoss(24000), critics.MelLoss(48000)
    at = torch.arange(48000) / 48000
    high = 0.1 * torch.sin(2 * math.pi * 18000 * at)[None]
    assert wide(high, torch.zeros_like(high)) > 0.1
    peaks = [filters.argmax(1) * rate / size for filters, rate, size in ((low.filters, 24000, 1024), (wide.filters, 48000, 2048))]
    assert (peaks[0] - peaks[1][:100]).abs().max() <= 47   # two bins


@pytest.fixture
def checkpoint(tmp_path):
    old = voice(dataclasses.replace(VOICE, high_levels=True))
    path = tmp_path / "old.pt"
    torch.save({"format": 1, "config": old.config.to_dict(), "model": old.state_dict(), "critics": {"sets.0.a": torch.ones(1), "sets.1.a": torch.ones(1)}}, path)
    return path


def test_the_start_has_the_critics_of_the_old_voice_and_the_public_ones(checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(bigvgan_critics, "load", random_bigvgan)
    to_48k.main(["voice", "--init-from", str(checkpoint), "--out", str(tmp_path / "start.pt")])
    state = torch.load(tmp_path / "start.pt", weights_only=True)
    torch.save({**state, "system": {}}, tmp_path / "mel.pt")
    to_48k.main(["critics", "--voice", str(tmp_path / "mel.pt"), "--init-from", str(checkpoint), "--out", str(tmp_path / "critics.pt")])
    made = torch.load(tmp_path / "critics.pt", weights_only=True)
    assert "sets.0.a" in made["critics"] and "sets.1.a" not in made["critics"] and any(k.startswith("sets.1.mpd") for k in made["critics"])
    assert made["config"]["sample_rate"] == 48000

    monkeypatch.setattr(critics, "load", critics.Critics)   # a voice with no critics: the public ones
    to_48k.main(["critics", "--voice", str(tmp_path / "mel.pt"), "--init-from", str(tmp_path / "start.pt"), "--out", str(tmp_path / "critics.pt")])
    assert any(k.startswith("sets.0.periods") for k in torch.load(tmp_path / "critics.pt", weights_only=True)["critics"])
