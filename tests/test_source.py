"""The harmonic source of the head convnext-src (issues #78 and #85): its phases follow F0, and the seeded
start phases are a fixed table."""

import math

import pytest
import torch

from aula_voice.config import Config
from aula_voice.model import SEEDED_PHASES, Student, harmonic_train, hash32

SRC = Config(head="convnext-src", source_phase="seeded")
HOP, RATE = SRC.hop, SRC.sample_rate


def flat_pitch(hz, frames, batch=1):
    condition = torch.zeros(batch, frames, 3)
    condition[..., 0] = math.log(hz / SRC.pitch_reference_hz)
    condition[..., 1] = 1.0
    return condition


@pytest.mark.parametrize("hz", [120.0, 140.0, 220.0])
def test_the_source_phase_follows_f0(hz):
    """At a fixed F0 on a bin (bins are 20 Hz apart), the phase of harmonic k moves 2 pi k F0 hop / rate
    from one frame to the next, whatever its start phase."""
    head = Student(SRC).head
    frames = 40
    spectrum = head.source_spectrum(head.source(flat_pitch(hz, frames), None), frames)[0]
    step = RATE / SRC.n_fft
    for k in (1, 2, 5, 12):
        bin_ = round(k * hz / step)
        phase = spectrum[4:-4, bin_].angle().double()
        moved = torch.remainder(phase[1:] - phase[:-1], 2 * math.pi)
        expected = math.remainder(2 * math.pi * k * hz * HOP / RATE, 2 * math.pi) % (2 * math.pi)
        error = torch.remainder(moved - expected + math.pi, 2 * math.pi) - math.pi
        assert float(error.abs().max()) < 1e-3, (hz, k)


def test_the_pulse_source_does_not_load():
    """The pulse source (issue #85) was removed: an old config of the head convnext-src without source_phase
    had it, and must not load as the seeded source."""
    value = SRC.to_dict()
    del value["source_phase"]
    with pytest.raises(ValueError, match="source_phase"):
        Config.from_dict(value)
    with pytest.raises(ValueError, match="source_phase"):
        Config(head="convnext-src", source_phase="pulse")


def test_the_seeded_phases_are_a_fixed_table():
    # The table is fixed: a change would change every trained model (and aula's engine must match it).
    assert hash32(0) == 0 and hash32(1) == 0x688990C0
    assert [round(p, 6) for p in SEEDED_PHASES[1:4]] == [1.028134, 0.71024, 0.607621]
    assert all(0 <= p < 2 * math.pi for p in SEEDED_PHASES)


def gliding_pitch(frames=120):
    return 140 * torch.exp(0.3 * torch.sin(torch.arange(frames) / 15.0))[None]


def test_the_seeded_source_has_no_sharp_peak():
    f0 = gliding_pitch()
    zero = harmonic_train(f0, RATE, HOP, SRC.harmonic_limit, [0.0] * len(SEEDED_PHASES))   # a pulse train
    seeded = harmonic_train(f0, RATE, HOP, SRC.harmonic_limit, SEEDED_PHASES)
    assert torch.equal(seeded, harmonic_train(f0, RATE, HOP, SRC.harmonic_limit, SEEDED_PHASES))

    # The same power, and a much lower crest factor (peak / RMS) than the in-phase pulse train.
    def crest(x):
        return float(x.abs().max() / x.square().mean().sqrt())
    assert abs(float(seeded.square().mean()) - float(zero.square().mean())) < 0.02
    assert crest(seeded) < 0.4 * crest(zero)
