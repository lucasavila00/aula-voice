"""The rule of the fast movement of the envelope (aula_voice.movement), the target of aula_voice.learn_rule."""

import pytest
import torch
from test_breath_noise import BREATH
from test_unvoiced_noise import FRAMES

from aula_voice.movement import movement_change

RULE = 3.5


def trunk(frames):
    """Two log magnitudes with a small movement, and a condition whose frames 15 to 24 are unvoiced."""
    k = torch.arange(301, dtype=torch.float64)
    wave = torch.sin(1.3 * torch.arange(frames, dtype=torch.float64)[:, None] + k / 25)[None]
    condition = torch.zeros(1, frames, 3)
    condition[:, :15, 1] = condition[:, 25:, 1] = 1.0
    return (-1 + 0.1 * wave - k / 100).float(), (-3 + 0.1 * wave).float(), condition


def test_the_change_is_that_of_v0_0_5_george():
    change = movement_change(BREATH, RULE, *trunk(40))[0]
    for frame, k, want in ((0, 100, -0.0738090), (7, 3, 0.0717624), (25, 30, 0.0304492), (31, 64, -0.1628090)):
        assert float(change[frame, k]) == pytest.approx(want, abs=2e-5)


def test_a_strength_of_almost_0_changes_nothing():
    change = movement_change(BREATH, 1e-9, *trunk(FRAMES))
    assert float(change.abs().max()) < 1e-5


def test_the_levels_stay_and_a_small_movement_gets_larger():
    magnitude, aperiodic, condition = trunk(FRAMES)
    change = movement_change(BREATH, RULE, magnitude, aperiodic, condition)
    power = (2 * magnitude).exp() + (2 * aperiodic).exp()
    moved = power * (2 * change).exp()
    torch.testing.assert_close(moved.sum(-1), power.sum(-1), rtol=1e-4, atol=0)

    def size(value):   # of the movement from frame to frame, in the middle of a voiced run
        return float(value.log()[0, 3:12].diff(dim=0).square().mean().sqrt())

    assert 1.5 * size(power) < size(moved) < 3.1 * size(power)


def test_each_voiced_run_and_each_row_of_a_batch_is_alone():
    magnitude, aperiodic, condition = trunk(FRAMES)
    whole = movement_change(BREATH, RULE, magnitude, aperiodic, condition)
    alone = movement_change(BREATH, RULE, magnitude[:, 25:], aperiodic[:, 25:], condition[:, 25:])
    torch.testing.assert_close(whole[:, 25:], alone, atol=1e-6, rtol=0)
    mask = (torch.arange(FRAMES) < 10)[None]
    padded = movement_change(BREATH, RULE, magnitude, aperiodic, condition, mask)
    torch.testing.assert_close(
        padded[:, :10], movement_change(BREATH, RULE, magnitude[:, :10], aperiodic[:, :10], condition[:, :10]), atol=1e-6, rtol=0)
    assert not padded[:, 10:].any()
    assert not whole[:, 15:25].any() and whole[:, :15].any()   # only the voiced frames change
