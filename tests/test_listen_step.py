"""The numbers of the pitch stress test (scripts/listen_step.py, docs/model.md)."""

import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("listen_step", ROOT / "scripts" / "listen_step.py")
step = importlib.util.module_from_spec(spec)
sys.modules["listen_step"] = step
spec.loader.exec_module(step)

# Two token windows of 4 frames: a rise in the first, a fall in the second.
KOKORO = [{"durations": [4, 4], "f0": [200 * 2 ** (c / 1200) for c in (0, 50, 100, 150, 300, 200, 100, 0)]}]


def hz(cents):
    return [None if c is None else 200 * 2 ** (c / 1200) for c in cents]


def test_kokoro_against_itself():
    result = step.pitch_stress(KOKORO, [KOKORO[0]["f0"]])
    assert result == {"error_cents": 0.0, "glide": 1.0, "frames": 8}


def test_a_shift_of_the_whole_curve_is_an_error_but_not_a_flat_curve():
    result = step.pitch_stress(KOKORO, [hz([100, 150, 200, 250, 400, 300, 200, 100])])
    assert result["error_cents"] == 100.0
    assert result["glide"] == 1.0


def test_a_level_held_in_each_window_has_no_glide():
    # The "auto-tune" curve: the mean of each window, held, and a jump between the windows.
    result = step.pitch_stress(KOKORO, [hz([75, 75, 75, 75, 150, 150, 150, 150])])
    assert result["glide"] == 0.0
    assert result["error_cents"] == 75.0


def test_half_the_movement_is_a_glide_of_one_half():
    result = step.pitch_stress(KOKORO, [hz([37.5, 62.5, 87.5, 112.5, 225, 175, 125, 75])])
    assert math.isclose(result["glide"], 0.5)


def test_unvoiced_frames_and_short_windows_are_left_out():
    kokoro = [{"durations": [4, 2], "f0": hz([0, 100, 0, 100, 0, 0])[:4] + [5.0, 700.0]}]
    # Frames 4 and 5: Kokoro is below 50 Hz and above 600 Hz, so not voiced in the measure.
    result = step.pitch_stress(kokoro, [hz([0, 100, None, 100, 0, 0])])
    assert result["frames"] == 3
    assert result["glide"] == 1.0


def test_curve_cents():
    assert step.curve_cents([200.0, None, 400.0, 30.0]) == [0, None, 1200, None]
