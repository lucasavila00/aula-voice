"""The numbers of the pitch stress test (scripts/listen_step.py, docs/model.md)."""

import importlib.util
import json
import math
import random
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
    assert result == {"error_cents": 0.0, "frames": 8, "glide": 1.0, "smooth_glide": 1.0, "jitter": 1.0,
                      "glide_median": 1.0, "jitter_median": 1.0}


def test_a_shift_of_the_whole_curve_is_an_error_but_not_a_flat_curve():
    result = step.pitch_stress(KOKORO, [hz([100, 150, 200, 250, 400, 300, 200, 100])])
    assert result["error_cents"] == 100.0
    assert result["glide"] == 1.0


def test_a_level_held_in_each_window_has_no_glide():
    # The "auto-tune" curve: the mean of each window, held, and a jump between the windows.
    result = step.pitch_stress(KOKORO, [hz([75, 75, 75, 75, 150, 150, 150, 150])])
    assert result["glide"] == result["smooth_glide"] == result["jitter"] == result["glide_median"] == 0.0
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


def test_smooth_keeps_a_straight_rise_and_lowers_a_wobble():
    assert step.smooth([0, 10, 20, 30, 40]) == [0, 10, 20, 30, 40]
    assert step.smooth([0, 30, 0, 30, 0]) == [10, 10, 20, 10, 10]
    assert step.smooth([5, 9]) == [5, 9]


def test_a_gap_in_the_voicing_splits_the_runs_of_a_window():
    assert step.stretches([(1, "a"), (2, "b"), (4, "c")]) == [[(1, "a"), (2, "b")], [(4, "c")]]


# A smooth rise and fall in each window of 8 frames (about Kokoro's movement in a long vowel).
ARC = [0, 40, 75, 100, 110, 100, 75, 40] * 3


def arc_windows(curve):
    return [[(frame, curve[frame], ARC[frame]) for frame in range(start, start + 8)] for start in (0, 8, 16)]


def test_a_wobble_raises_the_glide_and_the_jitter_but_not_the_smooth_glide():
    wobble = [c + (25 if frame % 2 else -25) for frame, c in enumerate(ARC)]
    result = step.movement(arc_windows(wobble))
    assert result["glide"] > 1.2
    assert result["jitter"] > 3 and result["jitter_median"] > 3
    assert abs(result["smooth_glide"] - 1) < 0.1


def test_a_larger_rise_and_fall_raises_both_glides_and_the_jitter_alike():
    result = step.movement(arc_windows([1.5 * c for c in ARC]))
    assert all(abs(value - 1.5) < 1e-9 for value in result.values())


def kokoro_probe():
    reference = json.loads((ROOT / "listen/pitch/kokoro.json").read_text())["batches"]
    return reference, [[f if f > 10 else None for f in batch["f0"]] for batch in reference]


def test_white_noise_on_kokoros_probe_0_raises_the_jitter_and_keeps_the_smooth_glide():
    # The synthetic check of docs/model.md: Kokoro's own curve of probe 0 plus 20 cents of white noise.
    reference, curves = kokoro_probe()
    rng = random.Random(1)
    noisy = [[None if f is None else f * 2 ** (rng.gauss(0, 20) / 1200) for f in curve] for curve in curves]
    result = step.pitch_stress(reference, noisy)
    assert result["jitter_median"] > 1.8 and result["jitter"] > 1.02
    assert abs(result["smooth_glide"] - 1) < 0.03


def test_a_flatter_kokoro_curve_lowers_both_glides():
    # Each token window of Kokoro's curve of probe 0, with half of its movement around its own mean.
    reference, curves = kokoro_probe()
    flat = []
    for batch, curve in zip(reference, curves):
        token = step.windows_of(batch["durations"])
        frames = {}
        for frame, f in enumerate(curve):
            if step.voiced(f):
                frames.setdefault(token[frame], []).append(frame)
        out = list(curve)
        for group in frames.values():
            mean = sum(step.cents(curve[f]) for f in group) / len(group)
            for f in group:
                out[f] = 200 * 2 ** ((mean + 0.5 * (step.cents(curve[f]) - mean)) / 1200)
        flat.append(out)
    result = step.pitch_stress(reference, flat)
    assert abs(result["glide"] - 0.5) < 0.01 and abs(result["smooth_glide"] - 0.5) < 0.01
