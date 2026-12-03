"""The glide of scripts/shared_eval.py: the measure of the pitch stress test, over many clips."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("shared_eval", ROOT / "scripts" / "shared_eval.py")
shared = importlib.util.module_from_spec(spec)
sys.modules["shared_eval"] = shared
spec.loader.exec_module(shared)

KOKORO = np.array([0, 50, 100, 150, 300, 200, 100, 0], float)
DURATIONS = [4, 4]
ON = np.ones(8, bool)


def glide_of(student, student_on=ON, kokoro_on=ON):
    rest = [], []
    shared.glide_rest(DURATIONS, np.asarray(student, float), student_on, KOKORO, kokoro_on, *rest)
    return shared.glide(*rest)


def test_kokoro_against_itself_and_a_shift_is_1():
    assert glide_of(KOKORO) == 1.0
    assert glide_of(KOKORO + 100) == 1.0


def test_a_level_in_each_window_is_0():
    assert glide_of([75, 75, 75, 75, 150, 150, 150, 150]) == 0.0


def test_a_window_with_fewer_than_3_voiced_frames_is_left_out():
    kokoro_on = np.array([1, 1, 1, 1, 1, 1, 0, 0], bool)
    flat_second = [0, 50, 100, 150, 9, 9, 9, 9]
    assert glide_of(flat_second, kokoro_on=kokoro_on) == 1.0


def test_the_rests_of_many_clips_are_pooled():
    rest = [], []
    shared.glide_rest(DURATIONS, KOKORO, ON, KOKORO, ON, *rest)
    shared.glide_rest(DURATIONS, KOKORO / 2 + 7, ON, KOKORO, ON, *rest)
    assert abs(shared.glide(*rest) - np.sqrt(1.25 / 2)) < 1e-12
