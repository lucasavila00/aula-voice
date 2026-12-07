"""The band periodicity measure of scripts/band_periodicity.py (issue #78)."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import torch

from aula_voice.model import SEEDED_PHASES, harmonic_train

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("band_periodicity", ROOT / "scripts" / "band_periodicity.py")
bands = importlib.util.module_from_spec(spec)
sys.modules["band_periodicity"] = bands
spec.loader.exec_module(bands)

FRAMES = 60
NAMES = [bands.band_name(low, high) for low, high in bands.BANDS]


def score(x, f0, voiced=None):
    totals = bands.Totals()
    totals.add(x, np.full(FRAMES, f0), np.ones(FRAMES) if voiced is None else voiced)
    return totals.row()


def test_the_band_names():
    assert NAMES == ["periodicity_0_1k", "periodicity_1_2k", "periodicity_2_4k", "periodicity_4_8k"]


def test_a_pulse_train_is_periodic_in_every_band():
    zero = [0.0] * len(SEEDED_PHASES)   # all harmonics in phase: a pulse train
    x = harmonic_train(torch.full((1, FRAMES), 150.0), bands.RATE, bands.HOP, 0.47, zero)[0].double().numpy()
    row = score(x, 150.0)
    assert row["clips"] == 1
    for name in NAMES:
        assert row[name] > 0.99, name
    # A small pitch error stays inside the lag range.
    assert score(x, 150.0 * 1.03)[NAMES[-1]] > 0.99


def test_noise_is_not_periodic():
    x = np.random.default_rng(0).standard_normal(FRAMES * bands.HOP)
    row = score(x, 150.0)
    for name in NAMES[1:]:
        assert row[name] < 0.3, name


def test_unvoiced_frames_are_left_out():
    x = np.random.default_rng(0).standard_normal(FRAMES * bands.HOP)
    row = score(x, 150.0, np.zeros(FRAMES))
    assert all(math.isnan(row[name]) for name in NAMES)


def test_the_levels():
    t = np.arange(FRAMES * bands.HOP) / bands.RATE
    low = score(np.sin(2 * math.pi * 80 * t), 150.0)
    assert low["low_60_100_db"] > -0.5 and low["above_4k_db"] < -60
    high = score(np.sin(2 * math.pi * 5000 * t) + 0.1 * np.sin(2 * math.pi * 1000 * t), 150.0)
    assert abs(high["above_4k_db"] - 10 * math.log10(1 / 1.01)) < 0.05
