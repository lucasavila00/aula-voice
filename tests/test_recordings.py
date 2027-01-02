"""The numbers that find a bad recording of the teacher (aula_voice.data.recordings)."""

import numpy as np
import pytest

from aula_voice.data.recordings import sound_of


def test_a_recording_has_its_length_its_loudness_and_its_brightness_without_the_pauses_around_it():
    time = np.arange(300 * 100) / 24000
    low, high = np.sin(2 * np.pi * 120 * time), sum(np.sin(2 * np.pi * hertz * time) for hertz in (4100, 4700, 5700))
    said = (time >= 20 / 80) * (time < 80 / 80)

    def numbers(loud, bright):
        return sound_of((loud * (low + bright * high) * said).astype(np.float32), [20, 30, 30, 20], 0.1).tolist()

    length, level, bright, distance = numbers(0.1, 0.1)
    assert (length, distance) == (0.75, pytest.approx(0.1))
    assert level == pytest.approx(10 * np.log10(0.1 ** 2 * (1 + 3 * 0.1 ** 2) / 2), abs=0.05)
    quiet, dull = numbers(0.05, 0.1), numbers(0.1, 0.05)
    assert quiet[1] - level == pytest.approx(-6, abs=0.1) and quiet[2] == pytest.approx(bright, abs=0.2)
    assert dull[2] - bright == pytest.approx(-6, abs=0.2)
