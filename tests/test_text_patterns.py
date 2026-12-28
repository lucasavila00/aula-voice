"""The patterns of a text, and the measure of a tag (scripts/text_patterns.py, scripts/patterns_set.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from patterns_set import bad_tag, tag_sounds  # noqa: E402
from text_patterns import patterns, tag  # noqa: E402

from aula_voice.text import tokenize  # noqa: E402


@pytest.mark.parametrize("text, pattern", [
    ("The bridge was never finished, you know.", "tag at the end"),
    ("It's colder than yesterday, isn't it?", "tag question"),
    ("Two coffees, please.", "name, title or please at the end"),
    ("Mind the step, Martin.", "name, title or please at the end"),
    ("The answer, of course, depends on the weather.", "aside"),
    ('"Go home," she said, "before it rains."', "quote, speaker in the middle"),
    ('"Go home," she said quietly.', "quote, speaker at the end"),
    ("Is the bridge open?", "yes/no question"),
    ("Where does the road go?", "wh- question"),
    ("What?", "question of one or two words"),
    ("We need flour, butter, sugar and two eggs.", "list of 3 to 5"),
    ("Measure the area, not the length.", "contrast"),
    ("The rule is simple: never change the input.", "colon or semicolon"),
])
def test_patterns(text, pattern):
    assert pattern in patterns(text)


def test_a_plain_sentence_has_no_pattern():
    assert patterns("The road goes along the river to the old mill.") == set()
    assert tag("I think you know.") is None


def test_the_sound_of_a_tag():
    ids = [0, *tokenize("ɡˈəʊ hˈəʊm, ju nˈəʊ."), 0]
    durations = np.full(len(ids), 4)
    comma = ids.index(tokenize(",")[0])
    curves = np.zeros((4 * len(ids), 3), np.float32)
    curves[:, 1] = 1
    curves[4 * comma:, 0] = -6 * np.log(2) / 12
    low, = tag_sounds("Go home, you know.", np.array(ids), durations, curves)
    assert low["tag"] == "you know" and low["pitch"] == -6 and bad_tag(low) is None
    high, = tag_sounds("Go home, you know.", np.array(ids), durations, curves * [-1, 1, 1])
    assert high["pitch"] == 6 and bad_tag(high) == "high"
