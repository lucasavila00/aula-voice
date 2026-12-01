"""The deterministic parts of the data pipeline."""

import json

import numpy as np
import pytest

from aula_voice.data.build import labels_sha256, read_journal, read_texts, speed_of, split_of
from aula_voice.data.prosody import prosody
from aula_voice.data.screen import word_error_rate
from aula_voice.data.testset import TestSet, chapter_cues

CHAPTER = """
export default defineChapter({
  heading: "Words set the clock",
  rows: () => [
    paragraph`
      ${say`The words become sound when the video plays.`}
      ${show("x")}
      ${say`The Kokoro voice speaks the script on the person's computer, one paragraph at a time.`}
    `,
  ],
});
"""


def test_chapter_cues():
    assert chapter_cues(CHAPTER) == [
        "Words set the clock",
        "The words become sound when the video plays. The Kokoro voice speaks the script on the person's computer, "
        "one paragraph at a time.",
    ]


def test_test_set_filter():
    test = TestSet(chapter_cues(CHAPTER))
    # The same sentence, with other case and punctuation, or inside a longer text.
    assert test.match("the words become sound, when the video plays!")
    assert test.match("A new start. The words become sound when the video plays.")
    # A near duplicate: one word changed.
    assert test.match("The Kokoro voice speaks the script on the user's computer, one paragraph at a time.")
    # A short heading matches only as a whole sentence.
    assert test.match("Words set the clock.")
    assert not test.match("The words set the clock of the film, and the moves follow them.")
    assert not test.match("A bank lends the deposits of savers to borrowers, plus interest.")


def test_speed_and_split_rules_are_fixed():
    rows = [{"id": f"t{i}", "text": f"Sentence number {i}."} for i in range(4000)]
    slow = [r["id"] for r in rows if speed_of(r) == 0.9]
    assert 0.08 < len(slow) / len(rows) < 0.12
    assert slow[:5] == [r["id"] for r in rows if speed_of(r) == 0.9][:5]
    assert speed_of({"id": "t0", "speed": 0.9}) == 0.9
    validation = sum(split_of(r["text"]) == "validation" for r in rows)
    assert 0.02 < validation / len(rows) < 0.04
    # The split follows the text, not the id or its punctuation.
    assert split_of("Sentence number 7.") == split_of("sentence number 7")


def test_read_texts(tmp_path):
    path = tmp_path / "texts.jsonl"
    path.write_text('{"id": "a", "text": "One."}\n{"id": "b", "text": "Two.", "speed": 0.9}\n')
    assert [r["id"] for r in read_texts(path)] == ["a", "b"]
    path.write_text('{"id": "a", "text": "One."}\n{"id": "a", "text": "Two."}\n')
    with pytest.raises(ValueError):
        read_texts(path)


def test_journal_drops_a_cut_last_line(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text(json.dumps({"id": "a"}) + "\n" + '{"id": "b", "te')
    assert read_journal(path) == [{"id": "a"}]
    assert path.read_text() == json.dumps({"id": "a"}) + "\n"


def test_prosody_shape_and_frame_grid():
    frames = 200
    t = np.arange(frames * 300 - 120) / 24000
    wave = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    labels = prosody(wave, frames)
    assert labels.shape == (frames, 3) and labels.dtype == np.float32
    middle = labels[20:180]
    assert middle[:, 1].min() == 1.0
    assert np.allclose(middle[:, 0], np.log(180 / 200), atol=0.02)
    # A tone that starts at frame 100 is silent before it: the frame grid starts at sample 0.
    late = np.concatenate([np.zeros(100 * 300, np.float32), wave[: 100 * 300]])
    energy = prosody(late, frames)[:, 2]
    assert energy[:97].max() < -10 and energy[101:].min() > -4


def test_labels_hash_and_wer():
    assert labels_sha256([0, 5, 0], np.array([4, 2, 6])) == labels_sha256(np.array([0, 5, 0]), [4, 2, 6])
    assert word_error_rate("a b c d".split(), "a x c".split()) == 0.5
