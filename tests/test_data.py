"""The deterministic parts of the data pipeline."""

import concurrent.futures
import json

import numpy as np
import pytest

from aula_voice.text import VOCAB, tokenize
from aula_voice.data.build import (
    Tools,
    ensure,
    from_pcm,
    iter_clips,
    labels_sha256,
    read_texts,
    shard_dir,
    speed_of,
    split_of,
    to_pcm,
)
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
    # The speed comes only from the text list: no random slow clips.
    assert {speed_of(r) for r in rows} == {1.0}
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


def fake_phonemes(text: str) -> str:
    """The fake front end of FakeTools: the lower-case letters, spaces and marks of `text` that
    are in Kokoro's table."""
    return "".join(c for c in text.lower() if c in VOCAB).strip()


class FakeTools(Tools):
    """Kokoro, Whisper and the pitch tracker replaced by cheap fakes (3 Kokoro frames per token)."""

    def __init__(self):
        super().__init__(None, "cpu", 1, batch=3)
        self.spoken = []

    def tokens(self, texts):
        # A small fixed table in place of aula's text path (Node): each letter of the text that is
        # in Kokoro's table is a phoneme.
        return [[{"phonemes": p, "ids": tokenize(p)}] for p in (fake_phonemes(t) for t in texts)]

    def speak(self, ids, speed):
        self.spoken.append(tuple(ids))
        frames = np.full(len(ids) + 2, 3)
        t = np.arange(int(frames.sum()) * 600) / 24000
        return (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), frames

    def screen(self, waves, texts):
        return [
            (t, {"words": 10, "errors": 5 if "garble" in t else 0, "raw_words": 10, "raw_errors": 0}) for t in texts
        ]

    def prosody(self, audio, frames):
        future = concurrent.futures.Future()
        future.set_result((np.full((frames, 3), 0.5, np.float32), 0.0))
        return future


TEXTS = [
    "The river runs past the old mill every spring.",
    "A small boat waits at the end of the wooden pier.",
    "The river runs past the old mill every spring!",  # a repeat
    "The words become sound when the video plays.",  # the test set
    "This garble sentence is heard wrong by the screen.",  # Whisper refuses it
    "She opened the window and the cold air came in.",
    "Seven green bottles stood on the kitchen shelf today.",
    "The train left the station a little after noon.",
    "He wrote the numbers down on the back of a card.",
    "The garden was quiet under a pale grey morning sky.",
]


def write_texts(path):
    path.write_text(
        "".join(json.dumps({"id": f"t{i}", "text": t, "source": "ab"[i % 2]}) + "\n" for i, t in enumerate(TEXTS))
    )
    return path


def make(tmp_path, tools, hours):
    test = TestSet(chapter_cues(CHAPTER))
    return ensure(
        tmp_path / "set",
        write_texts(tmp_path / "texts.jsonl"),
        hours,
        None,
        tools=tools,
        testset=test,
        shard_size=4,
        device="cpu",
        log=lambda _: None,
    )


def test_ensure_makes_only_missing_shards(tmp_path):
    tools = FakeTools()
    first = make(tmp_path, tools, 0.0035)  # about 12.6 s: two shards
    assert first["shards"] == 2 and first["made_now"] == 2 and first["complete"]
    assert first["refused"] == {"repeat": 1, "test set": 1, "wer": 1}
    # Source a: 4 texts, one Whisper refusal (the repeat does not count): above 10%.
    assert first["by_source"]["a"] == {"texts": 4, "refused": {"repeat": 1, "wer": 1}, "share": 0.25, "alarm": True}
    assert first["by_source"]["b"]["share"] == 0 and not first["by_source"]["b"]["alarm"]
    # A complete set: the build writes its tar next to the set folder.
    assert (tmp_path / "set.tar").exists() and (tmp_path / "set.tar.sha256").exists()
    spoken = len(tools.spoken)
    again = make(tmp_path, tools, 0.0035)
    assert again["made_now"] == 0 and len(tools.spoken) == spoken
    assert again["shard_sha256"] == first["shard_sha256"]

    # A stop in the middle of shard 1: its arrays are cut and its done marker is not written.
    directory = shard_dir(tmp_path / "set", 1)
    (directory / "done.json").unlink()
    (directory / "audio.npy").write_bytes(b"cut")
    redone = make(tmp_path, tools, 0.0035)
    assert redone["made_now"] == 1 and redone["shard_sha256"] == first["shard_sha256"]

    # More hours add shards after the others, and keep the first ones (a prefix).
    more = make(tmp_path, tools, 1.0)
    assert more["made_now"] == 1 and more["shards"] == 3 and not more["complete"]
    assert {k: more["shard_sha256"][k] for k in ("0", "1")} == first["shard_sha256"]


def test_clip_arrays_line_up(tmp_path):
    make(tmp_path, FakeTools(), 1.0)
    rows = list(iter_clips(tmp_path / "set"))
    assert [row["id"] for row, _ in rows] == ["t0", "t1", "t5", "t6", "t7", "t8", "t9"]
    for row, arrays in rows:
        frames = len(arrays["prosody"])
        assert len(arrays["audio"]) == frames * 300 == int(arrays["durations"].sum()) * 300
        assert len(arrays["ids"]) == len(arrays["durations"]) and arrays["ids"][0] == arrays["ids"][-1] == 0
        assert labels_sha256(arrays["ids"], arrays["durations"]) == row["labels_sha256"]
        assert arrays["audio"].dtype == np.int16 and np.abs(arrays["audio"]).max() == round(0.3 * 32767)


def test_pcm_clips_and_rounds():
    pcm = to_pcm(np.array([-1.5, -1.0, 0.0, 0.5, 1.0, 2.0], np.float32))
    assert pcm.dtype == np.int16 and pcm.tolist() == [-32767, -32767, 0, 16384, 32767, 32767]
    assert np.array_equal(to_pcm(from_pcm(pcm)), pcm)


def test_comparison_fixes():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    from aula_voice.data.screen import Normalizer, join_letters, refused

    n = Normalizer(EnglishTextNormalizer({}))
    # Brackets: Whisper's normalizer deletes the words between them; the fixed comparison keeps them.
    text = "The file (a small one) loads now."
    heard = "The file, a small one, loads now."
    assert n.raw(text) == ["the", "file", "loads", "now"]
    assert n.compare(text, heard)["errors"] == 0
    # Spelled letters, on both sides.
    assert join_letters(["dot", "s", "v", "g", "a", "file"]) == ["dot", "svga", "file"]
    assert n.compare("It writes a dot s v g file.", "It writes a .SVG file.")["errors"] == 0
    assert n.compare("Sound up to 12 kHz.", "Sound up to 12 k h z.")["errors"] == 0
    assert n.compare("Open index.ts now.", "Open index dot t s now.")["errors"] == 0
    # A known name, only when the text holds it.
    assert n.compare("Run aula check first.", "Run Aller check first.")["errors"] == 0
    assert n.compare("Run the check first.", "Run Aller check first.")["errors"] == 1
    raw = n.compare("Run aula check first.", "Run Aller check first.")
    assert raw["raw_errors"] == 1 and raw["raw_words"] == 4
    # The rule: 15%, and one error is allowed in fewer than 7 words.
    assert not refused(1, 6) and refused(2, 6) and refused(1, 2) is False
    assert not refused(3, 20) and refused(4, 20) and refused(2, 7)


def test_comparison_fixed_2():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    from aula_voice.data.screen import NORMALIZATION, Normalizer

    assert NORMALIZATION == "fixed-2"
    n = Normalizer(EnglishTextNormalizer({}))
    # camelCase and PascalCase, on both sides.
    assert (
        n.compare("Call splitTime with the window and openBatch.", "Call split time with the window and open batch.")[
            "errors"
        ]
        == 0
    )
    assert n.compare("The worker lives in crates.", "TheWorkerLivesIn crates.")["errors"] == 0
    assert n.compare("ManimBanner and VoiceOver.", "Manim banner and Voice over.")["errors"] == 0
    # Numbers with points as one stream of digits; numbers with no point stay as they are.
    assert (
        n.compare("Update Manim to version 9.10.12 or later.", "Update Manim to version 9.1, 0.1.2, or later.")[
            "errors"
        ]
        == 0
    )
    assert n.compare("Version 23.23.3 of Lottie.", "Version 23.2 3.3 of Lottie.")["errors"] == 0
    assert n.compare("It costs 66,542 dollars.", "It costs 66 542 dollars.")["errors"] > 0
    # "all or" is "aula", only when the text holds "aula".
    assert n.compare("ffmpeg, only for aula export.", "FFmpeg only for all or export.")["errors"] == 0
    assert n.compare("It is all or nothing.", "It is all or nothing.")["errors"] == 0
    assert (
        n.compare("Use aula for all or most of it.", "Use aula for all or most of it.")["errors"] == 0
    )  # the text holds "all or"
    # An ordinal date.
    assert n.compare("It came out on the 16th of September.", "It came out on 16 September.")["errors"] == 0


def test_pitch_tracker_in_a_spawned_process():
    """The pipeline runs pYIN in spawned processes; a numba or numpy mismatch crashes it there."""
    import multiprocessing

    from aula_voice.data.prosody import timed_prosody

    t = np.arange(40 * 300) / 24000
    wave = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        labels, _ = pool.submit(timed_prosody, wave, 40).result(timeout=300)
    assert labels.shape == (40, 3) and labels[10:30, 1].min() == 1.0


def test_pack_round_trip(tmp_path):
    import tarfile

    from aula_voice.data.pack import pack

    built = tmp_path / "set"
    (built / "shards" / "00000").mkdir(parents=True)
    (built / "shards" / "00000" / "audio.npy").write_bytes(b"pcm")
    (built / "shards" / "00000" / "rows.jsonl.tmp").write_text("half")
    # Not finished: no manifest.json, or a manifest that is not complete.
    with pytest.raises(SystemExit, match="not finished"):
        pack(built, tmp_path / "set.tar")
    (built / "manifest.json").write_text('{"complete": false}')
    with pytest.raises(SystemExit, match="not finished"):
        pack(built, tmp_path / "set.tar")
    assert not (tmp_path / "set.tar").exists()
    (built / "manifest.json").write_text('{"complete": true}')
    digest = pack(built, tmp_path / "set.tar")
    assert (tmp_path / "set.tar.sha256").read_text() == f"{digest}  set.tar\n"
    import hashlib

    assert hashlib.sha256((tmp_path / "set.tar").read_bytes()).hexdigest() == digest
    with tarfile.open(tmp_path / "set.tar") as tar:
        assert tar.getnames() == ["manifest.json", "shards/00000/audio.npy"]  # no *.tmp
        tar.extractall(tmp_path / "out", filter="data")
    assert (tmp_path / "out" / "shards" / "00000" / "audio.npy").read_bytes() == b"pcm"
    # The same set gives the same tar.
    assert pack(built, tmp_path / "again.tar") == digest
