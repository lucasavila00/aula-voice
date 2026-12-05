"""The speech samples that the video embeds are the files that the manifest pins (issue #64)."""

import hashlib
import json
import wave
from pathlib import Path

SAMPLES = Path(__file__).resolve().parents[1] / "video" / "01-how-speech-is-made" / "samples"
MANIFEST = json.loads((SAMPLES / "manifest.json").read_text())


def test_the_folder_has_the_files_of_the_manifest_and_no_other_wav():
    assert sorted(p.name for p in SAMPLES.glob("*.wav")) == sorted(MANIFEST["files"])


def test_each_file_has_its_pinned_sha256():
    for name, digest in MANIFEST["files"].items():
        assert hashlib.sha256((SAMPLES / name).read_bytes()).hexdigest() == digest, name


def test_each_file_is_24_khz_mono_16_bit():
    for name in MANIFEST["files"]:
        with wave.open(str(SAMPLES / name)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, MANIFEST["sample_rate"]), name
