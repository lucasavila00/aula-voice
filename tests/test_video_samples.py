"""The speech samples that the video embeds are the files that the manifest pins (issue #64)."""

import hashlib
import json
import wave
from pathlib import Path

import soundfile as sf

from aula_voice.samples import mel_distance

SAMPLES = Path(__file__).resolve().parents[1] / "video" / "shared" / "samples"
MANIFEST = json.loads((SAMPLES / "manifest.json").read_text())

# Minimum mean abs log-mel distance from main-plain. A pitch override must move the wave clearly
# (above the model's own validation mel ~0.17).
OVERRIDE_MEL_FLOOR = {"main-pitch-flat.wav": 0.35, "main-pitch-octave-up.wav": 0.30}


def test_the_folder_has_the_files_of_the_manifest_and_no_other_wav():
    assert sorted(p.name for p in SAMPLES.glob("*.wav")) == sorted(MANIFEST["files"])


def test_each_file_has_its_pinned_sha256():
    for name, digest in MANIFEST["files"].items():
        assert hashlib.sha256((SAMPLES / name).read_bytes()).hexdigest() == digest, name


def test_each_file_is_24_khz_mono_16_bit():
    for name in MANIFEST["files"]:
        with wave.open(str(SAMPLES / name)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, MANIFEST["sample_rate"]), name


def test_override_samples_differ_from_plain_by_mel_distance():
    plain, _ = sf.read(SAMPLES / "main-plain.wav", dtype="float32")
    for name, floor in OVERRIDE_MEL_FLOOR.items():
        audio, _ = sf.read(SAMPLES / name, dtype="float32")
        distance = mel_distance(audio, plain)
        assert distance >= floor, f"{name}: mel_distance {distance} < {floor}"
