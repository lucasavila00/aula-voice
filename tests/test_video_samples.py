"""The speech samples that the video embeds are the files that the manifest pins (issue #64)."""

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

from aula_voice.samples import mel_distance

SAMPLES = Path(__file__).resolve().parents[1] / "video" / "01-how-speech-is-made" / "samples"
MANIFEST = json.loads((SAMPLES / "manifest.json").read_text())

# Minimum mean abs log-mel distance from main-plain. Pitch and energy overrides must move the
# wave clearly (above the model's own validation mel ~0.17). Voicing on convnext-src is weak
# (source ignores voiced; trunk/projection only): still non-zero so the override path ran.
OVERRIDE_MEL_FLOOR = {
    "main-pitch-flat.wav": 0.35,
    "main-pitch-octave-up.wav": 0.30,
    "main-pitch-octave-down.wav": 0.25,
    "main-energy-flat.wav": 0.20,
    "main-voicing-all.wav": 0.05,
    "main-voicing-none.wav": 0.05,
    "end-fall.wav": 0.12,
    "end-rise.wav": 0.15,
}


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
    end_plain, _ = sf.read(SAMPLES / "end-plain.wav", dtype="float32")
    refs = {"main-": plain, "end-": end_plain}
    for name, floor in OVERRIDE_MEL_FLOOR.items():
        audio, _ = sf.read(SAMPLES / name, dtype="float32")
        prefix = "end-" if name.startswith("end-") else "main-"
        distance = mel_distance(audio, refs[prefix])
        assert distance >= floor, f"{name}: mel_distance {distance} < {floor}"
        assert not np.array_equal(audio, refs[prefix]), f"{name} is byte-identical to its plain sample"
