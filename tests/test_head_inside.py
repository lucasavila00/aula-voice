"""The trace of the head for the video "Inside the Head" (issue #133), and the clips that the video plays."""

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from aula_voice.config import Config
from aula_voice.head_inside import reach, trace
from aula_voice.model import ConvNeXtSourceHead

# The head of release v0.2.12, with random weights and a short max_frames.
HEAD = Config(head="convnext-src", source_aperiodic=True, aperiodic_noise="time", harmonic_limit=0.1042,
              source_fade=1.0, head_fft=600, max_frames=64)
SAMPLES = Path(__file__).resolve().parents[1] / "video" / "05-inside-the-head" / "samples"
MANIFEST = json.loads((SAMPLES / "manifest.json").read_text())


def head_and_inputs(frames=40):
    torch.manual_seed(0)
    head = ConvNeXtSourceHead(HEAD).eval()
    hidden = torch.randn(1, frames, HEAD.channels)
    pitch = torch.full((1, frames, 1), 0.1)
    condition = torch.cat((pitch, torch.ones_like(pitch), torch.zeros_like(pitch)), dim=-1)
    return head, hidden, condition


def test_the_trace_gives_the_wave_of_the_head():
    head, hidden, condition = head_and_inputs()
    steps = trace(head, hidden, condition)
    with torch.no_grad():
        wave = head(hidden, condition, torch.ones(condition.shape[:2], dtype=torch.bool))[0]
    assert torch.allclose(steps["wave"], wave, atol=1e-6)


def test_the_harmonic_and_aperiodic_parts_add_up_to_the_wave():
    head, hidden, condition = head_and_inputs()
    steps = trace(head, hidden, condition)
    assert torch.allclose(steps["wave_harmonic"] + steps["wave_aperiodic"], steps["wave"], atol=1e-6)


def test_the_receptive_field_is_27_frames_on_each_side():
    head, hidden, condition = head_and_inputs(80)
    field = torch.nonzero(reach(head, hidden, condition, 40) > 0).flatten()
    side = (HEAD.head_blocks + 1) * (HEAD.head_kernel // 2)
    assert (int(field[0]), int(field[-1])) == (40 - side, 40 + side) == (13, 67)


def test_the_folder_has_the_files_of_the_manifest_and_no_other_wav():
    assert sorted(p.name for p in SAMPLES.glob("*.wav")) == sorted(MANIFEST["files"])


def test_each_clip_has_its_pinned_sha256_and_format():
    for name, digest in MANIFEST["files"].items():
        assert hashlib.sha256((SAMPLES / name).read_bytes()).hexdigest() == digest, name
        with wave.open(str(SAMPLES / name)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, MANIFEST["sample_rate"]), name


def test_the_two_clips_of_the_parts_add_up_to_the_whole_clip():
    whole, _ = sf.read(SAMPLES / "head-whole.wav", dtype="float32")
    harmonic, _ = sf.read(SAMPLES / "head-harmonic.wav", dtype="float32")
    aperiodic, _ = sf.read(SAMPLES / "head-aperiodic.wav", dtype="float32")
    assert np.abs(harmonic + aperiodic - whole).max() <= 2 / 32768
