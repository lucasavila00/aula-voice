"""The RMVPE option of the pitch labels and the comparison of two trackers (issue #33).

No weights are downloaded: the network is tested with random weights, and the tracker with a fake
network.
"""

import concurrent.futures
import json

import numpy as np
import pytest
import torch
from torch import nn

from aula_voice.config import Config
from aula_voice.data import compare as cmp
from aula_voice.data import rmvpe as rm
from aula_voice.data.build import ensure, iter_clips, relabel, settings
from aula_voice.data.prosody import prosody
from aula_voice.data.testset import TestSet, chapter_cues

from test_data import CHAPTER, FakeTools, make, write_texts

BIN = 150  # cents 20 * 150 + offset: about 179.7 Hz
BIN_HZ = 10 * 2 ** ((20 * BIN + rm.CENTS_OFFSET) / 1200)


class FakeNetwork(nn.Module):
    """E2E's interface: log mel [B, 128, T] -> salience [B, T, 360], with one peak at BIN where the
    frame has sound, and nothing where it is silent."""

    def forward(self, mel):
        loud = (mel.max(dim=1).values > -6).float()  # [B, T]
        salience = torch.zeros(*loud.shape, rm.BINS)
        salience[..., BIN] = 0.9 * loud
        salience[..., BIN - 1] = salience[..., BIN + 1] = 0.3 * loud
        return salience


def tone(frames, hz=180.0, start=0):
    t = np.arange(frames * 300) / 24000
    wave = (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    wave[: start * 300] = 0
    return wave


def test_network_matches_rvc_layout():
    """RVC's weights load by name: the layers and their names must not change."""
    model = rm.E2E().eval()
    state = model.state_dict()
    for key in ("unet.encoder.bn.running_mean", "unet.encoder.layers.0.conv.0.shortcut.weight",
                "unet.intermediate.layers.0.conv.0.shortcut.weight", "unet.decoder.layers.4.conv1.0.weight",
                "unet.decoder.layers.4.conv2.0.shortcut.weight", "cnn.weight", "fc.0.gru.weight_ih_l0_reverse",
                "fc.1.weight"):
        assert key in state, key
    assert "unet.encoder.layers.1.conv.1.shortcut.weight" not in state  # same channels: no shortcut
    with torch.no_grad():
        out = model(torch.randn(1, rm.N_MELS, 64))
    assert out.shape == (1, 64, rm.BINS) and 0 <= float(out.min()) and float(out.max()) <= 1


def test_salience_to_cents():
    salience = np.zeros((3, rm.BINS))
    salience[0, BIN] = 0.9
    salience[1, BIN] = salience[1, BIN + 1] = 0.5  # halfway between two bins
    salience[2, BIN] = 0.02  # below the threshold
    cents, voiced = rm.salience_to_cents(salience)
    assert voiced.tolist() == [True, True, False]
    assert cents[0] == pytest.approx(20 * BIN + rm.CENTS_OFFSET)
    assert cents[1] == pytest.approx(20 * BIN + 10 + rm.CENTS_OFFSET)
    # The edges of the table do not fail.
    edge = np.zeros((1, rm.BINS))
    edge[0, 0] = 1.0
    assert rm.salience_to_cents(edge)[0][0] == pytest.approx(rm.CENTS_OFFSET)


def test_to_frames_reads_the_frame_centres():
    c = Config()
    # A 10 ms track rising 1 cent per frame: student frame t is at (300 t + 150) / 24000 s,
    # that is at 10 ms frame 1.25 t + 0.625.
    track = 6000.0 + np.arange(100)
    voiced = np.ones(100, bool)
    f0, out = rm.to_frames(track, voiced, 40, c)
    expected = 6000.0 + 1.25 * np.arange(40) + 0.625
    assert out.all() and np.allclose(1200 * np.log2(f0 / 10), expected)
    # Next to an unvoiced frame, the nearer frame is taken (its voicing and its pitch).
    voiced[2] = False  # student frame 1 is at 1.875: between 1 and 2, nearer 2
    f0, out = rm.to_frames(track, voiced, 4, c)
    assert out.tolist() == [True, False, True, True]
    # Outside pYIN's range [f0_min, f0_max]: unvoiced.
    low = np.full(10, 1200 * np.log2(40 / 10))
    assert not rm.to_frames(low, np.ones(10, bool), 5, c)[1].any()
    # A shift reads earlier.
    f0, _ = rm.to_frames(6000.0 + np.arange(100), np.ones(100, bool), 10, c, shift=-0.005)
    assert np.allclose(1200 * np.log2(f0 / 10), expected[:10] - 0.5)


def test_rmvpe_labels_with_a_fake_network():
    frames = 80
    tracker = rm.Rmvpe(device="cpu", model=FakeNetwork())
    wave = tone(frames, start=40)
    labels = prosody(wave, frames, tracker=tracker)
    pyin = prosody(wave, frames)
    assert labels.shape == (frames, 3) and labels.dtype == np.float32
    assert np.array_equal(labels[:, 2], pyin[:, 2])  # the same energy
    assert labels[45:75, 1].min() == 1.0 and labels[:35, 1].max() == 0.0
    assert np.allclose(labels[45:75, 0], np.log(BIN_HZ / 200), atol=1e-4)
    assert (labels[:35, 0] == 0).all()


def test_settings_keep_pyin_sets_valid():
    old = settings(1.0, 15.0, 256)
    assert "pitch" not in old and old == settings(1.0, 15.0, 256, "pyin")
    new = settings(1.0, 15.0, 256, "rmvpe")
    assert new["pitch"]["tracker"] == "rmvpe" and len(new["pitch"]["file"]) == 64
    assert {k: v for k, v in new.items() if k != "pitch"} == old
    with pytest.raises(ValueError):
        settings(1.0, 15.0, 256, "crepe")


class OtherLabels(FakeTools):
    """A fake second tracker: other labels, the same shape."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def prosody(self, audio, frames):
        self.calls += 1
        future = concurrent.futures.Future()
        future.set_result((np.full((frames, 3), 0.25, np.float32), 0.0))
        return future


def test_relabel_keeps_the_audio_and_changes_the_labels(tmp_path):
    first = make(tmp_path, FakeTools(), 0.0035)
    tools = OtherLabels()
    out = tmp_path / "relabeled"
    manifest = relabel(tmp_path / "set", out, "rmvpe", tools=tools, log=lambda _: None)
    assert manifest["made_now"] == 2 and manifest["settings"]["pitch"]["tracker"] == "rmvpe"
    assert manifest["shard_sha256"] != first["shard_sha256"]
    old, new = list(iter_clips(tmp_path / "set")), list(iter_clips(out))
    assert [r["id"] for r, _ in old] == [r["id"] for r, _ in new]
    for (row_a, a), (row_b, b) in zip(old, new):
        assert np.array_equal(a["audio"], b["audio"]) and np.array_equal(a["durations"], b["durations"])
        assert (np.asarray(a["prosody"]) == 0.5).all() and (np.asarray(b["prosody"]) == 0.25).all()
        assert row_a["audio_sha256"] == row_b["audio_sha256"] and row_a["prosody_sha256"] != row_b["prosody_sha256"]
    # Again: nothing to do.
    calls = tools.calls
    assert relabel(tmp_path / "set", out, "rmvpe", tools=tools, log=lambda _: None)["made_now"] == 0
    assert tools.calls == calls
    # `ensure` with the same tracker sees every shard as done; with pYIN it would make them again.
    same = ensure(out, write_texts(tmp_path / "texts.jsonl"), 0.0035, None, tools=FakeTools(),
                  testset=TestSet(chapter_cues(CHAPTER)), shard_size=4, device="cpu", log=lambda _: None,
                  pitch_tracker="rmvpe")
    assert same["made_now"] == 0 and same["shard_sha256"] == manifest["shard_sha256"]


def test_compare_counts():
    n = 100
    hz = np.full(n, 200.0)
    voiced = np.ones(n, bool)
    voiced[:10] = False
    other = hz.copy()
    other[20:22] = 400.0  # an octave above
    other[30:33] = 260.0  # a gross error, not an octave
    other[40] = 203.0  # within 50 cents
    other_voiced = voiced.copy()
    other_voiced[5:10] = True  # voiced in b only, next to the voicing edge at 10
    vowel = np.zeros(n, bool)
    vowel[5:7] = True
    out = cmp.compare((hz, voiced), (other, other_voiced), vowel, np.zeros(n), ("a", "b"))
    assert out["both_voiced"] == 90 and out["agree"] == 85 and out["octave"] == 2 and out["gross_other"] == 3
    assert out["octave_b_high"] == 2 and out["b_only"] == 5 and out["a_only"] == 0
    assert out["b_only_long"] == 5 and out["b_only_low"] == 0 and out["a_only_long"] == 0
    # Near an edge: 3-6 (b's edge at 4|5) and 8-11 (a's edge at 9|10).
    assert out["b_only_vowel"] == 2 and out["b_only_edge"] == 4
    assert out["a_jumps"] == 0 and out["b_jumps"] == 2  # into and out of the octave
    assert out["b_untrusted"] == 2 and out["a_untrusted"] == 0
    s = cmp.summary(out, ("a", "b"))
    assert s["agree_50_cents"] == pytest.approx(85 / 90, abs=1e-4) and s["b_jumps_per_hour"] > 0
    json.dumps(s)


def test_referee_sides():
    hz = np.full(10, 200.0)
    on = np.ones(10, bool)
    b = hz.copy()
    b[:4] = 400.0
    c = hz.copy()
    c[:2] = 400.0
    off = on.copy()
    off[8:] = False
    out = cmp.referee((hz, on), (b, off), (c, on), ("a", "b"))
    assert out["pitch_disputes"] == 4 and out["pitch_sides_a"] == 2 and out["pitch_sides_b"] == 2
    assert out["voicing_disputes"] == 2 and out["voicing_sides_a"] == 2 and out["voicing_sides_b"] == 0
