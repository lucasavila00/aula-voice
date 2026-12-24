"""The rule of the fast movement of the envelope (Config.envelope_movement, aula_voice.movement)."""

import json
from dataclasses import replace

import pytest
import torch
from test_breath_noise import BREATH
from test_breath_noise import heads as breath_heads
from test_unvoiced_noise import FRAMES

from aula_voice.export import export_head
from aula_voice.model import Student
from aula_voice.movement import movement_change
from aula_voice.release import release
from aula_voice.train import EXPORT_MIN_SNR_DB_SOURCE, snr_db

RULE = replace(BREATH, envelope_movement=3.5)


def heads():
    """The same weights without and with the rule, and an input whose frames 20 to 39 are unvoiced."""
    _, before, hidden, condition = breath_heads()
    after = Student(RULE).eval()
    after.load_state_dict(before.state_dict())
    return before, after, hidden, condition


def trunk(frames):
    """Two log magnitudes with a small movement, and a condition whose frames 15 to 24 are unvoiced. aula's test of its rule
    (crates/aula-voice-tts/src/movement.rs) has the same formulas."""
    k = torch.arange(301, dtype=torch.float64)
    wave = torch.sin(1.3 * torch.arange(frames, dtype=torch.float64)[:, None] + k / 25)[None]
    condition = torch.zeros(1, frames, 3)
    condition[:, :15, 1] = condition[:, 25:, 1] = 1.0
    return (-1 + 0.1 * wave - k / 100).float(), (-3 + 0.1 * wave).float(), condition


def test_the_configuration():
    assert "envelope_movement" not in BREATH.to_dict()
    assert type(RULE).from_dict(RULE.to_dict()) == RULE
    for value in (-1.0, 21.0):
        with pytest.raises(ValueError, match="envelope_movement"):
            replace(RULE, envelope_movement=value)


def test_the_change_is_that_of_the_engine():
    change = movement_change(RULE, *trunk(40))[0]
    for frame, k, want in ((0, 100, -0.0738090), (7, 3, 0.0717624), (25, 30, 0.0304492), (31, 64, -0.1628090)):
        assert float(change[frame, k]) == pytest.approx(want, abs=2e-5)


def test_only_the_voiced_frames_change():
    before, after, hidden, condition = heads()
    with torch.no_grad():
        old, new = (torch.complex(*m.head.spectrum(hidden, condition, None))[0] for m in (before, after))
    assert torch.equal(new[20:40], old[20:40])
    assert not torch.equal(new[:20], old[:20]) and not torch.equal(new[40:], old[40:])


def test_a_strength_of_almost_0_changes_nothing():
    change = movement_change(replace(RULE, envelope_movement=1e-9), *trunk(FRAMES))
    assert float(change.abs().max()) < 1e-5


def test_the_levels_stay_and_a_small_movement_gets_larger():
    magnitude, aperiodic, condition = trunk(FRAMES)
    change = movement_change(RULE, magnitude, aperiodic, condition)
    power = (2 * magnitude).exp() + (2 * aperiodic).exp()
    moved = power * (2 * change).exp()
    torch.testing.assert_close(moved.sum(-1), power.sum(-1), rtol=1e-4, atol=0)

    def size(value):   # of the movement from frame to frame, in the middle of a voiced run
        return float(value.log()[0, 3:12].diff(dim=0).square().mean().sqrt())

    assert 1.5 * size(power) < size(moved) < 3.1 * size(power)


def test_each_voiced_run_and_each_row_of_a_batch_is_alone():
    magnitude, aperiodic, condition = trunk(FRAMES)
    whole = movement_change(RULE, magnitude, aperiodic, condition)
    alone = movement_change(RULE, magnitude[:, 25:], aperiodic[:, 25:], condition[:, 25:])
    torch.testing.assert_close(whole[:, 25:], alone, atol=1e-6, rtol=0)
    mask = (torch.arange(FRAMES) < 10)[None]
    padded = movement_change(RULE, magnitude, aperiodic, condition, mask)
    torch.testing.assert_close(
        padded[:, :10], movement_change(RULE, magnitude[:, :10], aperiodic[:, :10], condition[:, :10]), atol=1e-6, rtol=0)
    assert not padded[:, 10:].any()


def test_the_onnx_graph_has_the_rule(tmp_path):
    import onnxruntime as ort

    _, after, hidden, condition = heads()
    session = ort.InferenceSession(str(export_head(after, tmp_path / "head.onnx")), providers=["CPUExecutionProvider"])
    for frames in (FRAMES, 45):   # the graph takes each length
        audio, = session.run(None, {"hidden": hidden[:, :frames].numpy(), "condition": condition[:, :frames].numpy()})
        with torch.no_grad():
            assert snr_db(after.head(hidden[:, :frames], condition[:, :frames]).numpy(), audio) >= EXPORT_MIN_SNR_DB_SOURCE


def test_a_release_can_add_the_rule_to_a_checkpoint(tmp_path):
    torch.save({"config": BREATH.to_dict(), "model": Student(BREATH).state_dict()}, tmp_path / "c.pt")
    for value in (0.0, 3.5):
        release(tmp_path / "c.pt", tmp_path / "out", onnx=False, envelope_movement=value)
        written = json.loads((tmp_path / "out" / "config.json").read_text())["student_config"]
        assert written.get("envelope_movement", 0.0) == value
