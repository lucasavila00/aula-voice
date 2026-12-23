"""The noise rule of a breath (Config.breath_noise, issue #201)."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_time_noise import FLAGS
from test_train import arguments, fake_data
from test_unvoiced_noise import ABOVE, FRAMES, RULE

from aula_voice.export import export_head
from aula_voice.losses import NoiseRegion
from aula_voice.model import Student, noise_limit
from aula_voice.release import release
from aula_voice.train import EXPORT_MIN_SNR_DB_SOURCE, Trainer, snr_db

FROM = 300.0
BREATH = replace(RULE, breath_noise=FROM)
# The energies of the condition: the loudest frame has 1.
QUIET, LOUD = -1.3, 0.0


def heads():
    """The same weights without and with the breath rule, and an input whose frames 20 to 29 are unvoiced and loud, 30 to
    39 unvoiced and quiet, and 45 to 49 voiced and quiet."""
    torch.manual_seed(0)
    before, after = Student(RULE).eval(), Student(BREATH).eval()
    after.load_state_dict(before.state_dict())
    condition = torch.zeros(1, FRAMES, 3)
    condition[..., 0] = torch.linspace(-0.7, -0.3, FRAMES)
    condition[..., 1:] = 1.0
    condition[:, 20:40, 1] = 0.0
    condition[:, 20:30, 2] = LOUD
    condition[:, 30:40, 2] = condition[:, 45:50, 2] = QUIET
    return before, after, torch.randn(1, FRAMES, RULE.channels), condition


def test_the_configuration():
    assert "breath_noise" not in RULE.to_dict()
    assert type(BREATH).from_dict(BREATH.to_dict()) == BREATH
    for wrong in (dict(breath_noise=ABOVE), dict(unvoiced_noise=0.0)):
        with pytest.raises(ValueError, match="breath_noise"):
            replace(BREATH, **wrong)


def test_only_the_quiet_unvoiced_frames_change():
    before, after, hidden, condition = heads()
    with torch.no_grad():
        old, new = (torch.complex(*m.head.spectrum(hidden, condition, None))[0] for m in (before, after))
        noise = after.head.noise_rows(FRAMES)
    changed = torch.zeros_like(old, dtype=torch.bool)
    hz = BREATH.sample_rate / BREATH.istft_fft
    changed[30:40, int(FROM / hz) + 1:int(ABOVE / hz) + 1] = True
    assert torch.equal(new[~changed], old[~changed])
    # In the breath, each bin is the noise times a real level.
    level = (new / noise)[changed]
    assert (level.real > 0).all() and float((level.imag / level.real).abs().max()) < 1e-3
    assert not torch.isclose(new[changed], old[changed]).any()


def test_a_row_of_a_batch_has_the_limits_of_the_row_alone():
    """The padding of a short row does not count as its loudest frame."""
    condition = heads()[3][:, 20:40] - torch.tensor([0.0, 0.0, 2.0])
    padded = torch.cat((condition, torch.zeros(1, 5, 3)), dim=1)
    mask = torch.arange(25)[None] < 20
    alone = noise_limit(BREATH, condition)
    assert torch.equal(noise_limit(BREATH, padded, mask)[:, :20], alone)
    assert alone.tolist() == [[ABOVE] * 20]   # 1.3 below the loudest frame: not a breath
    limits = noise_limit(BREATH, heads()[3])[0].tolist()
    assert limits == [math.inf] * 20 + [ABOVE] * 10 + [FROM] * 10 + [math.inf] * 20


def test_the_losses_compare_levels_from_the_limit_of_each_frame():
    region = NoiseRegion(torch.tensor([[math.inf, ABOVE, FROM]]), BREATH.hop, BREATH.sample_rate)
    fft = 600   # bins of 40 Hz, and one STFT frame for each frame
    value = torch.rand(1, fft // 2 + 1, 3)
    exact = region.exact(value, fft, BREATH.hop)[0]
    assert exact.sum(0).tolist() == [301, ABOVE // 40 + 1, FROM // 40 + 1]
    levels = region.levels(value, fft, BREATH.hop)[0]
    assert torch.equal(levels == value[0], exact.bool())


def test_training_goes_on_with_the_rule(tmp_path):
    data = fake_data(tmp_path / "data")
    flags = (*FLAGS, "--phase-loss", "2", "--short-windows", "--unvoiced-noise", str(ABOVE))
    first = Trainer(arguments(data, tmp_path / "a", *flags), log=lambda _: None)
    first.save()
    start = ("--breath-noise", str(FROM), "--init-from", str(next((tmp_path / "a").glob("*.pt"))))
    trainer = Trainer(arguments(data, tmp_path / "b", *flags, *start), log=lambda _: None)
    assert trainer.config.breath_noise == FROM
    assert np.isfinite(list(trainer.train_step().values())).all()


def test_the_onnx_graph_has_the_rule(tmp_path):
    import onnxruntime as ort

    _, after, hidden, condition = heads()
    session = ort.InferenceSession(str(export_head(after, tmp_path / "head.onnx")), providers=["CPUExecutionProvider"])
    audio, = session.run(None, {"hidden": hidden.numpy(), "condition": condition.numpy()})
    with torch.no_grad():
        assert snr_db(after.head(hidden, condition).numpy(), audio) >= EXPORT_MIN_SNR_DB_SOURCE


def test_a_release_can_add_the_rule_to_a_checkpoint(tmp_path):
    torch.save({"config": RULE.to_dict(), "model": Student(RULE).state_dict()}, tmp_path / "c.pt")
    for value in (None, FROM):
        release(tmp_path / "c.pt", tmp_path / "out", onnx=False, breath_noise=value)
        written = json.loads((tmp_path / "out" / "config.json").read_text())["student_config"]
        assert written.get("breath_noise") == value
