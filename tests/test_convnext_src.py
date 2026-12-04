"""The ConvNeXt head with the harmonic source as input (issue #90, arm 14): --head convnext-src."""

import math

import numpy as np
import pytest
import torch
from test_train import arguments, fake_data

from aula_voice.config import Config
from aula_voice.export import export
from aula_voice.listen import student_from_checkpoint
from aula_voice.model import ConvNeXtSourceHead, Student, parameter_counts
from aula_voice.train import Trainer

SRC = Config(head="convnext-src", source_phase="seeded")
HOP = SRC.hop


def flat_pitch(hz, frames, batch=1):
    condition = torch.zeros(batch, frames, 3)
    condition[..., 0] = math.log(hz / SRC.pitch_reference_hz)
    condition[..., 1] = 1.0
    return condition


def tokens(length=24, seed=0):
    ids = torch.randint(16, 170, (1, length), generator=torch.Generator().manual_seed(seed))
    ids[0, 0] = ids[0, -1] = 0
    return ids


def test_the_configuration():
    assert Config.from_dict(SRC.to_dict()) == SRC
    assert Config.from_dict(Config(head="convnext-src").to_dict()) == Config(head="convnext-src")
    assert set(SRC.to_dict()) - set(Config().to_dict()) == {"head", "harmonic_limit", "source_phase"}
    with pytest.raises(ValueError, match="aperiodic_cap"):
        Config(head="convnext-src", aperiodic_cap=0.5)
    counts, default = parameter_counts(Student(SRC)), parameter_counts(Student(Config()))
    # Only the input layer of the source: 3 values for each of the 601 bins to the 256 channels.
    assert counts["head"] - default["head"] == 3 * 601 * 256 + 256


@pytest.mark.parametrize("config", [SRC, Config(head="convnext-src"), Config(head="convnext-src", head_fft=2400)])
def test_the_head_runs_and_its_output_has_the_right_shape(config):
    head = Student(config).head.eval()
    assert isinstance(head, ConvNeXtSourceHead)
    hidden, condition = torch.randn(2, 30, config.channels), flat_pitch(150, 30, 2)
    mask = torch.arange(30)[None] < torch.tensor([30, 20])[:, None]
    with torch.no_grad():
        wave = head(hidden, condition, mask)
    assert wave.shape == (2, 30 * HOP) and torch.isfinite(wave).all()
    assert float(wave[1, 20 * HOP:].abs().max()) == 0.0
    # A row in a batch gives the same audio as alone.
    with torch.no_grad():
        alone = head(hidden[1:, :20], condition[1:, :20])
    torch.testing.assert_close(wave[1:, :20 * HOP], alone, atol=1e-5, rtol=1e-4)


def test_the_output_phase_follows_the_source():
    """With a trunk phase of 0 and a flat magnitude, the output spectrum has the phase of the source's
    STFT in each bin: a harmonic of the output moves with F0 from frame to frame."""
    torch.manual_seed(0)
    head = Student(SRC).head.eval()
    with torch.no_grad():
        head.out.weight.zero_()
        head.out.bias.zero_()
    condition = flat_pitch(200, 20)
    real, imaginary = head.spectrum(torch.randn(1, 20, SRC.channels), condition, None)
    source = head.source_spectrum(head.source(condition, None), 20)
    harmonic = round(1000 * SRC.istft_fft / SRC.sample_rate)   # the 5th harmonic, at 1 kHz
    out = torch.complex(real, imaginary)[0, :, harmonic]
    torch.testing.assert_close(torch.angle(out * source[0, :, harmonic].conj()), torch.zeros(20), atol=1e-4, rtol=0)
    assert torch.allclose(out.abs(), torch.ones(20))


def test_two_runs_give_the_same_audio():
    model = Student(SRC).eval()
    ids = tokens()
    first, _, _ = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    second, _, _ = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    assert torch.equal(first, second)


def test_fp16_autocast_gives_finite_gradients():
    torch.manual_seed(0)
    model = Student(SRC)
    hidden = torch.randn(2, 30, SRC.channels, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.float16):
        wave = model.head(hidden, flat_pitch(150, 30, 2))
    assert wave.dtype == torch.float32 and torch.isfinite(wave).all()
    wave.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.head.parameters())
    assert float(model.head.source_in.weight.grad.abs().sum()) > 0


def test_it_does_not_export_yet(tmp_path):
    with pytest.raises(ValueError, match="ConvNeXt"):
        export(Student(SRC), tmp_path / "student.onnx")


def test_a_training_step_saves_and_resumes(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    flags = ("--head", "convnext-src", "--source-phase", "seeded")
    trainer = Trainer(arguments(data, out, *flags), log=lambda _: None)
    for _ in range(2):   # the second step is in the adversarial phase
        assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    assert Trainer(arguments(data, out, *flags), log=lambda _: None).step == 2
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out), log=lambda _: None)
    state = torch.load(sorted(out.glob("checkpoint-*.pt"))[-1], map_location="cpu", weights_only=True)
    model = student_from_checkpoint(state)
    ids = tokens()
    wave, _, _ = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    expected, _, _ = trainer.system.model.eval().synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    assert torch.equal(wave, expected)
