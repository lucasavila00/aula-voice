"""The fixes of issue #101 for the head convnext-src: the aperiodic part with a fixed phase table
(--source-aperiodic) and the band limit of the source (--harmonic-limit)."""

import warnings

import numpy as np
import onnxruntime as ort
import pytest
import torch
from test_train import arguments, fake_data

from aula_voice.config import Config
from aula_voice.export import export
from aula_voice.model import NOISE_FRAMES, NOISE_SEED, Student, hash32, noise_phases
from aula_voice.train import EXPORT_MIN_SNR_DB_SOURCE, Trainer, snr_db

BASE = Config(head="convnext-src", source_phase="seeded")
APERIODIC = Config(head="convnext-src", source_phase="seeded", source_aperiodic=True)
LIMITED = Config(head="convnext-src", source_phase="seeded", harmonic_limit=5000 / 24000)


def gliding_condition(frames, seed=0):
    """A voiced pitch curve that moves a little from frame to frame."""
    steps = torch.randn(1, frames, generator=torch.Generator().manual_seed(seed)) * 0.03
    condition = torch.zeros(1, frames, 3)
    condition[..., 0] = torch.cumsum(steps, 1).clamp(-0.7, 0.5)
    condition[..., 1] = 1.0
    return condition


def test_the_configuration():
    assert Config.from_dict(APERIODIC.to_dict()) == APERIODIC and APERIODIC.to_dict()["source_aperiodic"]
    assert Config.from_dict(LIMITED.to_dict()) == LIMITED
    # Off by default: the configuration of arm 16 has no new key.
    assert "source_aperiodic" not in BASE.to_dict()
    with pytest.raises(ValueError, match="source_aperiodic"):
        Config(source_aperiodic=True)
    with pytest.raises(ValueError, match="harmonic_limit"):
        Config(head="convnext-src", harmonic_limit=0.6)


def test_the_phase_table_is_the_hash_of_frame_and_bin():
    table = noise_phases(601)
    assert table.shape == (NOISE_FRAMES, 601)
    for t, b in ((0, 0), (3, 17), (255, 600), (128, 1)):
        assert table[t, b].item() == pytest.approx(2 * np.pi * hash32(NOISE_SEED + t * 65536 + b) / 2 ** 32, abs=1e-12)
    # The phases spread over the circle: the mean phasor of the table is near 0.
    assert abs(torch.polar(torch.ones((), dtype=table.dtype), table).mean()) < 0.01


def aperiodic_level(head, value):
    with torch.no_grad():
        head.out.bias[2 * head.bins:] = value


def test_the_aperiodic_part_is_heard_and_the_same_twice():
    torch.manual_seed(0)
    model = Student(APERIODIC).eval()
    hidden, condition = torch.randn(1, 40, APERIODIC.channels), gliding_condition(40)
    with torch.no_grad():
        aperiodic_level(model.head, -30.0)   # the aperiodic part silent
        quiet = model.head(hidden, condition)
        aperiodic_level(model.head, 2.0)     # the aperiodic part loud
        first, second = model.head(hidden, condition), model.head(hidden, condition)
    assert torch.equal(first, second)
    assert float((first - quiet).square().mean()) > float(quiet.square().mean())


def test_a_row_in_a_batch_gives_the_same_audio_as_alone():
    torch.manual_seed(0)
    model = Student(APERIODIC).eval()
    aperiodic_level(model.head, 1.0)
    hidden, condition = torch.randn(2, 30, APERIODIC.channels), gliding_condition(30).repeat(2, 1, 1)
    mask = torch.arange(30)[None] < torch.tensor([30, 20])[:, None]
    with torch.no_grad():
        batch = model.head(hidden, condition, mask)
        alone = model.head(hidden[1:, :20], condition[1:, :20])
    torch.testing.assert_close(batch[1:, :20 * APERIODIC.hop], alone, atol=1e-5, rtol=1e-4)


def source_energy_above(config, hz):
    head = Student(config).head.eval()
    with torch.no_grad():
        spectrum = head.source_spectrum(head.source(gliding_condition(80), None), 80)
    bins = torch.fft.rfftfreq(config.istft_fft, 1 / config.sample_rate)
    power = spectrum.abs().square()
    return float(power[..., bins > hz].sum() / power.sum())


def test_the_limited_source_has_no_harmonics_above_its_limit():
    assert source_energy_above(BASE, 6000) > 0.3
    assert source_energy_above(LIMITED, 6000) < 1e-4


@pytest.mark.parametrize("flags", [("--source-aperiodic",), ("--harmonic-limit", "0.2083")])
def test_a_training_step_saves_and_resumes(tmp_path, flags):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    base = ("--head", "convnext-src", "--source-phase", "seeded", "--phase-loss", "2.0")
    trainer = Trainer(arguments(data, out, *base, *flags), log=lambda _: None)
    for _ in range(2):   # the second step is in the adversarial phase
        assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    assert Trainer(arguments(data, out, *base, *flags), log=lambda _: None).step == 2
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out, *base), log=lambda _: None)


def test_the_limit_is_refused_for_the_head_without_a_source(tmp_path):
    data = fake_data(tmp_path / "data")
    with pytest.raises(ValueError, match="harmonic-limit"):
        Trainer(arguments(data, tmp_path / "run", "--harmonic-limit", "0.2"), log=lambda _: None)


@pytest.mark.parametrize("config", [APERIODIC, LIMITED], ids=["aperiodic", "limited"])
def test_the_onnx_graph_gives_the_audio_of_pytorch(tmp_path, config):
    torch.manual_seed(0)
    model = Student(config).eval()
    if config.source_aperiodic:
        aperiodic_level(model.head, 0.0)   # the aperiodic part as loud as the harmonic part at the start
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = export(model, tmp_path / "student.onnx")
    ids = torch.randint(16, 170, (1, 30), generator=torch.Generator().manual_seed(5))
    ids[0, 0] = ids[0, -1] = 0
    audio, durations = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"input_ids": ids.numpy(), "voice": np.array([0]), "speed": np.array([1.0], dtype=np.float32)})
    wave, _, expected = model.synthesize(ids, torch.tensor([30]), torch.tensor([0]))
    assert np.array_equal(durations, expected.numpy())
    assert snr_db(wave.numpy(), audio) >= EXPORT_MIN_SNR_DB_SOURCE
