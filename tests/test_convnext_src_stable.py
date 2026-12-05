"""The stable source features of the head convnext-src (issue #99): --src-features stable."""

import warnings

import numpy as np
import onnxruntime as ort
import pytest
import torch
from test_train import arguments, fake_data

from aula_voice.config import Config
from aula_voice.export import export
from aula_voice.model import SEEDED_PHASES, Student, harmonic_train
from aula_voice.train import EXPORT_MIN_SNR_DB_SOURCE, Trainer, snr_db

PHASE = Config(head="convnext-src", source_phase="seeded")
STABLE = Config(head="convnext-src", source_phase="seeded", src_features="stable")


def gliding_condition(frames, seed=0):
    steps = torch.randn(1, frames, generator=torch.Generator().manual_seed(seed)) * 0.03
    condition = torch.zeros(1, frames, 3)
    condition[..., 0] = torch.cumsum(steps, 1).clamp(-0.7, 0.5)
    condition[..., 1] = 1.0
    return condition


def features(head, condition):
    with torch.no_grad():
        return head.source_features(head.source_spectrum(head.source(condition, None), condition.shape[1]))[0]


def test_the_configuration():
    assert Config.from_dict(STABLE.to_dict()) == STABLE and STABLE.to_dict()["src_features"] == "stable"
    # Off by default: the configuration of arm 14 has no new key.
    assert "src_features" not in PHASE.to_dict()
    with pytest.raises(ValueError, match="src_features"):
        Config(head="harmonic", src_features="stable")


@pytest.mark.parametrize("change", ["constant", "pitch"])
def test_the_trunk_input_hardly_follows_the_running_phase(change):
    """A constant shift of the running phase, or a pitch change of 1e-4 in log F0 (0.17 cents): the stable
    features move much less than the phase features of arm 14."""
    frames = 400   # 5 s
    condition = gliding_condition(frames)
    moved = {}
    for name, config in (("phase", PHASE), ("stable", STABLE)):
        head = Student(config).head.eval()
        before = features(head, condition)
        if change == "pitch":
            other = condition.clone()
            other[..., 0] += 1e-4
            after = features(head, other)
        else:
            # The running phase shifted by a constant: every harmonic k by k x 0.5 radians.
            original = head.source

            def shifted(c, mask):
                # The running phase of the fundamental plus 0.5 rad: harmonic k starts k x 0.5 rad later.
                phases = tuple(p + 0.5 * k for k, p in enumerate(SEEDED_PHASES))
                with torch.no_grad():
                    return harmonic_train(head.frequency(c[..., 0]), config.sample_rate, config.hop,
                                          config.harmonic_limit, phases)
            head.source = shifted
            after = features(head, condition)
            head.source = original
        bins = head.bins
        moved[name] = float((after[..., bins:] - before[..., bins:]).abs().mean())
    assert moved["stable"] < 0.25 * moved["phase"], moved


def test_the_output_has_the_right_shape_and_the_same_audio_twice():
    model = Student(STABLE).eval()
    hidden, condition = torch.randn(2, 30, STABLE.channels), gliding_condition(30).repeat(2, 1, 1)
    mask = torch.arange(30)[None] < torch.tensor([30, 20])[:, None]
    with torch.no_grad():
        first, second = model.head(hidden, condition, mask), model.head(hidden, condition, mask)
        alone = model.head(hidden[1:, :20], condition[1:, :20])
    assert first.shape == (2, 30 * STABLE.hop) and torch.equal(first, second)
    torch.testing.assert_close(first[1:, :20 * STABLE.hop], alone, atol=1e-5, rtol=1e-4)


def test_a_training_step_saves_and_resumes(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    flags = ("--head", "convnext-src", "--source-phase", "seeded", "--src-features", "stable")
    trainer = Trainer(arguments(data, out, *flags), log=lambda _: None)
    assert trainer.config.src_features == "stable"
    for _ in range(2):   # the second step is in the adversarial phase
        assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    assert Trainer(arguments(data, out, *flags), log=lambda _: None).step == 2
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out, "--head", "convnext-src", "--source-phase", "seeded"), log=lambda _: None)


def test_the_onnx_graph_gives_the_audio_of_pytorch(tmp_path):
    torch.manual_seed(0)
    model = Student(STABLE).eval()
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
