"""The head choice (issue #45): tiny-voca's source-filter head next to the ConvNeXt head."""

import numpy as np
import pytest
import torch
from test_train import arguments, fake_data

from aula_voice.config import SOURCE_FILTER_FIELDS, Config
from aula_voice.export import export
from aula_voice.listen import student_from_checkpoint
from aula_voice.model import Head, Student, parameter_counts
from aula_voice.source_filter import SourceFilterHead
from aula_voice.train import Trainer

SOURCE_FILTER = Config(head="source-filter")


def tokens(length=24, seed=0):
    ids = torch.randint(16, 170, (1, length), generator=torch.Generator().manual_seed(seed))
    ids[0, 0] = ids[0, -1] = 0
    return ids


def test_the_default_head_is_unchanged():
    config = Config()
    assert config.head == "convnext"
    # The configuration of a default run has no new keys: old checkpoints load, new ones are the same.
    assert not set(SOURCE_FILTER_FIELDS) & set(config.to_dict())
    assert Config.from_dict(config.to_dict()) == config
    model = Student(config)
    assert isinstance(model.head, Head)
    assert parameter_counts(model)["head"] == 3_836_082
    assert parameter_counts(model)["total"] == 8_366_006


def test_the_source_filter_head():
    with pytest.raises(ValueError):
        Config(head="other")
    assert Config.from_dict(SOURCE_FILTER.to_dict()) == SOURCE_FILTER
    assert SOURCE_FILTER.to_dict()["head"] == "source-filter"
    model = Student(SOURCE_FILTER)
    assert isinstance(model.head, SourceFilterHead)
    counts, default = parameter_counts(model), parameter_counts(Student(Config()))
    # tiny-voca's head: two linear maps from 192 channels (80 + 16 + 2 and 32 + 4 outputs).
    assert counts["head"] == 192 * 98 + 98 + 192 * 36 + 36 == 25_862
    # The body is the same.
    assert {k: v for k, v in counts.items() if k not in ("head", "total")} == {
        k: v for k, v in default.items() if k not in ("head", "total")}


def test_the_source_filter_head_is_deterministic():
    torch.manual_seed(0)
    model = Student(SOURCE_FILTER).eval()
    # Weights that are not zero, so that the noise branch makes sound.
    with torch.no_grad():
        for p in model.head.parameters():
            p.add_(0.05 * torch.randn_like(p))
    ids = tokens()
    first, samples, durations = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    second, _, _ = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    assert torch.equal(first, second)
    assert first.shape[1] == int(samples) == int(durations.sum()) * SOURCE_FILTER.hop
    assert float(first.abs().max()) > 0

    # In a batch, padded after a longer row, a row gives the same audio as alone.
    head = model.head
    hidden = torch.randn(2, 40, SOURCE_FILTER.channels)
    condition = torch.zeros(2, 40, 3)
    condition[..., 0] = 0.1 * torch.randn(2, 40)
    mask = torch.arange(40)[None] < torch.tensor([40, 25])[:, None]
    with torch.no_grad():
        batch = head(hidden * mask[..., None], condition, mask)
        alone = head(hidden[1:, :25], condition[1:, :25], mask[1:, :25])
    torch.testing.assert_close(batch[1, :25 * SOURCE_FILTER.hop], alone[0], atol=1e-5, rtol=0)
    assert float(batch[1, 25 * SOURCE_FILTER.hop:].abs().max()) == 0

    # Training draws a new noise and start phase, as tiny-voca's training does.
    head.train()
    with torch.no_grad():
        assert not torch.equal(head(hidden, condition, mask), head(hidden, condition, mask))


def test_only_the_convnext_head_exports(tmp_path):
    with pytest.raises(ValueError, match="ConvNeXt"):
        export(Student(SOURCE_FILTER), tmp_path / "student.onnx")


def test_a_training_step_with_the_source_filter_head(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    trainer = Trainer(arguments(data, out, "--head", "source-filter"), log=lambda _: None)
    assert isinstance(trainer.system.model.head, SourceFilterHead)
    assert "head" not in trainer.recipe
    before = [p.detach().clone() for p in trainer.system.model.head.parameters()]
    metrics = trainer.train_step()
    assert np.isfinite(metrics["loss"])
    metrics = trainer.train_step()  # the adversarial phase
    assert "discriminator" in metrics and np.isfinite(metrics["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.system.model.head.parameters()))

    # Validation is the same on each call (eval mode: fixed noise, phase 0).
    first, second = trainer.validate(), trainer.validate()
    assert first == second and np.isfinite(first["validation_predicted_mel"])
    assert "samples" in trainer.samples()

    # The checkpoint resumes, and the listening page makes the same Student from it.
    trainer.save()
    resumed = Trainer(arguments(data, out, "--head", "source-filter"), log=lambda _: None)
    assert resumed.step == 2
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out), log=lambda _: None)
    state = torch.load(sorted(out.glob("checkpoint-*.pt"))[-1], map_location="cpu", weights_only=True)
    model = student_from_checkpoint(state)
    assert isinstance(model.head, SourceFilterHead) and not model.training
    ids = tokens()
    wave, _, _ = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    expected, _, _ = trainer.system.model.eval().synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    assert torch.equal(wave, expected)
