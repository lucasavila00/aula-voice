"""The timing model (issue #165): text encoder and duration predictor only."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from aula_voice.config import LANGUAGE_PT, Config
from aula_voice.data.pins import VOICE_PT
from aula_voice.dataset import collate
from aula_voice.model import TIMING_MODULES, Student
from aula_voice.release import release, release_config
from aula_voice.pretrain import duration_loss, masked_mean, parser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import timing_eval  # noqa: E402

from test_pretrain import arguments, fake_data  # noqa: E402


def duration_arguments(data, out, *extra):
    return parser().parse_args([
        "--data", str(data), "--out", str(out), "--parts", "durations", "--device", "cpu",
        "--steps", "2", "--batch-frames", "300", "--max-batch", "2", "--log-every", "1",
        "--eval-every", "1", "--sample-every", "1", "--validation-size", "2", *extra,
    ])


def portuguese_timing_set(tmp_path):
    """A durfix set with Kokoro's pitch tracker, and no audio or prosody arrays on disk."""
    data = fake_data(tmp_path / "data")
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["settings"]["language"] = LANGUAGE_PT
    manifest["settings"]["voice"] = VOICE_PT
    manifest["settings"]["durations"] = {"first_frames": 4, "decay_frames": 4}
    manifest["settings"]["pitch"] = {"tracker": "kokoro"}
    (data / "manifest.json").write_text(json.dumps(manifest))
    shard = data / "shards" / "00000"
    (shard / "audio.npy").unlink()
    (shard / "prosody.npy").unlink()
    return data


def test_parts_is_omitted_for_the_full_student():
    from aula_voice.data.build import settings

    assert "parts" not in Config().to_dict()
    assert "parts" not in settings(1.0, 15.0, 256)
    assert "parts" not in release_config(Config(), {}, "x")["student_config"]
    assert Config.from_dict(Config().to_dict()).parts == "full"
    timing = Config(parts="durations", language=LANGUAGE_PT, speakers=(VOICE_PT,), duration_labels="own-sound")
    assert timing.to_dict()["parts"] == "durations"
    assert Config.from_dict(timing.to_dict()) == timing
    with pytest.raises(ValueError, match="parts"):
        Config(parts="audio")


def test_a_timing_state_dict_loads_into_the_full_student():
    torch.manual_seed(0)
    timing = Student(Config(parts="durations"))
    torch.manual_seed(1)
    full = Student(Config())
    owned = {f"{name}.{key}" for name in TIMING_MODULES for key in getattr(timing, name).state_dict()}
    timing_sd, full_sd = timing.state_dict(), full.state_dict()
    assert set(timing_sd) == owned
    assert set(timing_sd) == {k for k in full_sd if k.split(".", 1)[0] in TIMING_MODULES}
    for key, value in timing_sd.items():
        assert full_sd[key].shape == value.shape
    missing, unexpected = full.load_state_dict(timing_sd, strict=False)
    assert list(unexpected) == []
    assert not any(k.split(".", 1)[0] in TIMING_MODULES for k in missing)
    assert sum(p.numel() for p in timing.parameters()) == 1_747_009
    tokens = sum(p.numel() for p in timing.tokens.parameters())
    voices = sum(p.numel() for p in timing.voices.parameters())
    assert tokens + voices == 34_368
    assert sum(p.numel() for p in timing.encoder.parameters()) == 1_588_864
    assert sum(p.numel() for p in timing.duration.parameters()) == 123_777
    timing.eval()
    full.eval()
    ids = torch.tensor([[0, 20, 21, 16, 22, 0], [0, 30, 31, 0, 0, 0]])
    lengths = torch.tensor([6, 3])
    speakers = torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        hidden, mask = timing.encode(ids, lengths, speakers)
        first = timing.predict_durations(hidden, mask)
        again = timing.predict_durations(*timing.encode(ids, lengths, speakers))
        copied = full.predict_durations(*full.encode(ids, lengths, speakers))
    assert torch.equal(first, again)
    assert torch.equal(first, copied)
    assert int(first[0].min()) >= 1 and int(first[1, :3].min()) >= 1
    assert int(first[1, 3:].sum()) == 0


def test_head_flags_are_an_error(tmp_path):
    from aula_voice.pretrain import Trainer

    data = fake_data(tmp_path / "data")
    with pytest.raises(ValueError, match="gan-start"):
        Trainer(arguments(data, tmp_path / "run", "--parts", "durations"), log=lambda _: None)
    with pytest.raises(ValueError, match="head"):
        Trainer(duration_arguments(data, tmp_path / "h", "--head", "convnext-src"), log=lambda _: None)
    with pytest.raises(ValueError, match="gan-ratio"):
        Trainer(duration_arguments(data, tmp_path / "g", "--gan-ratio", "0.2"), log=lambda _: None)
    with pytest.raises(ValueError, match="phase-loss"):
        Trainer(duration_arguments(data, tmp_path / "p", "--phase-loss", "0.1"), log=lambda _: None)
    with pytest.raises(ValueError, match="pitch-labels"):
        Trainer(duration_arguments(data, tmp_path / "pl", "--pitch-labels", "kokoro"), log=lambda _: None)
    with pytest.raises(ValueError, match="source-aperiodic"):
        Trainer(duration_arguments(data, tmp_path / "s", "--source-aperiodic"), log=lambda _: None)


def test_a_durations_run_learns_only_the_duration_loss(tmp_path):
    from aula_voice.pretrain import Trainer

    data = portuguese_timing_set(tmp_path)
    out = tmp_path / "run"
    trainer = Trainer(duration_arguments(data, out), log=lambda _: None)
    assert trainer.critics is None and trainer.critic_optimizer is None
    assert trainer.config.parts == "durations"
    assert trainer.config.to_dict()["parts"] == "durations"
    assert trainer.config.to_dict()["language"] == LANGUAGE_PT
    assert trainer.config.to_dict()["speakers"] == (VOICE_PT,)
    assert trainer.config.duration_labels == "own-sound"
    assert trainer.recipe["parts"] == "durations"
    assert trainer.optimizer.param_groups[0]["betas"] == (0.8, 0.99)
    assert trainer.args.learning_rate == pytest.approx(3e-4)
    assert trainer.scheduler.base_lrs[0] == pytest.approx(3e-4)
    assert (trainer.args.warmup, trainer.args.lr_half_life, trainer.args.grad_clip, trainer.args.seed) == (
        1000, 100000, 10, 20261201)
    group = trainer.optimizer.param_groups[0]
    assert {id(p) for p in group["params"]} == {id(p) for p in trainer.system.model.parameters()}
    batch = collate([trainer.train_set[0], trainer.train_set[1]])
    assert "wave" not in batch and "prosody" not in batch
    assert batch["speeds"].tolist() == pytest.approx([1.0, 0.9])
    trainer.system.eval()
    with torch.no_grad():
        loss, terms, auxiliary = trainer.system.objective(batch, 1.0)
        hidden, mask = trainer.system.model.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
        output = trainer.system.model.duration(hidden, mask)[..., 0].float()
    target = torch.log1p(batch["durations"].float() * torch.tensor([[1.0], [0.9]]))
    assert float(loss) == pytest.approx(float(terms["duration"]))
    assert auxiliary == {} and "mel" not in terms and "pitch" not in terms
    assert terms["duration"].item() == pytest.approx(masked_mean((output - target).square(), mask).item(), rel=1e-5)
    wrong = torch.log1p(batch["durations"].float())
    assert terms["duration"].item() != pytest.approx(masked_mean((output - wrong).square(), mask).item(), rel=1e-5)
    trainer.system.train()
    metrics = trainer.train_step()
    assert "discriminator" not in metrics and np.isfinite(metrics["loss"])
    trainer.save()
    state = torch.load(out / "checkpoint-00000001.pt", weights_only=True)
    assert set(k.split(".", 1)[0] for k in state["model"]) == set(TIMING_MODULES)
    assert "critics" not in state and state["config"]["parts"] == "durations"
    assert state["config"]["duration_labels"] == "own-sound"
    timing_eval.main(["--set", str(data), "--checkpoint", str(out / "checkpoint-00000001.pt"),
                      "--out", str(tmp_path / "row.json")])
    row = json.loads((tmp_path / "row.json").read_text())
    assert row["validation_clips"] == 1 and row["word_start_vs_aligner_ms"] is None
    assert "Step 6" in row["aligner_note"]
    trainer.system.model.eval()
    with torch.no_grad():
        expected, *_ = duration_loss(trainer.system.model, collate([trainer.validation_set[0]]))
    assert row["duration_loss"] == pytest.approx(float(expected), rel=1e-5)
    assert row["clip_length_abs_error_percent"]["median"] >= 0
    resumed = Trainer(duration_arguments(data, out), log=lambda _: None)
    assert resumed.step == 1 and resumed.resumed_from == "checkpoint-00000001.pt"
    assert resumed.run() == 0
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert records[0]["parameters"]["inference"] == 1_747_009
    assert "critics" not in records[0]["parameters"]
    assert any("validation_duration" in record for record in records)
    assert not any("export_max_abs_diff" in record for record in records)
    assert not (out / "samples").exists()


def test_a_full_student_recipe_omits_parts(tmp_path):
    from aula_voice.pretrain import Trainer

    data = fake_data(tmp_path / "data")
    trainer = Trainer(arguments(data, tmp_path / "run"), log=lambda _: None)
    assert "parts" not in trainer.recipe
    assert "parts" not in trainer.config.to_dict()
    assert trainer.critics is not None


def test_label_measures_and_accent_stripping():
    assert timing_eval.strip_accents("Coração") == "coracao"
    assert timing_eval.strip_accents("Não") == "nao"
    assert timing_eval.strip_accents("Ação") == "acao"
    assert timing_eval.words_for_aligner("Olá, mundo.") == "ola mundo"
    assert timing_eval.words_for_aligner("2 reais") == "2 reais"
    ids = [0, 5, 6, 16, 7, 0]
    teacher = [2, 4, 4, 2, 6, 2]
    assert timing_eval.word_start_frames(ids, teacher) == [2, 12]
    assert timing_eval.clip_length_error_percent(teacher, teacher) == 0
    assert timing_eval.word_start_errors_ms(ids, teacher, teacher, 300, 24000) == [0.0, 0.0]
    predicted = [2, 6, 4, 2, 6, 2]
    assert timing_eval.clip_length_error_percent(predicted, teacher) == pytest.approx(10)
    assert timing_eval.word_start_errors_ms(ids, predicted, teacher, 300, 24000) == pytest.approx([0, 25])
    stats = timing_eval.absolute_error_stats([0, 25])
    assert stats["median_abs"] == pytest.approx(12.5)
    signed = timing_eval.signed_error_stats([-3])
    assert signed["median_signed"] == -3 and signed["median_abs"] == 3 and signed["p95"] == 3


def test_the_aligner_is_left_for_step_6():
    import importlib.util

    if importlib.util.find_spec("torchaudio") is not None:
        pytest.skip("torchaudio is installed; step 6 runs MMS_FA")
    with pytest.raises(RuntimeError, match="Step 6"):
        timing_eval.aligner_word_starts_ms(np.zeros(240), 24000, "ola mundo")


def test_a_timing_release_writes_durations_only(tmp_path):
    import onnxruntime as ort
    from safetensors.torch import load_file

    from aula_voice.release import load

    torch.manual_seed(0)
    config = Config(parts="durations", language=LANGUAGE_PT, speakers=(VOICE_PT,), duration_labels="own-sound")
    model = Student(config).eval()
    path = tmp_path / "checkpoint.pt"
    weights = dict(model.state_dict())
    weights["head.extra"] = torch.zeros(3)
    torch.save({"config": config.to_dict(), "step": 4, "model": weights}, path)
    out = tmp_path / "out"
    release(path, out)
    stored = load_file(str(out / "model.safetensors"))
    assert set(stored) == set(model.state_dict())
    assert all(name.split(".", 1)[0] in TIMING_MODULES for name in stored)
    assert all(tensor.dtype == torch.float32 for tensor in stored.values())
    written = json.loads((out / "config.json").read_text())
    assert written["format"] == "aula-voice-raw"
    student = written["student_config"]
    assert student["parts"] == "durations"
    assert student["language"] == LANGUAGE_PT
    assert student["speakers"] == [VOICE_PT]
    assert student["duration_labels"] == "own-sound"
    assert set(written["inputs"]) == {"input_ids", "voice"}
    assert set(written["outputs"]) == {"durations"}
    ids = torch.tensor([[0, 20, 21, 16, 22, 0]])
    lengths, speakers = torch.tensor([6]), torch.tensor([0])
    again = load(out)
    with torch.no_grad():
        expected = model.predict_durations(*model.encode(ids, lengths, speakers))
        assert torch.equal(expected, again.predict_durations(*again.encode(ids, lengths, speakers)))
    session = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [item.name for item in session.get_inputs()] == ["input_ids", "voice"]
    assert [item.name for item in session.get_outputs()] == ["durations"]
    feed = {"input_ids": ids.numpy(), "voice": np.array([0])}
    first = session.run(None, feed)[0]
    assert np.array_equal(first, expected.numpy())
    assert np.array_equal(first, session.run(None, feed)[0])
