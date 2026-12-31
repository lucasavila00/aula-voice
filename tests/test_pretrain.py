"""The training loop on the CPU, on a tiny fake dataset: one step, and a resume that continues
exactly as an unbroken run."""

import json

import numpy as np
import pytest
import torch

from aula_voice.data.build import AUDIO, to_pcm
from aula_voice.dataset import Clips, collate
from aula_voice.pretrain import EXPORT_MIN_SNR_DB, Trainer, parser, snr_db

HOP = AUDIO["hop"]


def fake_data(root, clips=6, seed=0):
    """A data folder in the layout of aula_voice.data: one shard, int16 audio."""
    rng = np.random.default_rng(seed)
    shard = root / "shards" / "00000"
    shard.mkdir(parents=True)
    parts = {"audio": [], "ids": [], "durations": [], "prosody": []}
    rows, at = [], {"audio": 0, "tokens": 0, "frames": 0}
    for n in range(clips):
        tokens = int(rng.integers(6, 12))
        ids = np.concatenate(([0], rng.integers(1, 170, tokens - 2), [0])).astype(np.int16)
        durations = rng.integers(1, 7, tokens).astype(np.int16) * 2
        frames = int(durations.sum())
        t = np.arange(frames * HOP) / AUDIO["sample_rate"]
        audio = 0.3 * np.sin(2 * np.pi * rng.uniform(100, 250) * t) + 0.01 * rng.standard_normal(len(t))
        voiced = (rng.uniform(size=frames) > 0.3).astype(np.float32)
        prosody = np.stack((voiced * rng.normal(0, 0.1, frames), voiced, rng.normal(-4, 1, frames)), -1)
        row = {
            "id": f"fake-{n}",
            "text": f"Fake clip {n}.",
            "kept": True,
            "split": "validation" if n == 0 else "train",
            "seconds": len(t) / AUDIO["sample_rate"],
            "speed": 0.9 if n == 2 else 1.0,
        }
        for name, size in (("audio", len(audio)), ("tokens", tokens), ("frames", frames)):
            row[name] = [at[name], at[name] + size]
            at[name] += size
        rows.append(row)
        parts["audio"].append(to_pcm(audio.astype(np.float32)))
        parts["ids"].append(ids)
        parts["durations"].append(durations)
        parts["prosody"].append(prosody.astype(np.float32))
    for name, values in parts.items():
        np.save(shard / f"{name}.npy", np.concatenate(values))
    (shard / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {
        "settings": {"audio": AUDIO},
        "shard_dirs": ["shards/00000"],
        "excluded_ids": [],
        "shard_sha256": {"0": "fake"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def arguments(data, out, *extra):
    return parser().parse_args(
        [
            "--data",
            str(data),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--steps",
            "10",
            "--batch-frames",
            "300",
            "--max-batch",
            "2",
            "--gan-start",
            "1",
            "--crop-samples",
            "2048",
            "--teacher-hold",
            "1",
            "--teacher-ramp",
            "2",
            "--samples",
            "1",
            "--validation-size",
            "2",
            "--no-export-check",
            *extra,
        ]
    )


@pytest.fixture
def data(tmp_path):
    return fake_data(tmp_path / "data")


def test_clips_read_the_shards(data):
    clips = Clips(data, "train")
    assert len(clips) == 5 and len(Clips(data, "validation")) == 1
    item = clips[0]
    assert item["wave"].dtype == torch.float32 and item["wave"].abs().max() <= 1
    assert len(item["wave"]) == int(item["durations"].sum()) * HOP == len(item["prosody"]) * HOP
    # Vowel frames are voiced (tiny-voca's voiced vowels).
    assert set(item["prosody"][:, 1].unique().tolist()) <= {0.0, 1.0}


def test_one_step(data, tmp_path):
    trainer = Trainer(arguments(data, tmp_path / "run"), log=lambda _: None)
    before = [p.detach().clone() for p in trainer.system.parameters()]
    metrics = trainer.train_step()
    assert trainer.step == 1 and np.isfinite(metrics["loss"])
    metrics = trainer.train_step()  # the adversarial phase
    assert "discriminator" in metrics and np.isfinite(metrics["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.system.parameters()))


def test_a_recipe_with_a_removed_option_resumes(data, tmp_path):
    """The recipes of older checkpoints (arms 23 to 36) hold "head_only_mel": false. The option was removed;
    such a checkpoint still resumes, and another value of it does not."""
    out = tmp_path / "run"
    trainer = Trainer(arguments(data, out), log=lambda _: None)
    trainer.train_step()
    state = trainer.state()
    state["recipe"] = {**state["recipe"], "head_only_mel": False}
    torch.save(state, out / "checkpoint-00000001.pt")
    assert Trainer(arguments(data, out), log=lambda _: None).step == 1
    state["recipe"]["head_only_mel"] = True
    torch.save(state, out / "checkpoint-00000001.pt")
    with pytest.raises(ValueError, match="head_only_mel"):
        Trainer(arguments(data, out), log=lambda _: None)


def test_resume_continues_exactly(data, tmp_path):
    out = tmp_path / "run"
    unbroken = Trainer(arguments(data, out), log=lambda _: None)
    for _ in range(3):
        unbroken.train_step()
    unbroken.save()
    # Validation and samples do not move the random state.
    unbroken.validate()
    unbroken.samples()
    expected = [unbroken.train_step() for _ in range(2)]
    resumed = Trainer(arguments(data, out), log=lambda _: None)
    assert resumed.step == 3 and resumed.resumed_from == "checkpoint-00000003.pt"
    got = [resumed.train_step() for _ in range(2)]
    assert got == expected
    for a, b in zip(unbroken.system.state_dict().values(), resumed.system.state_dict().values()):
        assert torch.equal(a, b)
    for a, b in zip(unbroken.critics.state_dict().values(), resumed.critics.state_dict().values()):
        assert torch.equal(a, b)


def test_keeps_the_last_two_and_refuses_a_changed_recipe(data, tmp_path):
    out = tmp_path / "run"
    trainer = Trainer(arguments(data, out), log=lambda _: None)
    for _ in range(3):
        trainer.train_step()
        trainer.save()
    assert [p.name for p in sorted(out.glob("checkpoint-*.pt"))] == ["checkpoint-00000002.pt", "checkpoint-00000003.pt"]
    assert not list(out.glob("*.tmp"))
    with pytest.raises(ValueError, match="recipe changed"):
        Trainer(arguments(data, out, "--learning-rate", "1e-3"), log=lambda _: None)


def test_run_stops_at_the_steps_and_checks_the_export(data, tmp_path):
    out = tmp_path / "run"
    args = arguments(data, out, "--sample-every", "2", "--eval-every", "2", "--log-every", "1")
    args.steps, args.export_check = 2, True
    assert Trainer(args, log=lambda _: None).run() == 0
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    check = next(r for r in records if "export_max_abs_diff" in r)
    # A relative rule (pretrain.EXPORT_MIN_SNR_DB): an absolute 1e-4 held only on random weights.
    assert check["export_durations_equal"] and check["export_snr_db"] >= EXPORT_MIN_SNR_DB and check["export_pass"]
    assert (out / "checkpoint-00000002.pt").exists() and list((out / "samples" / "step-00000002").glob("*.wav"))


def test_snr_db():
    wave = np.sin(np.linspace(0, 100, 24000)).astype(np.float32)
    assert snr_db(wave, wave) == float("inf")
    assert abs(snr_db(wave, wave * 1.001) - 60.0) < 0.01


def losses(out):
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    return {r["step"]: r["loss"] for r in records if "loss" in r}


@pytest.mark.slow
def test_a_longer_resumed_run_is_the_same_as_an_unbroken_one(data, tmp_path):
    """Run to 3 steps and stop; resume with --steps 6; compare with an unbroken 6-step run."""
    plan = ["--log-every", "1", "--eval-every", "0", "--sample-every", "0"]
    unbroken = arguments(data, tmp_path / "unbroken", *plan)
    unbroken.steps = 6
    assert Trainer(unbroken, log=lambda _: None).run() == 0
    short = arguments(data, tmp_path / "staged", *plan)
    short.steps = 3
    assert Trainer(short, log=lambda _: None).run() == 0
    longer = arguments(data, tmp_path / "staged", *plan)
    longer.steps = 6
    resumed = Trainer(longer, log=lambda _: None)
    assert resumed.step == 3
    assert resumed.run() == 0
    expected, got = losses(tmp_path / "unbroken"), losses(tmp_path / "staged")
    assert [got[s] for s in (4, 5, 6)] == [expected[s] for s in (4, 5, 6)]


def test_milestones_are_kept(data, tmp_path):
    out = tmp_path / "run"
    args = arguments(
        data,
        out,
        "--log-every",
        "1",
        "--eval-every",
        "0",
        "--sample-every",
        "0",
        "--milestone-every",
        "2",
        "--keep",
        "1",
    )
    args.steps = 4
    assert Trainer(args, log=lambda _: None).run() == 0
    # Step 1 is the start of the adversarial phase; 2 and 4 are milestones.
    assert sorted(p.name for p in out.glob("milestone-*.pt")) == [
        "milestone-00000001.pt",
        "milestone-00000002.pt",
        "milestone-00000004.pt",
    ]
    assert [p.name for p in out.glob("checkpoint-*.pt")] == ["checkpoint-00000004.pt"]


def test_duration_loss_targets_speed_one(data, tmp_path):
    from aula_voice.pretrain import masked_mean

    trainer = Trainer(arguments(data, tmp_path / "run"), log=lambda _: None)
    clips = trainer.train_set
    assert [r["speed"] for r in clips.rows] == [1.0, 0.9, 1.0, 1.0, 1.0]  # clip 0 is validation
    batch = collate([clips[0], clips[1]])
    assert batch["speeds"].tolist() == pytest.approx([1.0, 0.9])
    system = trainer.system
    system.eval()
    with torch.no_grad():
        _, terms, _ = system.objective(batch, 1.0)
        m = system.model
        hidden, mask = m.encode(batch["tokens"], batch["token_lengths"], batch["speakers"])
        output = m.duration(hidden, mask)[..., 0].float()
    target = torch.log1p(batch["durations"].float() * torch.tensor([[1.0], [0.9]]))
    assert terms["duration"].item() == pytest.approx(masked_mean((output - target).square(), mask).item(), rel=1e-5)
    wrong = torch.log1p(batch["durations"].float())
    assert terms["duration"].item() != pytest.approx(masked_mean((output - wrong).square(), mask).item(), rel=1e-5)


def test_latest_is_written_over_and_resumes_when_newest(data, tmp_path):
    out = tmp_path / "run"
    plan = ["--log-every", "1", "--eval-every", "0", "--sample-every", "0", "--latest-every", "2"]
    args = arguments(data, out, *plan)
    args.steps = 5
    trainer = Trainer(args, log=lambda _: None)
    assert trainer.run() == 0
    assert (out / "latest.pt").exists() and not list(out.glob("*.tmp"))
    assert torch.load(out / "latest.pt", weights_only=True)["step"] == 4
    # A newer latest.pt than the numbered checkpoints wins; an older one does not.
    for path in out.glob("checkpoint-*.pt"):
        path.unlink()
    assert Trainer(arguments(data, out, *plan), log=lambda _: None).resumed_from == "latest.pt"
    trainer = Trainer(arguments(data, out, *plan), log=lambda _: None)
    trainer.step = 5
    trainer.save()
    assert Trainer(arguments(data, out, *plan), log=lambda _: None).resumed_from == "checkpoint-00000005.pt"


def test_the_head_gets_the_labels(data, tmp_path):
    """With no teacher forcing, the acoustic stack gets the model's own prosody, but the head still gets the
    labels: the audio target follows them."""
    trainer = Trainer(arguments(data, tmp_path / "run"), log=lambda _: None)
    batch = collate([trainer.train_set[0], trainer.train_set[1]])
    system = trainer.system
    system.eval()
    seen = []
    head = system.model.head
    original = head.forward
    head.forward = lambda hidden, condition, mask=None: (seen.append(condition), original(hidden, condition, mask))[1]
    with torch.no_grad():
        system.objective(batch, 0.0)
    condition = seen[0].float()
    labels = batch["prosody"].float()[:, : condition.shape[1]]
    assert torch.equal(condition, labels)


def test_pitch_edge_frames_weigh_the_pitch_at_voicing_changes(data, tmp_path):
    """With --pitch-edge-frames, a pitch error next to a voicing change counts fully (issue #117)."""
    losses = {}
    for edge in (0, 3):
        trainer = Trainer(arguments(data, tmp_path / f"run{edge}", "--pitch-edge-frames", str(edge)), log=lambda _: None)
        batch = collate([trainer.train_set[0], trainer.train_set[1]])
        batch["pitch_trusted"] = torch.zeros_like(batch["pitch_trusted"])   # all interpolated: weight 0.1 without edges
        trainer.system.eval()
        with torch.no_grad():
            _, terms, _ = trainer.system.objective(batch, 1.0)
        losses[edge] = terms["pitch"].item()
    voicing = collate([trainer.train_set[0], trainer.train_set[1]])["prosody"][..., 1]
    assert (voicing[:, 1:] != voicing[:, :-1]).any()   # the fake clips have voicing changes
    assert losses[3] != pytest.approx(losses[0])


def test_stored_condition_goes_to_the_head(data, tmp_path):
    """With --stored-condition, the head gets the set's condition.npy (issue #120), in every step."""
    shard = data / "shards" / "00000"
    frames = len(np.load(shard / "prosody.npy"))
    stored = np.stack((np.full(frames, 0.25), np.ones(frames), np.full(frames, -0.5)), -1).astype(np.float32)
    np.save(shard / "condition.npy", stored)
    trainer = Trainer(arguments(data, tmp_path / "run", "--stored-condition"), log=lambda _: None)
    batch = collate([trainer.train_set[0], trainer.train_set[1]])
    system = trainer.system
    system.eval()
    seen = []
    original = system.model.head.forward
    system.model.head.forward = lambda hidden, condition, mask=None: (seen.append(condition), original(hidden, condition, mask))[1]
    with torch.no_grad():
        system.objective(batch, 1.0)   # also in a teacher-forced step
    condition, lengths = seen[0].float(), batch["frame_lengths"]
    for row, n in enumerate(lengths.tolist()):
        assert torch.equal(condition[row, :n], torch.tensor(stored[0]).expand(n, 3))


def test_freeze_predictors_trains_only_the_sound(data, tmp_path):
    """With --freeze-predictors, a step changes the acoustic stack and the head, not the encoder or the predictors."""
    trainer = Trainer(arguments(data, tmp_path / "run", "--freeze-predictors"), log=lambda _: None)
    model = trainer.system.model
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    trainer.run()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    frozen = ("tokens.", "voices.", "encoder.", "duration.", "frame_voices.", "frame_position.", "prosody_stack.",
              "prosody_head.")
    assert not {n for n in changed if n.startswith(frozen)}
    assert any(n.startswith("acoustic_stack.") for n in changed) and any(n.startswith("head.") for n in changed)


def test_short_windows_add_their_terms_and_a_critic(data, tmp_path):
    """With --short-windows (arm 38), the loss has the short STFT and phase terms, with the weight of one
    resolution of their kind each, and a fourth spectrogram critic. Without it the recipe is as before."""
    plain = Trainer(arguments(data, tmp_path / "plain", "--phase-loss", "2.0"), log=lambda _: None)
    short = Trainer(arguments(data, tmp_path / "short", "--phase-loss", "2.0", "--short-windows"), log=lambda _: None)
    assert "short_windows" not in plain.recipe and short.recipe["short_windows"] is True
    assert len(short.critics.networks) == len(plain.critics.networks) + 1
    short.system.load_state_dict(plain.system.state_dict(), strict=False)
    batch = collate([plain.train_set[0], plain.train_set[1]])
    losses = {}
    for name, trainer in (("plain", plain), ("short", short)):
        trainer.system.eval()
        torch.manual_seed(0)
        with torch.no_grad():
            losses[name], terms, _ = trainer.system.objective(batch, 1.0)
    assert "stft_short" not in plain.system.objective(batch, 1.0)[1]
    added = 2.0 * terms["stft_short"] * 2 / 3 + 2.0 * terms["phase_short"] / 2
    assert losses["short"].item() == pytest.approx(losses["plain"].item() + added.item(), rel=1e-5)
    metrics = short.train_step()
    metrics = short.train_step()   # the adversarial phase, with the short critic
    assert "discriminator" in metrics and np.isfinite(metrics["loss"])
