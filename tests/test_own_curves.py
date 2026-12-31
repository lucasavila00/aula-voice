"""The training on the curves that the voice itself gives: aula_voice.holes, aula_voice.own_curves, aula_voice.learn_curves, and train --own-curves."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from test_flow import exact_data
from test_levels import VOICE, voice
from test_sound_part import random_bigvgan
from test_pretrain import arguments

from aula_voice import bigvgan_critics, critics, holes, learn_curves, own_curves, to_48k
from aula_voice.config import FLOW, Config
from aula_voice.learn_reading import join
from aula_voice.levels import high_levels
from aula_voice.pretrain import Trainer

HEAD = ("--head", "convnext-src", "--pitch-labels", "exact", "--source-phase", "seeded", "--source-aperiodic", "--harmonic-limit", "0.0521",
        "--source-fade", "1", "--head-fft", "1200", "--unvoiced-noise", "4000", "--breath-noise", "--high-levels", "--pops")
SOUND = {"acoustic_stack", "head"}


def data_48k(path):
    """The small set of the other tests at 48 kHz: each sample twice."""
    data = exact_data(path)
    shard, manifest = data / "shards/00000", json.loads((data / "manifest.json").read_text())
    np.save(shard / "audio.npy", np.load(shard / "audio.npy").repeat(2))
    rows = [json.loads(line) for line in (shard / "rows.jsonl").read_text().splitlines()]
    for row in rows:
        row["audio"] = [2 * n for n in row["audio"]]
    (shard / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest["settings"]["audio"] = {**manifest["settings"]["audio"], "sample_rate": 48000, "hop": 600, "n_fft": 2400}
    (data / "manifest.json").write_text(json.dumps(manifest))
    return data, rows


@pytest.fixture
def made(tmp_path, monkeypatch):
    """(the set, the voice with the text part of its own, the sound part's voice, the folder of the text states)"""
    monkeypatch.setattr(critics, "load", critics.Critics)
    monkeypatch.setattr(bigvgan_critics, "load", random_bigvgan)
    monkeypatch.setattr(own_curves, "SHORTEST", 1)
    data, rows = data_48k(tmp_path / "data")
    old = voice(dataclasses.replace(VOICE, high_levels=True, pops=True, durations=FLOW))
    config, weights = to_48k.convert(old.config, old.state_dict())
    torch.save({"format": 1, "config": config.to_dict(), "model": weights}, tmp_path / "sound.pt")
    both = dataclasses.replace(config, reading_encoder=True, text_states=6)
    reader = {**join(weights, weights), "text_states.weight": torch.zeros(config.channels, 6)}
    torch.save({"format": 1, "config": both.to_dict(), "model": reader}, tmp_path / "voice.pt")
    (tmp_path / "states").mkdir()
    torch.save({row["id"]: torch.randn(row["tokens"][1] - row["tokens"][0], 6) for row in rows}, tmp_path / "states/train.pt")
    return data, tmp_path / "voice.pt", tmp_path / "sound.pt", tmp_path / "states"


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(value, b[name]) for name, value in a.items())


def changed(a, b):
    return {name.split(".")[0] for name, value in a.items() if not torch.equal(value, b[name])}


def test_the_depth_does_not_hear_the_loudness_and_the_power_does_not_hear_the_holes():
    torch.manual_seed(1)
    wave = 0.1 * torch.randn(1, 48000)
    voiced = torch.ones(1, 48000)
    depth = holes.Depth(48000)
    goal = -holes.DEEPER / holes.DECIBELS
    for view in depth.apart(3 * wave, wave, voiced):
        assert torch.allclose(view, torch.full_like(view, goal), atol=1e-4)
    assert all((view < goal - 0.5).all() for view in depth.apart(torch.zeros(1, 48000), wave, voiced))   # silence has no holes
    power, on = holes.frame_power(wave, 80, 48000), torch.ones(1, 80)
    assert holes.near_power(power, power, on) == 0 and holes.near_power(2 * power, power, on) == pytest.approx(np.log(2), abs=1e-2)
    # The levels that the voice gives ask for the power that the sound has.
    asked = holes.asked_power(high_levels(wave, on, 48000), 48000)
    assert torch.allclose(asked, power[..., 5:], rtol=1e-2)


def test_the_pull_of_the_level_goes_down_when_the_voice_is_too_loud():
    goals = holes.Goals(48000, 1e-4, critics.BETAS, "cpu")
    for part, name in ((2.0, "loud"), (0.5, "quiet")):
        power = torch.full((20,), part, requires_grad=True)
        goals.level(power, torch.ones(20), {}, name).backward()
        assert (power.grad.sign() == (1 if part > 1 else -1)).all()


def test_the_sound_part_trains_on_the_curves_that_the_voice_gives(made, tmp_path):
    data, voice_, sound, states = made
    own = tmp_path / "own.pt"
    own_curves.main(["--voice", str(voice_), "--data", str(data), "--text-states", str(states), "--out", str(own), "--clips", "4", "--jobs", "1"])
    curves = torch.load(own, weights_only=True)
    assert len(curves) == 4 and all(value.shape[1] == 46 and torch.isfinite(value).all() for value in curves.values())
    flags = (*HEAD, "--sound-part", "--critic-weights", "0.5", "0.1", "--crop-samples", "9600", "--crops", "1", "--gan-start", "0", "--own-curves", str(own))
    args = arguments(data, tmp_path / "run", *flags, "--init-from", str(sound))
    trainer = Trainer(args, log=lambda _: None)
    before = {k: v.clone() for k, v in trainer.system.model.state_dict().items()}
    trainer.train_step()
    trainer.train_step()   # the mean starts at the weights after the first step
    trainer.save(keep_copy=True)
    metrics = trainer.train_step()
    assert all(np.isfinite(value) for value in metrics.values()) and metrics["own_hole_critic"] > 0
    after = trainer.system.model.state_dict()
    assert changed(after, before) == SOUND == {name.split(".")[0] for name in trainer.mean}

    # A milestone has the running mean, and so has a run that starts from a checkpoint. The same command resumes.
    milestone = torch.load(tmp_path / "run/milestone-00000002.pt", weights_only=True)["model"]
    again = Trainer(args, log=lambda _: None)
    assert again.step == 2 and same({k: milestone[k] for k in again.mean}, again.mean) and not same(milestone, again.system.model.state_dict())
    again.train_step()
    assert same(again.system.model.state_dict(), after) and same(again.mean, trainer.mean) and same(again.first.state_dict(), before)
    checkpoint = tmp_path / "run/checkpoint-00000002.pt"
    more = Trainer(arguments(data, tmp_path / "more", *flags, "--init-from", str(checkpoint), "--init-critics"), log=lambda _: None)
    assert same(more.system.model.state_dict(), milestone) and more.goals.warm == 1 and trainer.goals.warm == holes.WARM

    with pytest.raises(ValueError, match="needs --high-levels and --critic-weights"):
        Trainer(arguments(data, tmp_path / "bad", *(f for f in flags if f != "--high-levels"), "--init-from", str(sound)), log=lambda _: None)


def test_the_network_of_the_pitch_learns_from_the_curves_that_it_gives(made, tmp_path, monkeypatch):
    data, voice_, _, states = made
    monkeypatch.setattr(learn_curves, "CRITIC_FIRST", 1)
    monkeypatch.setattr(learn_curves, "CRITIC_RAMP", 1)
    flags = ["--data", str(data), "--init-from", str(voice_), "--text-states", str(states), "--device", "cpu", "--steps", "4", "--log-every", "1",
             "--save-every", "2", "--batch-frames", "300", "--learning-rate", "0.05"]
    kept, save = [], learn_curves.atomic_save
    monkeypatch.setattr(learn_curves, "atomic_save", lambda value, path: (save(value, path), kept.append(path.read_bytes())))
    learn_curves.main([*flags, "--out", str(tmp_path / "whole")])
    whole = torch.load(tmp_path / "whole/latest.pt", weights_only=True)
    before = torch.load(voice_, weights_only=True)
    assert whole["step"] == 4 and changed(whole["model"], before["model"]) == {"prosody_flow"}
    assert Config.from_dict(whole["config"]) == Config.from_dict(before["config"])
    lines = [json.loads(line) for line in (tmp_path / "whole/metrics.jsonl").read_text().splitlines()]
    assert lines[0]["keep"] == lines[1]["keep"] == 0 < lines[3]["keep"]   # the first network, then its own curves
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut/latest.pt").write_bytes(kept[0])   # after step 2
    learn_curves.main([*flags, "--out", str(tmp_path / "cut")])
    assert same(torch.load(tmp_path / "cut/latest.pt", weights_only=True)["model"], whole["model"])
