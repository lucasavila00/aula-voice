"""The head learns what the rule of aula_voice.movement does (aula_voice.learn_rule)."""

import dataclasses
import json

import pytest
import torch
from test_breath_noise import BREATH
from test_pretrain import fake_data

from aula_voice.learn_rule import main
from aula_voice.model import Student


def records(run):
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("pitch", [{"tracker": "rmvpe", "labels": "exact"}, {"tracker": "kokoro"}])   # George, and the voices of Kokoro
def test_only_the_head_learns_the_rule_and_a_run_resumes(tmp_path, pitch):
    torch.manual_seed(1)
    config = dataclasses.replace(BREATH, breath_noise=False, voiced_vowels=False, eq={"gain": 1.4, "filters": []})
    before = Student(config).state_dict()
    system = {f"model.{name}": value for name, value in before.items()} | {"mel_head.bias": torch.ones(2)}
    torch.save({"format": 1, "config": config.to_dict(), "model": before, "system": system, "critics": {"a": torch.ones(1)}},
               tmp_path / "start.pt")
    data, run = fake_data(tmp_path / "data"), tmp_path / "run"
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["settings"]["pitch"] = pitch
    (data / "manifest.json").write_text(json.dumps(manifest))
    flags = ["--data", str(data), "--init-from", str(tmp_path / "start.pt"), "--rule", "8", "--out", str(run), "--device", "cpu",
             "--warmup", "1", "--eval-every", "12", "--save-every", "12", "--learning-rate", "1e-4"]
    main([*flags, "--steps", "12"])
    first, last = (r for r in records(run) if "validation_distance" in r)
    assert first["validation_distance"] == first["validation_distance_before"] > 0 and first["validation_learned"] == 0
    assert last["validation_learned"] > 0 and last["validation_same"] > 0
    after = torch.load(run / "milestone-00000012.pt", weights_only=True)
    assert after["config"] == dataclasses.replace(config, breath_noise=True).to_dict()
    assert {name.split(".")[0] for name, value in after["model"].items() if not torch.equal(value, before[name])} == {"head"}
    assert all(torch.equal(after["system"][f"model.{name}"], value) for name, value in after["model"].items())
    assert set(after["critics"]) == {"a"} and "mel_head.bias" in after["system"]
    main([*flags, "--steps", "12"])   # latest.pt is at the last step: nothing changes
    again = torch.load(run / "milestone-00000012.pt", weights_only=True)
    assert all(torch.equal(again["model"][name], value) for name, value in after["model"].items())
