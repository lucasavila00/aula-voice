"""A voice that samples learns its own average (aula_voice.learn_average)."""

import dataclasses
import json

import pytest
import torch
from test_breath_noise import BREATH

from aula_voice import learn_average
from aula_voice.config import FLOW
from aula_voice.flow import CURVES
from aula_voice.model import Student

VOICE = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW, durations=FLOW, reading_encoder=True, high_levels=True)
TOKENS = ([0, 50, 156, 16, 62, 0], [0, 47, 16, 57, 158, 61, 4, 0], [0, 46, 102, 54, 0])


def items():
    return [{"text": str(i), "tokens": torch.tensor(row), "known": (torch.zeros(1, 1), torch.zeros(len(row), dtype=torch.long))} for i, row in enumerate(TOKENS)]


def test_whole_frames_keep_the_length_of_the_sentence():
    assert learn_average.whole(torch.tensor([[1.4, 2.4, 3.4, 2.8]])).tolist() == [[1, 3, 3, 3]]
    assert learn_average.whole(torch.tensor([[0.2, 5.0]])).tolist()[0][0] == 1


def test_a_voice_learns_to_say_a_text_in_one_way(tmp_path, monkeypatch):
    torch.manual_seed(3)
    voice = Student(VOICE)
    for flow in (voice.duration_flow, voice.prosody_flow):   # answers that move with the noise
        torch.nn.init.normal_(flow.out.weight, std=0.05)
        flow.scale.fill_(0.5)
    voice.duration_flow.mean.fill_(1.5)
    voice.prosody_flow.mean[1] = 1   # voiced
    torch.save({"config": VOICE.to_dict(), "model": voice.state_dict(), "step": 7}, tmp_path / "voice.pt")
    monkeypatch.setattr(learn_average, "sentences", lambda *_: [str(i) for i in range(len(TOKENS))])
    monkeypatch.setattr(learn_average, "read", lambda texts, *_: [item for item in items() if item["text"] in texts])
    monkeypatch.setattr(learn_average, "HELD", 1)
    line = ["--voice", str(tmp_path / "voice.pt"), "--g2p", "-", "--text-model", "-", "-", "--texts", "-", "--out", str(tmp_path / "run"), "--device", "cpu",
            "--steps", "60", "--warmup", "5", "--eval-every", "30", "--learning-rate", "2e-3", "--samples", "8"]
    learn_average.main(line)
    start, *_, end = map(json.loads, (tmp_path / "run/metrics.jsonl").read_text().splitlines())
    assert end["pitch_spread_semitones"] < start["pitch_spread_semitones"] / 2 and end["step"] == 60
    saved = torch.load(tmp_path / "run/latest.pt", weights_only=True)
    changed = {name.partition(".")[0] for name, value in saved["model"].items() if not torch.equal(value, voice.state_dict()[name])}
    assert changed == {"duration_flow", "prosody_flow"}
    learn_average.main(line)   # a finished run stays as it is
    with pytest.raises(SystemExit, match="other settings"):
        learn_average.main([*line, "--seed", "2"])


def test_the_first_network_gives_the_levels_for_the_held_curves():
    torch.manual_seed(1)
    flow = Student(VOICE).prosody_flow
    torch.nn.init.normal_(flow.out.weight, std=0.1)
    target, states, mask = torch.randn(1, 5, CURVES), torch.randn(1, 5, VOICE.channels), torch.ones(1, 5, dtype=torch.bool)
    noise = torch.randn(1, 5, len(flow.mean))
    seen = learn_average.held_walk(flow, noise, states, mask, target)
    assert torch.equal(seen[-1][1][..., :CURVES], target) and torch.equal(seen[0][0], noise)
    x, _ = seen[3]
    time = learn_average.grid(learn_average.STEPS)[3]
    assert torch.allclose(x[..., :CURVES], time * target + (1 - time) * noise[..., :CURVES], atol=1e-5)
    assert not torch.allclose(seen[-1][1][..., CURVES:], noise[..., CURVES:])


def test_the_choice_takes_the_steady_takes_and_then_the_lively_ones():
    def sentence(text, level):   # 8 takes: their levels go up by 0.5 semitones, and the odd ones have wide moves
        time = torch.arange(400)
        pitch = torch.stack([level + 0.5 * (k - 4) + (3 if k % 2 else 1) * (1 - 2 * (time % 2)) for k in range(8)]) / learn_average.SEMITONES
        return {"text": text, "takes": torch.stack((pitch, torch.ones(8, 400), torch.zeros(8, 400)), dim=-1).half()}

    def made(choice):
        rows = [sentence("The one is here.", 0), sentence("The two is here.", 0), sentence("The low is here.", -1), sentence("Is it a question?", 4)]
        learn_average.choose(rows, choice)
        return rows

    level = lambda row: float(row["curves"][:, 0].float().mean() * learn_average.SEMITONES)   # noqa: E731
    plain, steady, lively = map(made, ("all", "steady", "lively"))
    assert level(plain[0]) - level(plain[2]) == pytest.approx(1, abs=0.05)
    assert abs(level(steady[0]) - level(steady[2])) < 0.3
    assert level(steady[3]) - level(steady[0]) > 3.5   # each kind has its own level
    wide = lambda row: float(row["curves"][:300, 0].float().std() * learn_average.SEMITONES)   # noqa: E731
    assert wide(lively[0]) == pytest.approx(3, abs=0.05) and wide(steady[0]) < 2.5
