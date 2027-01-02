"""The alignment: a voice that samples learns its own lively takes, at one level (aula_voice.align)."""

import dataclasses
import json

import pytest
import torch
from test_breath_noise import BREATH

from aula_voice import align
from aula_voice.config import FLOW
from aula_voice.flow import CURVES
from aula_voice.model import Student
from aula_voice.text import tokenize

VOICE = dataclasses.replace(BREATH, voiced_vowels=False, prosody=FLOW, durations=FLOW, reading_encoder=True, high_levels=True)
TOKENS = ([0, 50, 156, 16, 62, 0], [0, 47, 16, 57, 158, 61, 4, 0], [0, 46, 102, 54, 0])


def items():
    return [{"text": str(i), "tokens": torch.tensor(row), "known": (torch.zeros(1, 1), torch.zeros(len(row), dtype=torch.long))} for i, row in enumerate(TOKENS)]


def small_voice(tmp_path, monkeypatch):
    torch.manual_seed(3)
    voice = Student(VOICE)
    for flow in (voice.duration_flow, voice.prosody_flow):   # answers that move with the noise
        torch.nn.init.normal_(flow.out.weight, std=0.05)
        flow.scale.fill_(0.5)
    voice.duration_flow.mean.fill_(1.5)
    voice.prosody_flow.mean[1] = 1   # voiced
    torch.save({"config": VOICE.to_dict(), "model": voice.state_dict(), "step": 7}, tmp_path / "voice.pt")
    monkeypatch.setattr(align, "sentences", lambda *_: [str(i) for i in range(len(TOKENS))])
    monkeypatch.setattr(align, "read", lambda texts, *_: [item for item in items() if item["text"] in texts])
    monkeypatch.setattr(align, "HELD", 1)
    return voice


def test_whole_frames_keep_the_length_of_the_sentence():
    assert align.whole(torch.tensor([[1.4, 2.4, 3.4, 2.8]])).tolist() == [[1, 3, 3, 3]]
    assert align.whole(torch.tensor([[0.2, 5.0]])).tolist()[0][0] == 1


def test_a_voice_learns_to_say_a_text_in_one_way(tmp_path, monkeypatch):
    voice = small_voice(tmp_path, monkeypatch)
    line = ["--voice", str(tmp_path / "voice.pt"), "--g2p", "-", "--text-model", "-", "-", "--texts", "-", "--out", str(tmp_path / "run"), "--device", "cpu",
            "--steps", "60", "--warmup", "5", "--eval-every", "30", "--learning-rate", "2e-3", "--samples", "8", "--level", "0"]
    align.main(line)
    start, *_, end = map(json.loads, (tmp_path / "run/metrics.jsonl").read_text().splitlines())
    assert end["pitch_spread_semitones"] < start["pitch_spread_semitones"] / 2 and end["step"] == 60
    saved = torch.load(tmp_path / "run/latest.pt", weights_only=True)
    changed = {name.partition(".")[0] for name, value in saved["model"].items() if not torch.equal(value, voice.state_dict()[name])}
    assert changed == {"duration_flow", "prosody_flow"}
    align.main(line)   # a finished run stays as it is
    with pytest.raises(SystemExit, match="other settings"):
        align.main([*line, "--level", "4"])


def test_the_first_network_gives_the_levels_for_the_held_curves():
    torch.manual_seed(1)
    flow = Student(VOICE).prosody_flow
    torch.nn.init.normal_(flow.out.weight, std=0.1)
    target, states, mask = torch.randn(1, 5, CURVES), torch.randn(1, 5, VOICE.channels), torch.ones(1, 5, dtype=torch.bool)
    noise = torch.randn(1, 5, len(flow.mean))
    seen = align.held_walk(flow, noise, states, mask, target)
    assert torch.equal(seen[-1][1][..., :CURVES], target) and torch.equal(seen[0][0], noise)
    x, _ = seen[3]
    time = align.grid(align.STEPS)[3]
    assert torch.allclose(x[..., :CURVES], time * target + (1 - time) * noise[..., :CURVES], atol=1e-5)
    assert not torch.allclose(seen[-1][1][..., CURVES:], noise[..., CURVES:])


def test_the_highs_keep_their_movement_and_get_the_level_of_their_text():
    torch.manual_seed(2)
    flow = Student(VOICE).prosody_flow
    torch.nn.init.normal_(flow.out.weight, std=0.1)
    voiced, states, mask = torch.ones(2, 200, dtype=torch.bool), torch.randn(2, 200, VOICE.channels), torch.ones(2, 200, dtype=torch.bool)
    target, noise = torch.randn(2, 200, CURVES), torch.randn(2, 200, len(flow.mean))
    wanted, rows = torch.randn(2, 2, len(flow.mean) - CURVES), []
    wanted = [wanted[0], torch.cat((wanted[1], wanted[0]))]   # the second text has two sentences
    for on, goal, places in zip(voiced, wanted, ([("a", 0, 200, 200)], [("a", 0, 90, 110), ("b", 110, 200, 200)])):
        mean, move = align.evener(on, places)
        rows.append({"bright": (goal, mean.T, move)})
    plain = align.held_walk(flow, noise, states, mask, target)
    seen = align.even_levels(flow, plain, rows)
    found, before = seen[-1][1][..., CURVES:], plain[-1][1][..., CURVES:]
    assert all(torch.allclose(row["bright"][1].T @ x, row["bright"][0], atol=1e-4) for row, x in zip(rows, found))
    assert torch.equal(seen[-1][1][..., :CURVES], target) and torch.equal(seen[0][0], noise)
    assert torch.allclose((found - before).diff(dim=1)[0, :100], torch.zeros(1), atol=1e-4)   # one number for all the frames of the start


def test_short_and_long_sentences_of_a_kind_have_one_level():
    rows = [("statement", 4, -7.0), ("statement", 10, -11.0), ("statement", 11, -11.0), ("statement", 30, -12.0), ("rising", 4, -9.0)]
    goal = align.levels([(kind, words, torch.tensor([[level], [level - 4]])) for kind, words, level in rows])
    assert {kind: level.flatten().tolist() for kind, level in goal.items()} == {"statement": [-11, -15], "rising": [-9, -13]}


def test_the_level_is_that_of_the_start_and_of_the_end():
    def take(end):   # 80 frames, and the last 40 are `end` semitones higher
        pitch = torch.cat((torch.zeros(40), torch.full((40,), float(end)))) / align.SEMITONES
        return torch.stack((pitch, torch.ones(80), torch.zeros(80)), dim=-1)[None]

    for text, end, kind in (("It falls.", -6, "statement"), ("Does it fall?", -6, "falling"), ("Does it rise?", 6, "rising")):
        name, level, wide = align.measures(take(end), text)
        assert name == kind and level.flatten().tolist() == pytest.approx([0, end], abs=0.01) and wide.item() == pytest.approx(0, abs=0.01)


def test_even_gives_the_exact_levels_with_a_smooth_move():
    torch.manual_seed(5)
    voiced = torch.rand(300) > 0.2
    voiced[140:160] = False
    places, x = [("a", 0, 140, 160), ("b", 160, 300, 300)], torch.randn(300, 2)
    way, goal = align.evener(voiced, places), torch.tensor([[1.0, 2], [-3, 0], [1, 2], [-3, 0]])
    y = align.even(x, way, goal)
    assert torch.allclose(way[0] @ y, goal, atol=1e-4)
    assert (y - x).diff(dim=0).abs().max() < 0.4   # the largest move from one frame to the next, of a move of about 5
    goal[1] = torch.nan
    end = align.even(x, way, goal) - x
    assert torch.allclose(end[:140], end[:1].expand(140, 2), atol=1e-4)   # this end moves with its start
    held = align.even(x, way, torch.tensor([[1.0], [-3]]).repeat(2, 1), floor=torch.tensor(-3.5))
    assert held.min() >= -3.5


def test_each_sentence_of_a_paragraph_gets_its_own_level_and_the_move_changes_in_the_pause():
    def take(*levels):   # each sentence has 100 frames, and then a pause of 20
        pitch = torch.cat([torch.cat((level + (torch.arange(100) % 2 * 2.0 - 1), torch.zeros(20))) for level in levels]) / align.SEMITONES
        voiced = torch.cat([torch.cat((torch.ones(100), -torch.ones(20))) for _ in levels])
        return torch.stack((pitch, voiced, torch.zeros(len(pitch))), dim=-1)[None].expand(8, -1, -1).half()

    alone = {"text": "The one is here.", "tokens": torch.zeros(4, dtype=torch.long), "lengths": torch.full((4,), 30.0), "takes": take(-10)}
    lengths = torch.tensor([10.0, 90.0, 20.0, 100.0, 20.0, 0.0 + 1])
    both = {"text": "It is low. It is high.", "tokens": torch.zeros(6, dtype=torch.long), "lengths": lengths, "takes": torch.cat((take(-13, -8), take(-13, -8)[:, -1:]), dim=1),
            "sentences": [("It is low.", 1, 2), ("It is high.", 3, 4)]}
    assert align.pieces(both) == [("It is low.", 0, 100, 120), ("It is high.", 120, 241, 241)]
    goals = align.goals_from([alone, both])
    assert all(align.choose(item, goals) for item in (alone, both))
    moved = (both["curves"][:, 0].float() - both["takes"][0, :, 0].float()) * align.SEMITONES
    assert moved[:100].tolist() == pytest.approx([3] * 100, abs=0.06) and moved[120:].tolist() == pytest.approx([-2] * 121, abs=0.06)
    assert (moved[100:121].diff() < 0).all()


def test_the_target_is_the_liveliest_take_at_one_higher_level_and_faster():
    def sentence(text, level):   # 8 takes: take 5 has the fastest moves, and take 6 faster ones with an extreme end
        time = torch.arange(400)
        size = torch.tensor([1, 1.2, 0.8, 1, 1.1, 3, 4, 0.9])
        pitch = level + 0.5 * (torch.arange(8) - 3.5)[:, None] + size[:, None] * (1 - 2 * (time % 2))
        pitch[6, 360:] += 12
        return {"text": text, "tokens": torch.zeros(4, dtype=torch.long), "lengths": torch.full((4,), 100.0), "takes": torch.stack((pitch / align.SEMITONES, torch.ones(8, 400), torch.zeros(8, 400)), dim=-1).half()}

    rows = [sentence("The one is here.", 0), sentence("The two is here.", 0.4), sentence("The low is here.", -1)]
    goals = align.goals_from(rows)
    assert all(align.choose(row, goals, pace=1.25) for row in rows)
    level = [float(row["curves"][:-40, 0].float().mean() * align.SEMITONES) for row in rows]
    assert level == pytest.approx([float(goals.pitch["statement"][0])] * 3, abs=0.03) and level[0] > 1
    assert all(len(row["curves"]) == 320 == int(align.whole(row["lengths"]).sum()) for row in rows)
    assert all(row["curves"][:-40, 0].float().std() * align.SEMITONES > 2.5 for row in rows)   # take 5, and no average


def test_the_error_of_the_level_sees_a_level_and_no_movement():
    way = align.evener(torch.ones(200, dtype=torch.bool), [("a", 0, 200, 200)])
    items = [{"bright": (None, way[0].T, way[1])}]
    move = (torch.arange(200) % 2 * 2.0 - 1)[None, :, None].repeat(align.PICKS, 1, 2)
    assert torch.allclose(align.level_error(move, items), torch.zeros(2), atol=1e-6)
    assert torch.allclose(align.level_error(move + 0.5, items), torch.full((2,), 0.25), atol=1e-4)


def test_the_teacher_gives_the_liveliest_recording_that_is_clear_and_has_no_stop_and_the_distance_of_the_end():
    tokens = torch.tensor([0, *tokenize("ðɪ ˈɒb."), 0])
    lengths = torch.tensor([10.0, 20, 40, 2, 2, 80, 20, 10, 16])

    def recording(size, stop=False, clear=True):   # the last 40 voiced frames are 8 semitones lower
        pitch = size * (1 - 2 * (torch.arange(200) % 2)) - 8 * (torch.arange(200) >= 160)
        curves = torch.stack((pitch / align.SEMITONES, torch.ones(200), torch.zeros(200)), dim=-1)
        curves[70:73, 1] = -1 if stop else 1
        return {"lengths": lengths, "curves": curves, "sound": torch.tensor([2.5, -22, -40 if clear else -45, 0.1])}

    own = [{"text": f"The {count} is here.", "tokens": torch.zeros(4, dtype=torch.long), "lengths": torch.full((4,), 100.0),
            "takes": torch.stack((torch.randn(4, 400) / align.SEMITONES, torch.ones(4, 400), torch.zeros(4, 400)), dim=-1)} for count in "ab"]
    names = [f"{number} the ob." for number in range(50)]
    known = {name: {"text": name, "tokens": tokens} for name in names}
    found, goals = align.taught(known, {name: [recording(1), recording(2), recording(3, stop=True), recording(4, clear=False)] for name in names}, align.goals_from(own), 1.0)
    start, end = goals.pitch["statement"].flatten().tolist()
    assert len(found) == 50 and end - start == pytest.approx(-8, abs=0.1)
    assert found[0]["curves"][40:60, 0].float().diff().abs().mean() * align.SEMITONES == pytest.approx(4, abs=0.1)   # the second one


def test_a_recording_that_is_slower_quieter_duller_or_less_clear_than_the_others_is_refused():
    middle = torch.tensor([2.0, -22, -40, 0.1])
    away = torch.tensor([[0, 0, 0, 0], [0.1, -0.9, -1.4, 0.09], [-1, 9, 9, -0.1], [0.13, 0, 0, 0], [0, -1.1, 0, 0], [0, 0, -1.6, 0], [0, 0, 0, 0.11]])
    sounds = middle + torch.cat((away, torch.zeros(8, 4)))
    assert align.usual(sounds)[:7].tolist() == [True, True, True, False, False, False, False]
    assert align.usual(sounds[:1]).tolist() == [True]


def test_the_best_step_has_the_nearest_melodies_of_the_steady_ones():
    rows = [{"step": step, "pitch_spread_semitones": spread, "melody_from_teacher": away} for step, spread, away in ((0, 0.2, 0.5), (1, 0.3, 0.1), (2, 0.24, 0.3), (3, 0.2, 0.4))]
    assert align.best_step(rows) == 2 and align.best_step(rows[:2]) == 1


def test_the_last_run_learns_from_the_recordings_and_keeps_the_lengths(tmp_path, monkeypatch):
    voice = small_voice(tmp_path, monkeypatch)
    (tmp_path / "labels").mkdir()
    some = []
    for name in "11112":   # four recordings for the check, and one to learn
        frames = 8 * len(TOKENS[int(name)])
        curves = torch.stack((torch.randn(frames), torch.ones(frames), torch.zeros(frames)), dim=-1)
        some.append({"text": name, "lengths": torch.full((len(TOKENS[int(name)]),), 8.0), "curves": curves, "sound": torch.zeros(4)})
    torch.save(some, tmp_path / "labels/00000.pt")
    align.main(["--voice", str(tmp_path / "voice.pt"), "--g2p", "-", "--text-model", "-", "-", "--texts", "-", "--out", str(tmp_path / "run"), "--device", "cpu",
                "--steps", "4", "--eval-every", "2", "--samples", "4", "--recordings", str(tmp_path / "labels")])
    start, *_, end = map(json.loads, (tmp_path / "run/metrics.jsonl").read_text().splitlines())
    assert start["sentences"] == 1 and "melody_from_teacher" in end and "lengths" not in end["loss"]
    saved = torch.load(tmp_path / "run/best.pt", weights_only=True)
    assert {name.partition(".")[0] for name, value in saved["model"].items() if not torch.equal(value, voice.state_dict()[name])} == {"prosody_flow"}
