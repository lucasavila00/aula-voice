"""The predictor that samples (aula_voice.flow), and its training (aula_voice.learn_flow)."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from test_breath_noise import BREATH
from test_train import fake_data

from aula_voice.config import FLOW, Config
from aula_voice.export import export, flow_noise_graph
from aula_voice.flow import DURATION_SEED, FLOW_SEED, PLAN_SEED, DurationFlow, ProsodyFlow, grid, noise, shift, text_key, token_means
from aula_voice.learn_flow import flow_loss, main, start
from aula_voice.lively import liveliness, scores
from aula_voice.model import Student, hash32
from aula_voice.text import VOCAB

VOICE = dataclasses.replace(BREATH, voiced_vowels=False)


def exact_data(path):
    """The folder of a small set with exact pitch labels."""
    data = fake_data(path)
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["settings"]["pitch"] = {"tracker": "rmvpe", "labels": "exact"}
    (data / "manifest.json").write_text(json.dumps(manifest))
    return data


def test_the_noise_is_normal_and_comes_from_the_text():
    assert torch.equal(noise(50, 7), noise(80, 7)[:50]) and not torch.equal(noise(50, 7), noise(50, 8))
    many = torch.cat([noise(6000, text_key([0, n, 5, 0])) for n in range(1, 9)]).numpy()
    assert abs(many.mean()) < 0.02 and abs(many.std() - 1) < 0.02 and np.abs(np.corrcoef(many.T) - np.eye(3)).max() < 0.03
    first, second = ((hash32(7 + i) + 0.5) / 2 ** 32 for i in (0, 1))
    assert float(noise(1, 7)[0, 0]) == pytest.approx(np.sqrt(-2 * np.log(first)) * np.cos(2 * np.pi * second), abs=1e-6)
    assert text_key([0, 9, 5, 0]) == (FLOW_SEED + hash32(0) + hash32(65536 + 9) + hash32(2 * 65536 + 5)) % 2 ** 32
    assert text_key([0, 9, 5, 0]) == text_key([0, 9, 5, 0, 0, 0])   # the padding of a batch
    assert len({text_key(t, s) for t in ([0, 9, 5, 0], [0, 5, 9, 0], [0, 9, 0]) for s in (0, 1)}) == 6


def test_few_steps_reach_the_end_of_a_known_flow():
    """A flow to a normal distribution (mean 1, standard deviation 0.5) has an exact answer: 1 + 0.5 * noise."""
    assert grid(8)[0] == 0 and grid(8)[-1] == 1 and (np.diff(grid(8)) > 0).all()
    flow = ProsodyFlow(VOICE)
    flow.forward = lambda x, states, time, mask: 1 + 0.25 * time[0] / (0.25 * time[0] ** 2 + (1 - time[0]) ** 2) * (x - time[0])
    flow.mean.zero_(), flow.scale.fill_(1)
    got = flow.sample(torch.zeros(1, 500, VOICE.channels), torch.ones(1, 500, dtype=torch.bool), [7])[0]
    assert (got[:, 0] - 1 - 0.5 * noise(500, 7)[:, 0]).abs().max() < 0.05   # plain steps at the same times: 0.28


def test_a_voice_that_samples_says_the_setting_and_gives_the_same_audio_on_every_run():
    torch.manual_seed(1)
    config = dataclasses.replace(VOICE, prosody=FLOW)
    assert Config.from_dict(config.to_dict()) == config and "prosody" not in VOICE.to_dict()
    model = Student(config).eval()
    torch.nn.init.normal_(model.prosody_flow.out.weight, std=0.1)
    assert not hasattr(model, "prosody_head")
    call = (torch.tensor([[0, 50, 60, 0]]), torch.tensor([4]), torch.tensor([0]))
    assert torch.equal(model.synthesize(*call)[0], model.synthesize(*call)[0])
    frames, mask = torch.randn(2, 40, config.channels), torch.arange(40)[None] < torch.tensor([[40], [25]])
    tokens = torch.tensor([[0, 50, 60, 70, 0], [0, 80, 0, 0, 0]])
    both = model.predict_prosody(frames * mask[..., None], mask, tokens)[1]
    alone = model.predict_prosody(frames[1:, :25], mask[1:, :25], tokens[1:, :3])[1]
    assert torch.allclose(both[1, :25], alone[0], atol=1e-4)   # the text beside it and the padding do not count
    assert not torch.allclose(both, model.predict_prosody(frames * mask[..., None], mask, tokens, seed=1)[1])


@pytest.mark.parametrize("plan", [False, True])
def test_the_graph_makes_the_noise_of_the_text_and_gives_the_audio_of_the_model(tmp_path, plan):
    onnxruntime = pytest.importorskip("onnxruntime")
    ids = [0, 50, 60, 70, 176, 0]
    given = flow_noise_graph(torch.tensor([ids]), torch.tensor(700))
    assert torch.equal(given[0], noise(700, text_key(ids)))
    given = flow_noise_graph(torch.tensor([ids]), 6, 1, DURATION_SEED)
    assert torch.equal(given[0], noise(6, text_key(ids, start=DURATION_SEED), 1))
    torch.manual_seed(1)
    model = Student(dataclasses.replace(VOICE, prosody=FLOW, durations=FLOW, plan=plan)).eval()
    torch.nn.init.normal_(model.prosody_flow.out.weight, std=0.1)
    torch.nn.init.normal_(model.duration_flow.out.weight, std=0.1)
    model.duration_flow.mean[0] = 2.0
    model.prosody_flow.mean[0] = -1.0   # not at the highest pitch: a constant 600 Hz is on a bin, and the phase of the other bins is rounding
    session = onnxruntime.InferenceSession(str(export(model, tmp_path / "voice.onnx")), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["input_ids", "voice", "speed"]
    for speed in (1.0, 0.7):
        audio, durations = session.run(None, {"input_ids": np.array([ids]), "voice": np.array([0]), "speed": np.array([speed], dtype=np.float32)})
        wave, _, wanted = model.synthesize(torch.tensor([ids]), torch.tensor([len(ids)]), torch.tensor([0]), speed)
        assert np.array_equal(durations, wanted.numpy()) and len(set(durations[0].tolist())) > 1
        error = audio[0] - wave[0].numpy()
        assert 10 * np.log10(np.square(wave[0].numpy()).sum() / np.square(error).sum()) > 40


def test_the_network_learns_a_contour_and_samples_it():
    torch.manual_seed(1)
    flow = ProsodyFlow(dataclasses.replace(VOICE, dropout=0.0))
    place = torch.linspace(0, 1, 60)
    contour = torch.stack((torch.sin(6 * place), (place > 0.4).float(), place - 0.5), dim=-1)[None]
    states, mask = torch.randn(1, 60, VOICE.channels).expand(8, -1, -1), torch.ones(8, 60, dtype=torch.bool)
    optimizer = torch.optim.Adam(flow.parameters(), lr=2e-3)
    for _ in range(150):
        loss = flow_loss(flow, states, contour.expand(8, -1, -1), mask, shift(torch.rand(8)), torch.randn(8, 60, 3)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        got = flow.sample(states[:1], mask[:1], [7])
    assert (got[..., 0] - contour[..., 0]).abs().mean() < 0.1 and torch.equal(got[..., 1] > 0, contour[..., 1] > 0.5)


def test_only_the_new_network_trains_and_a_run_resumes(tmp_path):
    torch.manual_seed(1)
    before = Student(VOICE).state_dict()
    torch.save({"format": 1, "config": VOICE.to_dict(), "model": before}, tmp_path / "start.pt")
    data = exact_data(tmp_path / "data")
    flags = ["--data", str(data), "--init-from", str(tmp_path / "start.pt"), "--device", "cpu", "--warmup", "1", "--steps", "20",
             "--eval-every", "10", "--save-every", "10", "--milestone-every", "10", "--batch-frames", "2000", "--learning-rate", "1e-3"]
    main([*flags, "--out", str(tmp_path / "whole")])
    whole = torch.load(tmp_path / "whole/milestone-00000020.pt", weights_only=True)
    assert whole["config"]["prosody"] == FLOW
    kept = {name: value for name, value in whole["model"].items() if not name.startswith("prosody_flow.")}
    assert kept.keys() == {name for name in before if not name.startswith("prosody_head.")}
    assert all(torch.equal(value, before[name]) for name, value in kept.items())
    (tmp_path / "cut").mkdir()
    (tmp_path / "whole/milestone-00000010.pt").rename(tmp_path / "cut/latest.pt")   # a run that stopped at step 10
    main([*flags, "--out", str(tmp_path / "cut")])
    again = torch.load(tmp_path / "cut/milestone-00000020.pt", weights_only=True)
    assert all(torch.equal(again["model"][name], value) for name, value in whole["model"].items())


def test_a_voice_that_samples_the_lengths_trains_and_speaks(tmp_path):
    torch.manual_seed(1)
    torch.save({"format": 1, "config": VOICE.to_dict(), "model": Student(VOICE).state_dict()}, tmp_path / "start.pt")
    main(["--what", "durations", "--data", str(exact_data(tmp_path / "data")), "--init-from", str(tmp_path / "start.pt"), "--device", "cpu",
          "--warmup", "1", "--steps", "3", "--eval-every", "1", "--batch-frames", "500", "--out", str(tmp_path / "run")])
    best = torch.load(tmp_path / "run/best.pt", weights_only=True)
    assert best["config"]["durations"] == FLOW and "durations" not in VOICE.to_dict()
    model = Student(Config.from_dict(best["config"])).eval()
    model.load_state_dict(best["model"])
    model.duration_flow.scale.fill_(0.5)   # all the tokens of the set have the same length, so the network gives only that
    torch.nn.init.normal_(model.duration_flow.out.weight)
    tokens, lengths, speakers = torch.tensor([[0, 50, 60, 70, 0], [0, 80, 0, 0, 0]]), torch.tensor([5, 3]), torch.zeros(2, dtype=torch.long)
    hidden, mask = model.encode(tokens, lengths, speakers)
    mask[1, 3:] = False
    frames = model.predict_durations(hidden, mask, 1.0, tokens)
    assert (frames[mask] >= 1).all() and (frames[~mask] == 0).all()
    assert torch.equal(frames, model.predict_durations(hidden, mask, 1.0, tokens))
    assert not torch.equal(frames, model.predict_durations(hidden, mask, 1.0, tokens, seed=1))
    assert model.predict_durations(hidden, mask, 0.5, tokens).sum() > frames.sum()


def test_a_voice_learns_to_read_as_lively_as_a_number_says(tmp_path):
    word, space = 50, VOCAB[" "]
    tokens, durations = torch.tensor([0, *[word, space] * 5, 0]), torch.tensor([2, *[8, 1] * 5, 2])
    level = torch.tensor([0.0, 0.2, 0.0, 0.2, 0.1])
    pitch = torch.cat((torch.zeros(2), *[torch.cat((x.expand(8), torch.zeros(1))) for x in level], torch.zeros(2)))
    assert liveliness(tokens, durations, pitch, torch.ones(49)) == pytest.approx(float(level.std(correction=0)) * 12 / np.log(2), rel=1e-4)
    assert liveliness(tokens[:8], durations[:8], pitch, torch.ones(49)) is None
    assert scores([1.0, None, 3.0])[0].tolist() == pytest.approx([-0.7071, 0, 0.7071], abs=1e-3)

    torch.manual_seed(1)
    config = dataclasses.replace(VOICE, prosody=FLOW)
    model = Student(config).eval()
    torch.nn.init.normal_(model.prosody_flow.out.weight, std=0.1)
    torch.save({"format": 1, "config": config.to_dict(), "model": model.state_dict()}, tmp_path / "start.pt")
    wide, _ = start(tmp_path / "start.pt", lively=1.5)
    call = (torch.tensor([[0, 50, 60, 0]]), torch.tensor([4]), torch.tensor([0]))
    assert torch.allclose(wide.synthesize(*call)[0], model.synthesize(*call)[0], atol=5e-3)   # the new weights start at 0; only the rounding differs
    main(["--lively", "--data", str(exact_data(tmp_path / "data")), "--init-from", str(tmp_path / "start.pt"), "--device", "cpu",
          "--warmup", "1", "--steps", "3", "--eval-every", "1", "--batch-frames", "500", "--out", str(tmp_path / "run")])
    assert torch.load(tmp_path / "run/best.pt", weights_only=True)["config"]["lively"] == 0


def test_the_plan_of_a_recording_is_the_mean_of_each_token():
    curves, durations = torch.randn(2, 9, 2), torch.tensor([[2, 3, 4], [5, 1, 0]])
    got = token_means(curves, durations)
    assert torch.allclose(got[0], torch.stack([part.mean(0) for part in curves[0].split([2, 3, 4])]), atol=1e-6)
    assert torch.allclose(got[1, :2], torch.stack((curves[1, :5].mean(0), curves[1, 5])), atol=1e-6) and not got[1, 2].any()


def test_a_voice_learns_one_plan_for_the_lengths_the_pitch_and_the_energy(tmp_path):
    torch.manual_seed(1)
    config = dataclasses.replace(VOICE, prosody=FLOW, durations=FLOW)
    with pytest.raises(ValueError, match="plan"):
        dataclasses.replace(VOICE, prosody=FLOW, plan=True)
    model = Student(config).eval()
    for flow in (model.prosody_flow, model.duration_flow):
        torch.nn.init.normal_(flow.out.weight, std=0.1)
    model.prosody_flow.mean.copy_(torch.tensor([-0.5, 0.5, 0.2]))
    torch.save({"format": 1, "config": config.to_dict(), "model": model.state_dict()}, tmp_path / "start.pt")

    # At the start the new weights are 0: the lengths and the sound are the same.
    wide, plan = start(tmp_path / "start.pt", "durations", plan=True)
    assert wide.config.plan and "plan" not in config.to_dict() and Config.from_dict(wide.config.to_dict()) == wide.config
    assert isinstance(plan, DurationFlow) and plan.mean.tolist() == pytest.approx([0, -0.5, 0.2])
    assert torch.equal(plan.noise(6, 7), torch.cat((noise(6, 7, 1), noise(6, 7 + PLAN_SEED, 2)), dim=-1))
    call = (torch.tensor([[0, 50, 60, 0]]), torch.tensor([4]), torch.tensor([0]))
    (wave, _, lengths), (old, _, old_lengths) = wide.synthesize(*call), model.synthesize(*call)
    assert torch.equal(lengths, old_lengths) and torch.allclose(wave, old, atol=5e-3)

    states = {}
    for what, network in (("durations", "duration_flow"), ("prosody", "prosody_flow")):
        main(["--what", what, "--plan", "--data", str(exact_data(tmp_path / f"data-{what}")), "--init-from", str(tmp_path / "start.pt"),
              "--device", "cpu", "--warmup", "1", "--steps", "3", "--eval-every", "1", "--batch-frames", "500", "--out", str(tmp_path / what)])
        states |= {name: value for name, value in torch.load(tmp_path / what / "best.pt", weights_only=True)["model"].items()
                   if name.startswith(network)}
        names = json.loads((tmp_path / what / "metrics.jsonl").read_text().splitlines()[-1])
        assert {"validation_pitch", "validation_energy"} < names.keys() and ("validation_durations" in names) == (what == "durations")
    assert states["duration_flow.curves.weight"][:, 1:].any() and states["prosody_flow.states.weight"][:, -2:].any()
    wide.load_state_dict(wide.state_dict() | states)

    # The pitch of a voice reads the plan of the text, and needs it.
    tokens, sizes, speakers = call
    hidden, mask = wide.encode(tokens, sizes, speakers)
    frames, plan = wide.predict_plan(hidden, mask, 1.0, tokens)
    assert plan.shape == (1, 4, 2) and torch.equal(frames, wide.predict_durations(hidden, mask, 1.0, tokens))
    states, frame_mask, _, owner = wide.expand(hidden, frames, mask, speakers)
    curves = wide.predict_prosody(states, frame_mask, tokens, plan=plan, owner=owner)[1]
    assert not torch.equal(curves, wide.predict_prosody(states, frame_mask, tokens, plan=plan + 1, owner=owner)[1])
    with pytest.raises(ValueError, match="plan"):
        wide.predict_prosody(states, frame_mask, tokens)
