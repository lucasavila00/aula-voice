"""The speech samples of the video (src/aula_voice/samples.py, issue #64), on a model with random weights."""

import dataclasses

import numpy as np
import pytest
import torch

from aula_voice import samples
from aula_voice.config import Config
from aula_voice.model import Student


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Student(Config()).eval()


@pytest.fixture(scope="module")
def batch():
    return samples.tokens({"end": samples.SENTENCES["end"]})["end"]


def test_the_plan_and_the_head_are_the_steps_of_synthesize(model, batch):
    tokens = torch.tensor([[0, *batch["ids"], 0]])
    wave, _, durations = model.synthesize(tokens, torch.tensor([tokens.shape[1]]), torch.tensor([0]))
    p = samples.plan(model, batch)
    assert p.durations.tolist() == durations[0].tolist()
    assert np.array_equal(samples.speak(model, p), wave[0].numpy())


def test_an_edit_changes_one_curve_and_the_others_stay(model, batch):
    p = samples.plan(model, batch)
    p = dataclasses.replace(p, pitch=np.zeros_like(p.pitch))
    plain, data = samples.sample(p, samples.speak(model, p), "plain")
    pitch = samples.shifted_pitch(p, samples.OCTAVE)
    audio, edited = samples.sample(p, samples.speak(model, p, pitch=pitch), "up", pitch=pitch)
    assert edited["hz"] != data["hz"]
    assert edited["voiced"] == data["voiced"] and edited["energy"] == data["energy"]
    assert not np.array_equal(audio, plain)
    # One octave: the voiced frames have twice the frequency (the rounding of 0.1 Hz apart).
    for before, after in zip(data["hz"], edited["hz"]):
        assert (before is None) == (after is None)
        if before:
            assert abs(after - 2 * before) <= 0.25
    voiced = np.zeros_like(p.voiced)
    _, off = samples.sample(p, plain, "off", voiced=voiced)
    assert set(off["voiced"]) == {0} and off["hz"] == [None] * len(off["hz"])
    assert off["energy"] == data["energy"]


def test_flat_pitch_and_flat_energy(model, batch):
    p = samples.plan(model, batch)
    pitch = samples.flat_pitch(p)
    assert len(set(pitch[p.voiced_on].tolist())) == 1
    assert np.array_equal(pitch[~p.voiced_on], p.pitch[~p.voiced_on])
    energy = samples.flat_energy(p)
    assert len(set(energy[p.voiced_on].tolist())) == 1
    assert np.array_equal(energy[~p.voiced_on], p.energy[~p.voiced_on])


def test_equal_durations_keep_the_pads_and_the_total_length():
    value = samples.equal_durations(np.array([28, 3, 9, 1, 14, 2, 5]))
    assert value.sum() == 62 and value[0] == 28 and value[-1] == 5
    assert value[1:-1].max() - value[1:-1].min() <= 1


def test_a_fall_or_a_rise_at_the_end_changes_only_the_last_voiced_frames(model, batch):
    p = samples.plan(model, batch)
    last = np.flatnonzero(p.voiced_on)[-samples.END_FRAMES:]
    for semitones in (samples.FALL_SEMITONES, samples.RISE_SEMITONES):
        out = samples.end_pitch(p, semitones)
        changed = np.flatnonzero(out != p.pitch)
        assert set(changed) <= set(last)
        assert np.isclose(out[last[-1]] - p.pitch[last[-1]], semitones * np.log(2) / 12, atol=1e-6)
        assert np.sign(out[last[-1]] - p.pitch[last[-1]]) == np.sign(semitones)


def test_a_sample_starts_a_few_frames_before_its_first_token(model, batch):
    p = samples.plan(model, batch, durations=np.full(len(batch["ids"]) + 2, 10))
    audio, data = samples.sample(p, samples.speak(model, p), "plain")
    cut = int(p.durations[0]) - samples.LEAD_FRAMES
    assert len(audio) == (len(p.owner) - cut) * samples.HOP
    assert len(data["hz"]) == len(data["voiced"]) == len(data["energy"]) == len(p.owner) - cut
    assert len(data["peak"]) == len(data["hz"]) and max(data["peak"]) <= 1.0
    assert data["tokens"][0] == {"symbol": None, "start": 0, "frames": samples.LEAD_FRAMES}
    assert data["tokens"][1]["start"] == samples.LEAD_FRAMES
    last = data["tokens"][-1]
    assert last["start"] + last["frames"] == len(data["hz"])


def test_the_same_audio_gives_the_same_bytes(model, batch, tmp_path):
    p = samples.plan(model, batch)
    for name in ("a", "b"):
        samples.write_wav(tmp_path / f"{name}.wav", samples.speak(model, p))
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()


def test_each_sentence_is_one_batch_of_tokens():
    batches = samples.tokens(samples.SENTENCES)
    assert set(batches) == set(samples.SENTENCES)
    assert all(len(b["ids"]) == len(b["phonemes"]) > 10 for b in batches.values())


def test_a_sentence_of_the_test_set_is_refused(tmp_path):
    chapter = tmp_path / "projects" / "video"
    chapter.mkdir(parents=True)
    (chapter / "one.ts").write_text(f"paragraph`m`(), say`{samples.SENTENCES['main']}`", encoding="utf-8")
    with pytest.raises(ValueError, match="main"):
        samples.check_sentences(samples.SENTENCES, tmp_path)
    (chapter / "one.ts").write_text("paragraph`m`(), say`Something else, with six other words.`", encoding="utf-8")
    assert samples.check_sentences(samples.SENTENCES, tmp_path)["sentences"] == 1
