"""Run 5 (issue #69): the voicing from the phonemes (phonevoice.py), on top of run 4's Kokoro-F0 set."""

import json
import os

import numpy as np
import pytest

from aula_voice.config import Config
from aula_voice.data.build import ensure, iter_clips
from aula_voice.data.phonevoice import PAUSED, UNV, VOICED, frame_classes, relabel, relabel_clip, token_classes
from aula_voice.data.testset import TestSet, chapter_cues
from aula_voice.dataset import Clips
from aula_voice.text import tokenize
from aula_voice.train import Trainer

from test_data import CHAPTER, FakeTools, write_texts
from test_kokoro_f0 import FakeKokoroTools
from test_train import arguments


def ids_of(phonemes):
    return np.array([0, *tokenize(phonemes), 0])


def test_token_classes_with_the_offset():
    # $ l ˈ ɒ ŋ ␣ w ˈ ɜ ː k . $ : the window of each token holds the sound of the next one.
    ids = ids_of("lˈɒŋ wˈɜːk.")
    V, U, P = VOICED, UNV, PAUSED
    # Windows hold: l ˈ(→ɒ) ɒ ŋ ␣ w ˈ(→ɜ) ɜ ː(←ɜ) k . $ $
    assert token_classes(ids).tolist() == [V, V, V, V, P, V, V, V, V, U, P, P, P]
    # Without the offset, the window of each token holds its own sound.
    assert token_classes(ids, offset=0).tolist() == [P, V, V, V, V, P, V, V, V, V, U, P, P]


def test_portuguese_coracao():
    """coração is k ˌ o ɾ a s ˈ ɐ ̃ ʊ ̃. k and s are unvoiced. The vowels and ɾ are voiced.
    A stress mark takes the next sound. A nasal tilde takes the sound before it."""
    ids = ids_of("kˌoɾasˈɐ̃ʊ̃")
    # The window of each token holds its own sound (offset 0), pads included:
    # $ k ˌ o ɾ a s ˈ ɐ ̃ ʊ ̃ $
    classes = token_classes(ids, offset=0)
    V, U, P = VOICED, UNV, PAUSED
    assert classes.tolist() == [P, U, V, V, V, V, U, V, V, V, V, V, P]


def test_spanish_tokens():
    """Spanish tokens of the probes (issue #172): s and p are unvoiced, the stress mark takes the
    next vowel, and the Spanish sounds ʝ, β, ɲ, ɾ and ð are voiced. The jota x is unvoiced."""
    V, U, P = VOICED, UNV, PAUSED
    # $ s a p ˈ a t o $ (zapato): the stress mark takes the class of the next vowel.
    assert token_classes(ids_of("sapˈato"), offset=0).tolist() == [P, U, V, U, V, V, U, V, P]
    # $ ʝ ˈ u β j a $ (lluvia): every sound is voiced.
    assert token_classes(ids_of("ʝˈuβja"), offset=0).tolist() == [P, V, V, V, V, V, V, P]
    # $ ɲ a n d ˈ u $ (ñandú): ɲ is voiced.
    assert token_classes(ids_of("ɲandˈu"), offset=0).tolist() == [P, V, V, V, V, V, V, P]
    # $ p ˈ e ɾ o $ (perro, one tap in es-419): p is unvoiced, the tap is voiced.
    assert token_classes(ids_of("pˈero"), offset=0).tolist() == [P, U, V, V, V, V, P]
    # $ p ˈ a x i n a $ (página): the jota x is unvoiced.
    assert token_classes(ids_of("pˈaxina"), offset=0).tolist() == [P, U, V, V, U, V, V, V, P]


def test_unvoiced_phonemes_and_modifiers():
    ids = ids_of("pʰ tʃ s θ h ʔ")
    classes = token_classes(ids, offset=0)
    assert classes[1] == UNV and classes[2] == UNV  # p, and its aspiration
    assert [classes[k] for k in (4, 5, 7, 9, 11, 13)] == [UNV] * 6  # t ʃ s θ h ʔ
    # A stress mark takes the next sound, a length mark the one before; with no sound, a pause.
    assert token_classes(ids_of("ˈs"), offset=0).tolist() == [PAUSED, UNV, UNV, PAUSED]
    assert token_classes(ids_of("sː"), offset=0).tolist() == [PAUSED, UNV, UNV, PAUSED]
    assert token_classes(np.array([0, *tokenize("ˈ"), 0]), offset=0).tolist() == [PAUSED] * 3


def test_pause_frames_take_the_nearest_sound():
    ids = ids_of("ɛ s")  # $ ɛ ␣ s $ : the windows hold ɛ ␣ s $ $
    durations = np.array([2, 5, 2, 2, 4])
    frames = frame_classes(ids, durations)
    # The space window (5 frames): the first half from ɛ (voiced), the rest from s (unvoiced).
    assert frames[2:7].tolist() == [VOICED] * 3 + [UNV] * 2
    # The two pad windows are one pause: its first half from s, and after it there is nothing.
    assert frames[9:].tolist() == [UNV] * 6
    # A pause over two windows (, and ␣) between two voiced sounds is voiced (rule 4 then gates it by the energy).
    ids = ids_of("ɑ, ɑ")  # $ ɑ , ␣ ɑ $ : the windows hold ɑ , ␣ ɑ $ $
    assert frame_classes(ids, np.array([1, 3, 3, 1, 1, 1])).tolist() == [VOICED] * 9 + [UNV]


def test_relabel_clip_gates():
    ids = ids_of("ɑɑ")  # $ ɑ ɑ $ : windows hold ɑ ɑ $ $
    durations = np.array([3, 3, 2, 2])
    n = int(durations.sum())
    labels = np.zeros((n, 3), np.float32)
    labels[:, 0] = np.linspace(-0.5, 0.5, n)
    labels[:, 1] = 1
    labels[:, 2] = -3.0
    labels[1, 2] = -6.0  # quiet: unvoiced
    labels[4, 1] = 0  # Kokoro's sine source is off: unvoiced
    out = relabel_clip(ids, durations, labels)
    # Frames 0 to 5 hold ɑ ɑ; the pause after them (frames 6 to 9) is half ɑ, half nothing.
    expected = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 0], bool)
    assert np.array_equal(out[:, 1] > 0.5, expected)
    assert np.array_equal(out[expected, 0], labels[expected, 0])  # Kokoro's F0 as it was
    assert (out[~expected, 0] == 0).all()  # unvoiced: pitch 0, as in prosody.encode
    assert np.array_equal(out[:, 2], labels[:, 2])  # the energy does not change
    with pytest.raises(ValueError):
        relabel_clip(ids, durations[:-1], labels)


def kokoro_set(tmp_path):
    return ensure(tmp_path / "set", write_texts(tmp_path / "texts.jsonl"), 1.0, None, tools=FakeKokoroTools(),
                  testset=TestSet(chapter_cues(CHAPTER)), shard_size=4, device="cpu", log=lambda _: None,
                  pitch_tracker="kokoro")


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_relabel_a_set(tmp_path):
    kokoro_set(tmp_path)
    source, out = tmp_path / "set", tmp_path / "phonevoice"
    before = snapshot(source)
    manifest = relabel(source, out, log=lambda _: None)
    assert snapshot(source) == before  # the source set does not change
    voicing = manifest["settings"]["pitch"]["voicing"]
    assert manifest["settings"]["pitch"]["tracker"] == "kokoro" and voicing["source"] == "phonemes"
    assert voicing["offset_tokens"] == 1
    old = {row["id"]: (row, arrays) for row, arrays in iter_clips(source)}
    count = 0
    for row, arrays in iter_clips(out):
        count += 1
        old_row, old_arrays = old[row["id"]]
        for name in ("audio", "ids", "durations"):
            assert np.array_equal(arrays[name], old_arrays[name])
        expected = relabel_clip(arrays["ids"], arrays["durations"], old_arrays["prosody"])
        assert np.array_equal(arrays["prosody"], expected)
        assert {k: v for k, v in row.items() if k != "prosody_sha256"} == \
               {k: v for k, v in old_row.items() if k != "prosody_sha256"}
    assert count == len(old)
    shard = manifest["shard_dirs"][0]
    assert os.path.samefile(source / shard / "audio.npy", out / shard / "audio.npy")  # a hard link
    # A second call finds every shard done.
    assert relabel(source, out, log=lambda _: None)["made_now"] == 0
    with pytest.raises(ValueError):
        relabel(source, source, log=lambda _: None)
    with pytest.raises(ValueError):
        relabel(out, tmp_path / "twice", log=lambda _: None)  # already phonevoice


def test_relabel_refuses_a_tracker_set(tmp_path):
    from test_data import make

    make(tmp_path, FakeTools(), 1.0)
    with pytest.raises(ValueError):
        relabel(tmp_path / "set", tmp_path / "out", log=lambda _: None)


def test_train_on_a_phonevoice_set(tmp_path):
    """Run 5 trains with --pitch-labels kokoro, as run 4: Kokoro's pitch with no tracker corrections."""
    kokoro_set(tmp_path)
    out = tmp_path / "phonevoice"
    relabel(tmp_path / "set", out, log=lambda _: None)
    manifest = json.loads((out / "manifest.json").read_text())
    # The fake set has too few clips for a validation split: give the first clip to it.
    first = manifest["shard_dirs"][0]
    rows = [json.loads(line) for line in (out / first / "rows.jsonl").read_text().splitlines()]
    kept = [r for r in rows if r["kept"]]
    kept[0]["split"] = "validation"
    for r in kept[1:]:
        r["split"] = "train"
    (out / first / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    clips = Clips(out, "train", Config(voiced_vowels=False), pitch_labels="kokoro")
    assert len(clips)
    with pytest.raises(ValueError):
        Clips(out, "train", Config())  # the tracker option does not fit these labels
    trainer = Trainer(arguments(out, tmp_path / "run", "--pitch-labels", "kokoro"), log=lambda _: None)
    assert trainer.config.voiced_vowels is False
    for _ in range(2):
        assert np.isfinite(trainer.train_step()["loss"])
