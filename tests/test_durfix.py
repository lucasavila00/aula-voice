"""Issue #81: durations on their own sound (durfix.py), from a phonevoice set."""

import json
import os

import numpy as np
import pytest

from aula_voice.config import Config
from aula_voice.data.build import iter_clips
from aula_voice.data.durfix import correct, relabel
from aula_voice.data.phonevoice import relabel as phonevoice
from aula_voice.data.phonevoice import relabel_clip
from aula_voice.dataset import Clips
from aula_voice.text import tokenize
from aula_voice.pretrain import Trainer

from test_phonevoice import kokoro_set, snapshot
from test_pretrain import arguments


def ids_of(phonemes):
    return np.array([0, *tokenize(phonemes), 0])


def test_the_shift_on_a_clip():
    # $ h ˈ a ɪ . $ with Kokoro's windows: each holds the sound of the next token. The window of the
    # start pad ends with the start of h, the window of ɪ holds the pause after the clip (40 frames).
    ids = ids_of("hˈaɪ.")
    kokoro = np.array([26, 4, 2, 6, 40, 16, 2])
    fixed = correct(ids, kokoro, first=4, decay=4)
    # $: 26 - 4. h: the last 4 frames of the start pad. ˈ a ɪ: the windows of h ˈ a. ".": the decay of
    # ɪ (4 frames). The end pad: the rest of the pause (40 - 4), and the windows of "." and $.
    assert fixed.tolist() == [22, 4, 4, 2, 6, 4, 36 + 16 + 2]
    assert fixed.sum() == kokoro.sum()


def test_the_sum_is_kept():
    rng = np.random.default_rng(0)
    for phonemes in ("hˈaɪ.", "ðə kˈæt, sˈæt.", "“jˈɛs”", "wˈʌn tˈuː", "ɑ.", "ɑ"):
        ids = ids_of(phonemes)
        for _ in range(20):
            kokoro = rng.integers(1, 30, len(ids)) * 2
            fixed = correct(ids, kokoro)
            assert fixed.sum() == kokoro.sum() and fixed.min() >= 1


def test_pauses_inside_a_clip_and_several_final_marks():
    # $ ɑ , ␣ ɑ . ” $ : the window of the first ɑ holds the pause of the comma.
    ids = ids_of("ɑ, ɑ.”")
    kokoro = np.array([30, 20, 2, 2, 40, 10, 6, 2])
    fixed = correct(ids, kokoro, first=4, decay=4)
    # ɑ: 4 (the start). ",": the pause (20). ␣ and ɑ: the windows of "," and ␣. The two final marks
    # keep the decay (4 frames, at least 1 each): 3 and 1. The end pad: the rest.
    assert fixed.tolist() == [26, 4, 20, 2, 2, 3, 1, 40 + 10 + 6 + 2 - 4]


def test_the_edges_at_the_pads():
    # No final mark: the last phoneme (b, in the window of ɑ) keeps the decay, and the end pad holds
    # the silence (the window of b and the end pad's).
    assert correct(ids_of("ɑb"), np.array([30, 6, 20, 2]), first=4, decay=4).tolist() == [26, 4, 6 + 4, 22 - 4]
    # A short pause after the last sound: the final mark keeps the decay, the end pad the rest.
    assert correct(ids_of("ɑ."), np.array([30, 6, 2, 1]), first=4, decay=4).tolist() == [26, 4, 4, 5]
    # Shorter still: the end pad keeps 1 frame, and the mark the rest.
    assert correct(ids_of("ɑ."), np.array([30, 2, 1, 1]), first=4, decay=4).tolist() == [26, 4, 3, 1]
    # A short start pad: the pad keeps at least 1 frame.
    assert correct(ids_of("ɑ."), np.array([3, 6, 20, 4]), first=4, decay=4).tolist() == [1, 2, 4, 26]
    with pytest.raises(ValueError):
        correct(ids_of("ɑ."), np.array([1, 6, 20, 4]))  # no frame for the first sound
    with pytest.raises(ValueError):
        correct(ids_of("ɑ."), np.array([30, 0, 20, 4]))
    with pytest.raises(ValueError):
        correct(ids_of("ɑ."), np.array([30, 6, 20]))
    # An open quote first: it gets the frames of the first sound's onset (silence before its sound).
    assert correct(ids_of("“ɑ"), np.array([30, 4, 10, 2]), first=4, decay=4).tolist() == [26, 4, 8, 8]


def test_the_voicing_is_the_same_with_offset_0():
    # phonevoice.py reads Kokoro's windows one token late. On the corrected windows, offset 0 gives
    # the same voicing (the full set: the same on all 7,239,816 frames).
    rng = np.random.default_rng(1)
    for phonemes in ("ðə kˈæt, sˈæt.", "hˈaɪ.", "sˈɛvən tˈuː"):
        ids = ids_of(phonemes)
        kokoro = rng.integers(2, 12, len(ids)) * 2
        kokoro[0], kokoro[-3] = 26, 40
        n = int(kokoro.sum())
        labels = np.stack([rng.normal(0, 0.3, n), np.ones(n), np.full(n, -3.0)], 1).astype(np.float32)
        labels[n - 30:, 2] = -9.0  # the silence after the clip is quiet
        labels[:20, 2] = -9.0
        old = relabel_clip(ids, kokoro, labels)
        new = relabel_clip(ids, correct(ids, kokoro), labels, offset=0)
        assert np.array_equal(old, new)


def phonevoice_set(tmp_path):
    kokoro_set(tmp_path)
    phonevoice(tmp_path / "set", tmp_path / "phonevoice", log=lambda _: None)
    return tmp_path / "phonevoice"


def test_relabel_a_set(tmp_path):
    source, out = phonevoice_set(tmp_path), tmp_path / "durfix"
    before = snapshot(source)
    manifest = relabel(source, out, log=lambda _: None)
    assert snapshot(source) == before  # the source set does not change
    assert manifest["settings"]["durations"]["first_frames"] == 4
    assert manifest["settings"]["pitch"]["voicing"]["offset_tokens"] == 0
    old = {row["id"]: (row, arrays) for row, arrays in iter_clips(source)}
    count = 0
    for row, arrays in iter_clips(out):
        count += 1
        old_row, old_arrays = old[row["id"]]
        for name in ("audio", "ids", "prosody"):  # the same bytes
            assert arrays[name].tobytes() == old_arrays[name].tobytes()
        assert np.array_equal(arrays["durations"], correct(old_arrays["ids"], old_arrays["durations"]))
        assert arrays["durations"].sum() == old_arrays["durations"].sum()
        assert row["kokoro_labels_sha256"] == old_row["labels_sha256"]
        assert {k: v for k, v in row.items() if "labels_sha256" not in k} == \
               {k: v for k, v in old_row.items() if k != "labels_sha256"}
    assert count == len(old)
    shard = manifest["shard_dirs"][0]
    for name in ("audio.npy", "prosody.npy", "ids.npy"):
        assert os.path.samefile(source / shard / name, out / shard / name)  # hard links
    assert relabel(source, out, log=lambda _: None)["made_now"] == 0
    with pytest.raises(ValueError):
        relabel(source, source, log=lambda _: None)
    with pytest.raises(ValueError):
        relabel(out, tmp_path / "twice", log=lambda _: None)  # already corrected


def test_train_on_a_durfix_set(tmp_path):
    source, out = phonevoice_set(tmp_path), tmp_path / "durfix"
    relabel(source, out, log=lambda _: None)
    manifest = json.loads((out / "manifest.json").read_text())
    first = manifest["shard_dirs"][0]
    rows = [json.loads(line) for line in (out / first / "rows.jsonl").read_text().splitlines()]
    kept = [r for r in rows if r["kept"]]
    kept[0]["split"] = "validation"
    for r in kept[1:]:
        r["split"] = "train"
    (out / first / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    # The model must know how to read its durations: a set and a config of another kind do not mix.
    with pytest.raises(ValueError):
        Clips(out, "train", Config(voiced_vowels=False), pitch_labels="kokoro")
    with pytest.raises(ValueError):
        Clips(source, "train", Config(voiced_vowels=False, duration_labels="own-sound"), pitch_labels="kokoro")
    assert len(Clips(out, "train", Config(voiced_vowels=False, duration_labels="own-sound"), pitch_labels="kokoro"))
    trainer = Trainer(arguments(out, tmp_path / "run", "--pitch-labels", "kokoro"), log=lambda _: None)
    assert trainer.config.duration_labels == "own-sound"
    assert trainer.config.to_dict()["duration_labels"] == "own-sound"
    assert "duration_labels" not in Config().to_dict()  # old checkpoints and config.json do not change
    for _ in range(2):
        assert np.isfinite(trainer.train_step()["loss"])
