"""The evaluation kit: system specs, the test set, the A/B page and its scorer, and the speed ratios."""

import json
import math

import numpy as np
import pytest
import soundfile as sf

from aula_voice.evaluate.cues import file_name, read_cues, spread
from aula_voice.evaluate.listen import make, score, sign_test
from aula_voice.evaluate.speed import ratios
from aula_voice.evaluate.systems import parse_system, token_edges, trim_span


def test_parse_system():
    s = parse_system("kokoro")
    assert (s.name, s.kind, s.path, s.voice) == ("kokoro", "kokoro", None, None)
    s = parse_system("m2=tiny-voca:/w/model.onnx")
    assert (s.name, s.kind, str(s.path), s.voice) == ("m2", "tiny-voca", "/w/model.onnx", 1)
    s = parse_system("run0=tiny-voca:runs/run0.onnx:voice=0")
    assert (s.voice, s.spec) == (0, "run0=tiny-voca:runs/run0.onnx:voice=0")
    assert parse_system("run1=student:x.onnx").voice == 0
    for bad in ("x=kokoro:model.onnx", "x=student", "x=unknown:a.onnx", "a b=student:x.onnx"):
        with pytest.raises(ValueError):
            parse_system(bad)


def test_read_cues(tmp_path):
    chapter = tmp_path / "projects" / "p" / "c.ts"
    chapter.parent.mkdir(parents=True)
    chapter.write_text('heading: "A title",\nparagraph`${say`One.`} ${say`Two.`}`\nparagraph`${say`Three.`}`\n')
    cues = read_cues(tmp_path)
    assert [c["text"] for c in cues] == ["A title", "One. Two.", "Three."]
    assert cues[1] == {"id": "p/c/01", "project": "p", "chapter": "c", "cue": 1, "text": "One. Two."}
    assert file_name("p/c/01") == "p--c--01"
    assert [c["cue"] for c in spread(cues, 2)] == [0, 1]
    assert spread(cues, None) == cues


def test_token_edges_and_trim():
    assert token_edges([1, 2, 1], 400) == [0, 100, 300, 400]
    audio = np.zeros(24000, np.float32)
    audio[6000:12000] = 0.5
    head, tail = trim_span(audio)
    assert head <= 6000 < 12000 <= tail < 24000


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 / 1024)
    assert sign_test(9, 1) == pytest.approx(2 * 11 / 1024)


def test_listen_make_and_score(tmp_path):
    systems = ["alpha", "beta", "gamma"]
    cues = [{"id": f"p/c/{i:02d}", "text": f"Cue {i}."} for i in range(4)]
    for k, system in enumerate(systems):
        folder = tmp_path / "audio" / system
        folder.mkdir(parents=True)
        index = {}
        for cue in cues:
            sf.write(folder / f"{file_name(cue['id'])}.wav", 0.1 * (k + 1) * np.ones(2400, np.float32), 24000)
            index[cue["id"]] = {"file": f"{file_name(cue['id'])}.wav"}
        (folder / "index.json").write_text(json.dumps({"cues": index}))
    page, key_path = tmp_path / "listen", tmp_path / "key.json"
    with pytest.raises(ValueError):
        make(tmp_path / "audio", systems, cues, 3, page, page / "key.json", seed=1)
    made = make(tmp_path / "audio", systems, cues, 3, page, key_path, seed=1)
    assert made["trials"] == 9
    html = (page / "index.html").read_text()
    for system in systems:  # the page does not name the systems
        assert f'"{system}"' not in html
    assert len(list((page / "audio").glob("*.wav"))) == 9
    levels = {round(float(np.sqrt(np.mean(sf.read(p)[0] ** 2))), 3) for p in (page / "audio").glob("*.wav")}
    assert len(levels) == 1  # all clips at one loudness
    key = json.loads(key_path.read_text())
    # A listener who always prefers alpha, and has no preference between beta and gamma.
    answers = {}
    for trial_id, trial in key["trials"].items():
        answers[trial_id] = "A" if trial["a"] == "alpha" else "B" if trial["b"] == "alpha" else "same"
    result = score(key, [{"id": key["id"], "answers": answers}])
    rows = {(r["x"], r["y"]): r for r in result["pairs"]}
    assert (rows[("alpha", "beta")]["x_wins"], rows[("alpha", "beta")]["y_wins"]) == (3, 0)
    assert rows[("beta", "gamma")]["same"] == 3
    assert result["systems"]["alpha"]["wins"] == 6
    with pytest.raises(ValueError):
        score(key, [{"id": "other", "answers": {}}])


def test_ratios():
    result = {
        "results": {
            "base": [{"id": "x", "ms": 100, "seconds": 1.0}, {"id": "y", "ms": 400, "seconds": 2.0}],
            "new": [{"id": "x", "ms": 200, "seconds": 1.0}, {"id": "y", "ms": 1600, "seconds": 2.0}],
        }
    }
    out = ratios(result, "base")
    assert out["base"]["vs_baseline"] == pytest.approx(1.0)
    assert out["new"]["vs_baseline"] == pytest.approx(math.sqrt(2 * 4))


def test_join_compounds():
    from aula_voice.evaluate.wer import join_compounds

    assert join_compounds("typescript over webassembly".split(), "type script over web assembly".split()) == (
        ["typescript", "over", "webassembly"],
        ["typescript", "over", "webassembly"],
    )
    assert join_compounds("web assembly".split(), "webassembly".split()) == (["webassembly"], ["webassembly"])
    # Two real words stay apart.
    assert join_compounds("the cat sat".split(), "the cat sat".split()) == (["the", "cat", "sat"],) * 2


def test_wer_gate():
    from aula_voice.evaluate.__main__ import wer_gate

    systems = {
        "kokoro": {"wer": {"wer": 0.0212, "wer_raw": 0.0400, "wer_joined": 0.0159}},
        "run1": {"wer": {"wer": 0.0262, "wer_raw": 0.0500, "wer_joined": 0.0215}},
    }
    gate = wer_gate(systems, "run1", "kokoro")
    assert gate["rate"] == "fixed" and gate["pass"] is True  # 2.62% is at most 2.12% + 0.5 points
    assert gate["fixed"]["limit"] == pytest.approx(0.0262)
    assert gate["raw"]["wer"] == 0.05 and gate["raw"]["pass"] is False  # reported, not used
    assert gate["joined"]["pass"] is False  # 2.15% is above 1.59% + 0.5 points
    assert wer_gate(systems, "run1", "kokoro", "joined")["pass"] is False
    assert wer_gate(systems, "run1", None)["pass"] is None


def test_wer_rates_raw_and_fixed():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    from aula_voice.data.screen import NORMALIZATION, Normalizer
    from aula_voice.evaluate.wer import compare, rates

    n = Normalizer(EnglishTextNormalizer({}))
    rows = {
        "a": compare(n, "aula draws a dot s v g file.", "Aller draws a .SVG file."),
        "b": compare(n, "The page (in docs) loads.", "The page in docs loads."),
    }
    assert rows["a"]["errors"] == 0 and rows["a"]["raw_errors"] > 0
    assert rows["b"]["errors"] == 0 and rows["b"]["raw_words"] == 3  # the raw rate loses the bracketed words
    result = rates(rows)
    assert result["normalization"] == NORMALIZATION and result["wer"] == 0 and result["wer_raw"] > 0


def test_batches_follow_aula(tmp_path):
    from aula_voice import aula_text
    from aula_voice.evaluate.systems import KokoroLabels, pause_after

    assert [pause_after(p) for p in ("ab.", "ab, ", "ab", "ab?")] == [0.25, 0.1, 0.0, 0.25]
    cache = tmp_path / "labels.json"
    batches = [{"phonemes": "ab.", "ids": [1, 2, 4]}]
    cache.write_text(json.dumps({"aula": aula_text.AULA_COMMIT, "cues": {"c1": batches}}))
    labels = KokoroLabels(tmp_path, cache)
    assert labels.batches({"id": "c1", "text": "x"}) == batches  # from the cache: no Node call
    labels.save()
    assert json.loads(cache.read_text())["cues"] == {"c1": batches}
    # Another aula pin: the cache is not used.
    cache.write_text(json.dumps({"aula": "other", "cues": {"c1": batches}}))
    assert KokoroLabels(tmp_path, cache).cache == {}
