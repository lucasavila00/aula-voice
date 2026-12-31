"""The Ming-3.0-tts data job (issue #143): the render, the forced aligner and the labels."""

import json
from pathlib import Path

import numpy as np

from aula_voice.config import Config
from aula_voice.dataset import Clips
from aula_voice.data import ming, sound_times
from aula_voice.data.build import ensure
from aula_voice.data.teacher import MingTools
from aula_voice.data.testset import TestSet
from aula_voice.text import VOCAB, tokenize


def test_viterbi_finds_each_label_in_order():
    # 3 labels (5, 6, 5) over 10 frames: blank, 5 5, blank, 6 6 6, blank, 5, blank.
    path = [0, 5, 5, 0, 6, 6, 6, 0, 5, 0]
    log_probs = np.full((10, 8), -10.0)
    log_probs[np.arange(10), path] = 0.0
    assert sound_times.viterbi(log_probs, [5, 6, 5]) == [(1, 2), (4, 6), (8, 8)]
    # A repeated label needs a blank between: 2 frames are too few for (5, 5).
    assert sound_times.viterbi(log_probs[:2], [5, 5]) is None
    assert sound_times.greedy_distance(log_probs, [5, 6, 5]) == 0.0
    assert sound_times.greedy_distance(log_probs, [5, 6]) == 0.5


def test_sounds_merge_long_vowels_and_skip_marks():
    vocab = {"<pad>": 0, "ð": 1, "iː": 2, "i": 3, "eɪ": 4, "ə": 5, "k": 6}
    ids = [0, *tokenize("ðˈiː kA."), 0]
    positions, labels = sound_times.sounds(ids, vocab)
    symbols = [s for s in "ðˈiː kA."]
    assert [symbols[p - 1] for p in positions] == ["ð", "i", "k", "A"]
    assert labels == [1, 2, 6, 4]


def _clip():
    """'ðə kˈat, sˈat.' with 4 sounds before the comma and 3 after, a pause in the middle."""
    ids = [0, *tokenize("ðə kˈat, sˈat."), 0]
    frames = 100
    log_rms = np.full(frames, -11.0)
    log_rms[10:45] = -2.0  # the first words
    log_rms[55:90] = -2.0  # the last word
    # CTC frames (20 ms = 1.6 student frames): ð ə k a t | s a t
    spans = [(7, 8), (10, 11), (13, 14), (16, 18), (24, 26), (35, 36), (40, 42), (48, 50)]
    positions, _ = sound_times.sounds(ids, {"<pad>": 0, **{k: i + 1 for i, k in enumerate("ðəkatsɪ")}})
    return ids, frames, log_rms, spans, positions


def test_durations_cover_the_clip_with_its_pause():
    ids, frames, log_rms, spans, positions = _clip()
    d = sound_times.durations(ids, spans, positions, log_rms)
    assert d.sum() == frames and d.min() >= 1 and len(d) == len(ids)
    start = np.concatenate([[0], np.cumsum(d)])
    token = {k: s for k, s in enumerate("$ðə kˈat, sˈat.$")}
    comma = [k for k, s in token.items() if s == ","][0]
    # The comma holds the quiet run between the words (frames 45 to 55), the space after it 1 frame.
    assert start[comma] == 45 and start[comma + 2] == 55
    # The first sound starts where the sound is loud, not later.
    assert start[1] == 10
    # The final mark holds DECAY frames before the end of the sound; the end pad the silence after it.
    assert start[len(ids) - 1] == 90 and d[-2] == sound_times.DECAY
    # A stress mark starts its word's vowel window: "k" then "ˈ" then "a".
    k = [i for i, s in token.items() if s == "k"][0]
    assert start[k] < start[k + 1] < start[k + 2]


class FakeAligner:
    """The CTC aligner replaced by even windows (the rule's arithmetic is tested above)."""

    def __call__(self, ids, audio, rate, log_rms):
        frames = len(log_rms)
        d = np.full(len(ids), frames // len(ids))
        d[-1] += frames - d.sum()
        return d, 0.6 if len(ids) > 40 else 0.1


class FakeMingTools(MingTools):
    def __init__(self, render, language="en-GB"):
        super().__init__(render, __file__, "cpu", batch=2, language=language)  # any file is the G2P: `tokens` is a fake
        self.text = {}
        self._aligner = FakeAligner()

    def _prosody_now(self, audio, frames):
        labels = np.zeros((frames, 3), np.float32)
        labels[:, 0], labels[:, 1], labels[:, 2] = 0.1, 1.0, -2.0
        return labels

    def screen(self, waves, texts):
        return [(t, {"words": 8, "errors": 0, "raw_words": 8, "raw_errors": 0}) for t in texts]

    def compare(self, text, heard):
        return {"words": 8, "errors": 0}

    def tokens(self, texts):
        out = []
        for t in texts:
            p = "".join(c for c in t.lower() if c in VOCAB).strip()
            out.append([{"phonemes": p, "ids": tokenize(p)}])
        return out


TEXTS = ["The river runs past the mill.", "A small boat waits at the pier.",
         "This sentence is long enough to be far from the tokens that it has.", "She opened the window."]


class FakeMing:
    calls = []

    def __init__(self, code, weights, language="en"):
        pass

    def __call__(self, text, seed):
        FakeMing.calls.append(text)
        rng = np.random.default_rng(seed)
        return (0.1 * rng.standard_normal(int(ming.SAMPLE_RATE * 1.5))).astype(np.float32)


def _render(tmp_path, monkeypatch):
    texts = tmp_path / "texts.jsonl"
    texts.write_text("".join(json.dumps({"id": f"t{i}", "text": t, "source": "a", "speed": 0.9}) + "\n"
                             for i, t in enumerate(TEXTS)))
    monkeypatch.setattr(ming, "Ming", FakeMing)
    ming.render(texts, tmp_path / "render", tmp_path, tmp_path, "fp32", shard_size=2, log=lambda _: None)
    return texts


def test_render_resumes_from_the_first_missing_clip(tmp_path, monkeypatch):
    FakeMing.calls = []
    texts = _render(tmp_path, monkeypatch)
    assert len(FakeMing.calls) == 4
    assert (tmp_path / "render" / "00001" / "done.json").is_file()
    first, meta = ming.read_clip(tmp_path / "render" / "00000", 1)
    assert meta == {"id": "t1", "seed": ming.seed_of("t1"), "seconds": 1.5, "render_s": meta["render_s"], "nan": 0}
    # A stop in shard 1 before its last clip and its done marker: only that clip is made again.
    (tmp_path / "render" / "00001" / "done.json").unlink()
    (tmp_path / "render" / "00001" / "0001.json").unlink()
    ming.render(texts, tmp_path / "render", tmp_path, tmp_path, "fp32", shard_size=2, log=lambda _: None)
    assert FakeMing.calls[4:] == [TEXTS[3]]
    again, _ = ming.read_clip(tmp_path / "render" / "00000", 1)
    assert np.array_equal(first, again)


def test_a_batch_gives_the_clips_of_one_text_at_a_time(tmp_path, monkeypatch):
    texts = _render(tmp_path, monkeypatch)
    monkeypatch.setattr(FakeMing, "together", lambda self, group, seeds: [self(t, s) for t, s in zip(group, seeds, strict=True)], raising=False)
    ming.render(texts, tmp_path / "batch", tmp_path, tmp_path, "fp32", shard_size=4, log=lambda _: None, batch=3)
    for n, (shard, index) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        one, meta = ming.read_clip(tmp_path / "render" / f"{shard:05d}", index)
        batch, other = ming.read_clip(tmp_path / "batch" / "00000", n)
        assert np.array_equal(one, batch) and (meta["id"], meta["seed"]) == (other["id"], other["seed"])


def test_render_makes_only_the_blocks_asked_for(tmp_path, monkeypatch):
    texts = tmp_path / "texts.jsonl"
    texts.write_text("".join(json.dumps({"id": f"t{i}", "text": t}) + "\n" for i, t in enumerate(TEXTS)))
    monkeypatch.setattr(ming, "Ming", FakeMing)
    FakeMing.calls = []
    ming.render(texts, tmp_path / "render", tmp_path, tmp_path, "fp32", shard_size=2, log=lambda _: None,
                blocks={1})
    assert FakeMing.calls == TEXTS[2:]
    assert not (tmp_path / "render" / "00000").exists()


def test_the_george_shards_hold_each_text_once():
    manifest = json.loads((Path(__file__).parents[1] / "scripts" / "george_shards.json").read_text())
    size = manifest["block_size"]
    for part, of_list in manifest["lists"].items():
        blocks = [b for s in manifest["shards"] for b in s["blocks"].get(part, [])]
        assert blocks == list(range(-(-of_list["texts"] // size)))
    for shard in manifest["shards"]:
        assert shard["texts"] == sum(min(size, manifest["lists"][p]["texts"] - b * size)
                                     for p, bs in shard["blocks"].items() for b in bs)
    assert [s["shard"] for s in manifest["shards"]] == list(range(10))


def test_build_from_the_render_trains_with_exact_labels(tmp_path, monkeypatch):
    texts = _render(tmp_path, monkeypatch)
    tools = FakeMingTools(tmp_path / "render")
    manifest = ensure(tmp_path / "set", texts, None, None, tools=tools,
                      testset=TestSet([]), shard_size=2, log=lambda _: None, teacher=tools.settings())
    assert manifest["complete"] and manifest["settings"]["teacher"]["voice"] == "UK_George"
    assert "kokoro" not in manifest["settings"] and manifest["settings"]["pitch"]["labels"] == "exact"
    # The long text is far from its tokens (the fake distance 0.6): refused.
    assert manifest["refused"] == {"phonemes": 1}
    rows = [json.loads(line) for d in sorted((tmp_path / "set" / "shards").iterdir())
            for line in (d / "rows.jsonl").read_text().splitlines()]
    assert all(r["speed"] == 1.0 for r in rows if r["kept"])
    config = Config(voiced_vowels=False, duration_labels="own-sound")
    clips = [Clips(tmp_path / "set", split, config, pitch_labels="exact") for split in ("train", "validation")]
    assert sum(len(c) for c in clips) == 3
    item = next(c for c in clips if len(c))[0]
    assert int(item["durations"].sum()) == item["prosody"].shape[0]


def test_a_hiss_starts_where_it_is_heard():
    # "kˈat sˈat.": the s after the space is aligned at frame 40 (CTC 25), but its hiss starts at frame 33.
    ids = [0, *tokenize("kˈat sˈat."), 0]
    frames = 80
    log_rms = np.full(frames, -11.0)
    log_rms[10:70] = -2.0
    hiss = np.zeros((frames, 2))
    hiss[:, 0], hiss[:, 1] = -20.0, -20.0  # weak, and most energy below 3 kHz (vowels)
    hiss[28:33] = 5.0, -3.0  # the burst of the t before it: weak
    hiss[33:46] = 30.0, -1.0  # the hiss of the s
    # CTC frames: k a t | s a t
    spans = [(7, 8), (10, 13), (16, 17), (25, 27), (30, 33), (38, 39)]
    positions, _ = sound_times.sounds(ids, {"<pad>": 0, **{k: i + 1 for i, k in enumerate("katsə")}})
    token = list("$kˈat sˈat.$")
    s = token.index("s")
    late = np.concatenate([[0], np.cumsum(sound_times.durations(ids, spans, positions, log_rms))])
    fixed = np.concatenate([[0], np.cumsum(sound_times.durations(ids, spans, positions, log_rms, hiss))])
    assert late[s] == 40 and fixed[s] == 33
    # The space before the s ends where the hiss starts: the hiss is the second word's, not the first's.
    assert fixed[s - 1] == 32
    # The other tokens of the first word keep their starts.
    assert all(fixed[k] == late[k] for k in range(1, s - 1))
    # A vowel before it, as loud above 3 kHz but with most of its energy below, is not a hiss.
    hiss[28:33] = 30.0, -15.0
    assert np.concatenate([[0], np.cumsum(sound_times.durations(ids, spans, positions, log_rms, hiss))])[s] == 33
    # A hiss that starts before the sound before it is cut at that sound's start + 1 frame.
    hiss[:] = 30.0, -1.0
    early = np.concatenate([[0], np.cumsum(sound_times.durations(ids, spans, positions, log_rms, hiss))])
    assert early[s] > early[token.index("t")]


def test_a_ming_set_names_its_voice_and_a_renamed_voice_is_the_same_model():
    from dataclasses import asdict, replace

    from aula_voice import pretrain

    assert pretrain.set_voice({"teacher": {"teacher": "ming", "voice": "UK_George"}}) == "UK_George"
    assert pretrain.set_voice({"voice": "pf_dora"}) == "pf_dora"
    assert pretrain.set_voice({}) == "bf_emma"
    emma = asdict(Config())
    george = replace(Config(), speakers=("UK_George",))
    assert pretrain.same_config(emma, george)
    assert not pretrain.same_config(emma, replace(george, harmonic_limit=0.2))
    assert not pretrain.same_config(emma, replace(george, speakers=("UK_George", "bf_emma")))
