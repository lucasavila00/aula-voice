"""A set with the phonemes of the neural G2P (aula_voice.g2p) in place of misaki's (issue #189).

    .venv/bin/python -m aula_voice.data g2p --set <George set> --g2p <run>/g2p.safetensors \\
        --dictionary data/g2p --out <new set>

Only the token ids and the durations change. The audio, the pitch, the voicing and the energy are hard links to
the files of the old set, and each clip stays in its split. For each kept clip:

1. The G2P reads the text (`g2p.read`).
2. **The audio decides between the two G2Ps.** A label must say what the voice says, and the two G2Ps do not give
   the same sounds for each word ("data", names, "read"). `differences` finds the words with another sound. A weak
   form and the spelling of an unstressed vowel do not count: they are the G2P's own way to write. The aligner
   scores the two sounds on the frames of the word (`fit`). misaki's sound, in the G2P's symbols, takes the place
   of the G2P's when it is more probable by `MARGIN` or more. A sound of the G2P that no dictionary entry of the
   word has (`unknown`: names, and mixes of two pronunciations) gets no margin, so misaki's also wins a tie, for
   example on the place of the stress. Output that is not the sounds of a word (`well_formed`) never stays.
3. **A word that the audio does not have.** When the better sound is still `WORST` or more below the sounds that
   the aligner hears there, both are wrong, and the clip is left out (reason `word`).
4. The aligner gives the durations (align.py), with its own limits (reasons `align` and `phonemes`).

Each row keeps misaki's phonemes (`misaki`) and each word with two sounds (`sounds`). A set is made shard by
shard; run the same command again after a stop. A shard made by another G2P file is made again.
"""

import json
import re
import shutil
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from ..g2p.sentences import TOKEN, clean, readings
from ..g2p.symbols import CONSONANTS, NASAL, PUNCTUATION, STRESS, VOWELS, normalize_ipa
from ..g2p.words import alike
from ..text import tokenize
from . import align
from .build import SAMPLE_RATE, atomic_write, from_pcm, labels_sha256, npy_bytes, read_rows, sha256
from .phonevoice import _link

MARGIN = 3.0
WORST = 20.0
# misaki's letters in the symbols of the G2P.
MISAKI = {"A": "eɪ", "I": "aɪ", "O": "əʊ", "Q": "əʊ", "W": "aʊ", "Y": "ɔɪ", "a": "æ", "ɐ": "ə", "ᵊ": "ə"}
_WORD = re.compile("[^ " + re.escape(PUNCTUATION) + "]+")
_VOWEL = f"(?:eɪ|aɪ|aʊ|ɔɪ|əʊ|ɪə|ɛə|ʊə|[iuɑɔɜ]ː|[æɒəɛɪiʊuʌ]|[{VOWELS}]{NASAL}ː?)"
_SHAPE = re.compile(f"(?:[{CONSONANTS}]*[{STRESS}]?{_VOWEL})+[{CONSONANTS}]*")


def convert(word: str) -> str:
    """A word of misaki's phonemes in the symbols of the G2P. A word that the dictionary's rules refuse (a weak
    form with only /ə/) changes its letters only."""
    letters = "".join(MISAKI.get(c, c) for c in word)
    return normalize_ipa(f"/{letters}/") or letters


def well_formed(word: str) -> bool:
    """Consonants and whole vowels, each stress mark before a vowel, and one main stress at most."""
    return bool(_SHAPE.fullmatch(word)) and word.count("ˈ") < 2


def unknown(text: str, new: str, dictionary: dict) -> set[int]:
    """The words of the G2P's phonemes `new` of `text` with a sound that no dictionary entry of the word has. When
    the two do not have the same number of words (a number in digits), none is known to be wrong."""
    tokens = [m for m in TOKEN.finditer(clean(text)) if m.lastgroup in ("word", "number", "other")]
    ours = _WORD.findall(new)
    if len(tokens) != len(ours):
        return set()
    return {n for n, (token, sound) in enumerate(zip(tokens, ours, strict=True)) if token.lastgroup == "word"
            and not any(alike(sound, known) for known in readings(token.group(0), dictionary))}


def differences(new: str, old: str) -> list[tuple[int, int, str]]:
    """The places where misaki's phonemes `old` have another sound than the G2P's `new`: (first word, end word,
    misaki's sound in the G2P's symbols) in the words of `new`. A word that the G2P writes with no stress is a weak
    form."""
    ours, theirs = _WORD.findall(new), _WORD.findall(old)
    plain = [convert(w) for w in theirs]
    # Words that sound alike get one key, so the two lists line up.
    key = lambda w: re.sub("[" + VOWELS + STRESS + "ː]+", "ə", w)  # noqa: E731
    out = []
    for kind, a, b, c, d in SequenceMatcher(None, [*map(key, ours)], [*map(key, plain)], autojunk=False).get_opcodes():
        if kind == "equal" or b - a == d - c:
            pairs = [(a + n, a + n + 1, plain[c + n : c + n + 1]) for n in range(b - a)]
        else:
            if a == b or c == d:  # a word that only one of them has: with the word next to it
                a, c, b, d = (a - 1, c - 1, b, d) if a and c else (a, c, b + 1, d + 1)
            pairs = [(a, b, plain[c:d])]
        for first, end, other in pairs:
            here = ours[first:end]
            if all(well_formed(w) and "ˈ" not in w for w in here) and len(here) == len(other) == 1:
                continue
            if len(here) == len(other) and all(well_formed(w) and alike(w, o) for w, o in zip(here, other)):
                continue
            out.append((first, end, " ".join(other)))
    return out


def fit(log_probs: np.ndarray, vocab: dict, text: str, places: list[tuple[int, int, str]],
        blank: int = 0) -> list[tuple[float, float]] | None:
    """For each place of `differences`: how far the G2P's sound and misaki's are under the best path of the
    aligner, in log probability (0 is the sound that the aligner hears). They are scored on the same frames: those
    of the word and of the sounds beside it, with the one sound or with the other. So a sound that a word lost
    counts against it. None when `text` does not fit in the frames."""
    positions, labels = align.sounds([0, *tokenize(text), 0], vocab)
    spans = align.viterbi(log_probs, labels, blank)
    if spans is None:
        return None
    words = [m.span() for m in _WORD.finditer(text)]
    best = log_probs.max(-1)
    out = []
    for first, end, other in places:
        inside = [n for n, k in enumerate(positions) if words[first][0] < k <= words[end - 1][1]]
        a, b = (inside[0], inside[-1] + 1) if inside else (0, 0)
        left, right = max(a - 1, 0), min(b + 1, len(labels))
        theirs = align.sounds([0, *tokenize(other), 0], vocab)[1]
        ends = [(spans[left][0], spans[right - 1][1])]
        moved = align.viterbi(log_probs, [*labels[:a], *theirs, *labels[b:]], blank) if theirs else None
        if moved:
            ends.append((moved[left][0], moved[right - 1 + len(theirs) - (b - a)][1]))
        frames = slice(min(e[0] for e in ends), max(e[1] for e in ends) + 1)
        pair = []
        for sound in (labels[a:b], theirs):
            found = align.best_path(log_probs[frames], [*labels[left:a], *sound, *labels[b:right]], blank)
            pair.append(float(best[frames].sum() - found[0]) if sound and found else float("inf"))
        out.append(tuple(pair))
    return out


def choose(text: str, places: list[tuple[int, int, str]], fits: list[tuple[float, float]],
           doubtful: set[int] = frozenset()) -> tuple[str, list[dict]]:
    """The phonemes with misaki's sound where the audio has it, and what was decided for each place: "g2p", "misaki"
    or "left out" (no sound fits). `doubtful`: the words of `unknown`."""
    words = [m.span() for m in _WORD.finditer(text)]
    out, notes = text, []
    for (first, end, other), (new, old) in reversed(list(zip(places, fits, strict=True))):
        start, stop = words[first][0], words[end - 1][1]
        doubt = not doubtful.isdisjoint(range(first, end))
        mine, theirs = (all(map(well_formed, _WORD.findall(w))) for w in (text[start:stop], other))
        use = "misaki" if theirs and (not mine or new - old >= (0 if doubt else MARGIN)) else "g2p"
        if use == "misaki":
            out = out[:start] + other + out[stop:]
        if not (theirs if use == "misaki" else mine) or not (old if use == "misaki" else new) < WORST:
            use = "left out"
        notes.append({"g2p": text[start:stop], "misaki": other, "fit": [round(min(new, 999.0), 1), round(min(old, 999.0), 1)],
                      "use": use, **({"unknown": True} if doubt else {})})
    return out, notes[::-1]


def relabel_clip(row: dict, new: str, audio: np.ndarray, log_rms: np.ndarray, log_probs: np.ndarray, vocab: dict,
                 blank: int, dictionary: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """The ids and durations of one clip with the G2P's phonemes `new`. It writes the new fields of `row`. None: the
    clip is left out, with its `reason`."""
    row["misaki"], row["phonemes"] = row["phonemes"], new
    places = differences(new, row["misaki"])
    fits = fit(log_probs, vocab, new, places, blank)
    if fits is None:
        row["reason"] = "align"
        return None
    row["phonemes"], notes = choose(new, places, fits, unknown(row["text"], new, dictionary))
    if notes:
        row["sounds"] = notes
    if any(note["use"] == "left out" for note in notes):
        row["reason"] = "word: " + ", ".join(note["g2p"] for note in notes if note["use"] == "left out")
        return None
    ids = [0, *tokenize(row["phonemes"]), 0]
    durations, distance = align.place(ids, vocab, log_probs, audio, SAMPLE_RATE, log_rms, blank)
    row["phone_distance"] = round(float(distance), 4)
    if durations is None or distance > align.MAX_DISTANCE:
        row["reason"] = "align" if durations is None else f"phonemes: {distance:.3f}"
        return None
    row["labels_sha256"] = labels_sha256(ids, durations)
    return np.array(ids, np.int16), durations.astype(np.int16)


def relabel(source: Path, g2p: Path, dictionary: dict, out: Path, device: str = "cuda", aligner=None, shards: int | None = None,
            log=print) -> dict:
    """Write the set `out`: `source` with the phonemes of the G2P file `g2p`. `dictionary`: `g2p.words.load`. `shards`: only the first ones (a test).
    `aligner`: an `align.Aligner` (a test gives its own)."""
    from ..g2p.model import load_model
    from ..g2p.read import read_texts

    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve():
        raise ValueError("write the new set to another folder: the source set must not change")
    manifest = json.loads((source / "manifest.json").read_text())
    if "g2p" in manifest["settings"]["text"]:
        raise ValueError(f"{source} already has the phonemes of the G2P")
    data = Path(g2p).read_bytes()  # one read: a G2P that still trains writes a new file over this one
    text = {**manifest["settings"]["text"], "g2p": sha256(data), "margin": MARGIN, "worst": WORST}
    made = {**manifest["settings"], "text": text, "durations": align.settings()}
    names = manifest["shard_dirs"][:shards]

    def finished(name):
        path = out / name / "done.json"
        done = json.loads(path.read_text()) if path.is_file() else {}
        old = json.loads((source / name / "done.json").read_text())
        same = done.get("settings") == made and done.get("relabeled", {}).get("from_files") == old["files"]
        return done if same else None

    todo = [name for name in names if finished(name) is None]
    phonemes = {}
    if todo:
        out.mkdir(parents=True, exist_ok=True)
        copy = out / "g2p.safetensors"
        atomic_write(copy, data)
        rows = [r for name in todo for r in read_rows(source / name) if r["kept"]]
        began = time.time()
        found = read_texts(load_model(copy).to(device), [r["text"] for r in rows])
        phonemes = {r["id"]: p for r, p in zip(rows, found, strict=True)}
        log(json.dumps({"g2p": len(rows), "wall_s": round(time.time() - began, 1)}))
        aligner = aligner or align.Aligner(device)
    excluded = set(manifest["excluded_ids"])
    clips, hours, reasons, shard_sha = Counter(), Counter(), Counter(), {}
    for name in names:
        if name in todo:
            _shard(source / name, out / name, phonemes, aligner, dictionary, made, log)
        done = finished(name)
        shard_sha[str(done["shard"])] = sha256(json.dumps(done["files"], sort_keys=True))
        for row in read_rows(out / name):
            if row["kept"] and row["id"] not in excluded:
                clips[row["split"]] += 1
                hours[row["split"]] += row["seconds"] / 3600
            elif not row["kept"]:
                reasons[row["reason"].split(":")[0]] += 1
    result = {
        **{k: v for k, v in manifest.items() if k not in ("parts", "by_source")},
        "settings": made,
        "hours": round(sum(hours.values()), 4),
        "complete": manifest["complete"] and shards is None,
        "shards": len(names),
        "shard_dirs": names,
        "made_now": len(todo),
        "clips": dict(clips),
        "hours_by_split": {k: round(v, 4) for k, v in hours.items()},
        "refused": dict(reasons),
        "shard_sha256": shard_sha,
        "relabeled_from": {"set": source.name, "shard_sha256": manifest["shard_sha256"]},
    }
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    return result


def _shard(old: Path, new: Path, phonemes: dict[str, str], aligner, dictionary: dict, made: dict, log) -> None:
    began = time.time()
    if new.exists():
        shutil.rmtree(new)
    new.mkdir(parents=True)
    done, rows = json.loads((old / "done.json").read_text()), read_rows(old)
    audio, prosody = (np.load(old / f"{name}.npy", mmap_mode="r") for name in ("audio", "prosody"))
    ids, durations, at, words = [], [], 0, Counter()
    for row in rows:
        if not row["kept"]:
            continue
        wave = from_pcm(audio[slice(*row["audio"])])
        log_probs = aligner.log_probs(wave, SAMPLE_RATE)
        labels = relabel_clip(row, phonemes[row["id"]], wave, prosody[slice(*row["frames"]), 2], log_probs, aligner.vocab,
                              aligner.blank, dictionary)
        words.update(note["use"] for note in row.get("sounds", []))
        if labels is None:
            row["kept"] = False
            for key in ("audio", "tokens", "frames"):
                del row[key]
            continue
        ids.append(labels[0])
        durations.append(labels[1])
        row["tokens"] = [at, at + len(labels[0])]
        at += len(labels[0])
    hashes = {}
    for name, parts in (("ids", ids), ("durations", durations)):
        data = npy_bytes(np.concatenate(parts) if parts else np.zeros(0, np.int16))
        hashes[f"{name}.npy"] = sha256(data)
        atomic_write(new / f"{name}.npy", data)
    for name in ("audio", "prosody"):
        _link(old / f"{name}.npy", new / f"{name}.npy")
        hashes[f"{name}.npy"] = done["files"][f"{name}.npy"]
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    hashes["rows.jsonl"] = sha256(data)
    atomic_write(new / "rows.jsonl", data)
    kept = [r for r in rows if r["kept"]]
    fresh = {**done, "settings": made, "files": hashes, "kept": len(kept),
             "seconds": round(sum(r["seconds"] for r in kept), 3),
             "relabeled": {"from_files": done["files"], "words": dict(words)}}
    atomic_write(new / "done.json", json.dumps(fresh, indent=1, ensure_ascii=False).encode())
    log(json.dumps({"shard": new.name, "kept": len(kept), "of": done["kept"], "words": dict(words),
                    "wall_s": round(time.time() - began, 1)}))
