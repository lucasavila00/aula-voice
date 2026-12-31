"""The new recordings of the sentence patterns, checked and joined to the set of today (docs/model.md, "The sentence patterns").

    python scripts/patterns_set.py --base <set> --part <build of the first part> [--part <the next one>] --dictionary <dictionary folder> \\
        --checked <folder of the checked part> --out data/george/full-148-patterns

`python -m aula_voice.data build` makes each part from its render, with the checks of the other sets. This script then does the following:

1. **The audio decides between two readings of a word,** as in `aula_voice.data.g2pset`. The other reading comes from the dictionary ("read",
   "live"). A clip with a word that the audio does not have is left out (reason `word`).
2. **The tag at the end of a sentence** ("..., you know.") must have the sound of a tag. `tag_sound` measures its pitch and its speed against
   the rest of its sentence, and `TAG` has the limits. They are the same for each tag. Reason `tag`.
3. **The splits.** The new clips train, but a share of them (`HELD_OUT`, chosen by the text) is the split `patterns`: no training reads it.
   The split `validation` is only that of the base.
4. `aula_voice.data.merge` puts the shards after those of the base, which are hard links. The new clips can have a newer text step.
"""

import argparse
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from aula_voice.data import g2pset, sound_times
from aula_voice.data.build import SAMPLE_RATE, atomic_write, from_pcm, labels_sha256, npy_bytes, read_rows, seeded_fraction, sha256
from aula_voice.data.merge import ALLOWED, merge
from aula_voice.data.phonevoice import _link
from aula_voice.data.testset import normalize
from aula_voice.g2p.sentences import TOKEN, WORDS, readings
from aula_voice.g2p.symbols import well_formed
from aula_voice.g2p.words import alike, load
from aula_voice.text import VOCAB, tokenize
import text_patterns_es
from text_patterns import KINDS, patterns, sentences, tag

# The limits of a tag against the rest of its sentence: its median pitch in semitones, and the length of its sounds. The last vowel of a
# sentence is long, so a tag of one or two sounds ("too") has no limit of length.
TAG = {"pitch_above": 1.0, "slower": 2.0, "sounds": 3}
HELD_OUT = {"tag at the end": 0.06, None: 0.022}
SYMBOL = {n: s for s, n in VOCAB.items()}
STOP, PAUSE = set(".!?…"), set(".!?…,;:—() \"“”-")
OCTAVE = 12 / math.log(2)


def tag_sounds(text: str, ids: np.ndarray, durations: np.ndarray, prosody: np.ndarray, language: str = "en") -> list[dict]:
    """For each sentence of `text` that ends with a tag: the tag, its time (ms), its pitch and its last pitch against the median of the rest of
    the sentence (semitones), and the length of its sounds against that of the rest."""
    symbols = [SYMBOL.get(int(i), "") for i in ids]
    ends = np.cumsum(durations)
    starts = ends - durations
    spans, first = [], 1
    for k in range(1, len(symbols)):
        if symbols[k] in STOP or k == len(symbols) - 1:
            if any(s and s not in PAUSE for s in symbols[first:k]):
                spans.append((first, k))
            first = k + 1
    said = sentences(text)
    if len(spans) != len(said):
        return []
    out = []
    for sentence, (a, b) in zip(said, spans):
        name = (text_patterns_es.tag if language == "es" else tag)(sentence)
        commas = [k for k in range(a, b) if symbols[k] == ","]
        if not name or not commas:
            continue
        cut = commas[-1]

        def part(low, high):
            keep = [k for k in range(low, high) if symbols[k] and symbols[k] not in PAUSE]
            frames = np.concatenate([np.arange(starts[k], ends[k]) for k in keep]) if keep else np.zeros(0, int)
            voiced = frames[prosody[frames, 1] > 0.5]
            sounds = sum(symbols[k] not in "ˈˌː" for k in keep)
            return prosody[voiced, 0] * OCTAVE, len(frames) / max(sounds, 1), sounds

        body, rate, _ = part(a, cut)
        pitch, own, sounds = part(cut + 1, b)
        if len(body) < 8 or len(pitch) < 3:
            continue
        out.append({"tag": name, "ms": int(ends[b - 1] - starts[cut + 1]) * 12.5, "pitch": round(float(np.median(pitch) - np.median(body)), 2),
                    "end": round(float(np.median(pitch[-4:]) - np.median(body)), 2), "slower": round(own / rate, 2),
                    "pause_ms": float(durations[cut]) * 12.5, "sounds": sounds})
    return out


def bad_tag(sound: dict) -> str | None:
    if sound["pitch"] > TAG["pitch_above"]:
        return "high"
    return "slow" if sound["slower"] > TAG["slower"] and sound["sounds"] >= TAG["sounds"] else None


def other_readings(text: str, phonemes: str, dictionary: dict) -> tuple[list[tuple[int, int, str]], set[int]]:
    """The places for `g2pset.fit`: each stressed word with another reading in the dictionary, and each word that is not in it."""
    tokens = [m for m in TOKEN.finditer(text) if m.lastgroup in WORDS]
    ours = g2pset._WORD.findall(phonemes)
    if len(tokens) != len(ours):
        return [], set()
    places, unknown = [], g2pset.unknown(text, phonemes, dictionary)
    for n, (token, sound) in enumerate(zip(tokens, ours, strict=True)):
        if token.lastgroup != "word" or "ˈ" not in sound:
            continue
        others = []
        for r in readings(token.group(0), dictionary):
            if "ˈ" in r and " " not in r and well_formed(r) and not alike(r, sound) and not any(alike(r, o) for o in others):
                others.append(r)
        places += [(n, n + 1, r) for r in others or ([sound] if n in unknown else [])]
    return places, unknown


def same_pitch(base: dict, new: dict) -> dict:
    """The pitch settings of the base for the new part. The hyphen is now a pause in the rule of the voicing. The base has the labels of a
    space at that place, and a space is a pause too, so the labels are the same."""
    pause = new["voicing"]["pause"].replace("-", "")
    if {**new, "voicing": {**new["voicing"], "pause": pause}} != base:
        raise ValueError("the new recordings have other pitch labels than the base")
    return base


def check(part: Path, dictionary: dict, aligner, out: Path, number: int, name: str, settings: dict, log) -> dict:
    """One shard of a build, checked: its new folder in `out`."""
    from aula_voice.g2p.front import inputs

    old, new = part / name, out / "shards" / f"{number:05d}"
    done, rows = json.loads((old / "done.json").read_text()), read_rows(old)
    want = {"settings": settings, "from": done["files"], "tag": TAG, "held_out": {str(k): v for k, v in HELD_OUT.items()}}
    if (new / "done.json").is_file() and json.loads((new / "done.json").read_text()).get("checked") == want:
        return json.loads((new / "done.json").read_text())
    if new.exists():
        shutil.rmtree(new)  # a shard with other limits, or a stop
    new.mkdir(parents=True)
    audio, prosody, ids, durations = (np.load(old / f"{n}.npy", mmap_mode="r") for n in ("audio", "prosody", "ids", "durations"))
    kept = [r for r in rows if r["kept"]]
    said = {r["id"]: " ".join(found) for r, found in zip(kept, inputs([r["text"] for r in kept], "en"), strict=True)}
    new_ids, new_durations, at, words = [], [], 0, Counter()
    for row in kept:
        mine, times, curves = ids[slice(*row["tokens"])], durations[slice(*row["tokens"])], prosody[slice(*row["frames"])]
        places, unknown = other_readings(said[row["id"]], row["phonemes"], dictionary)
        if places:
            wave = from_pcm(audio[slice(*row["audio"])])
            probabilities = aligner.log_probs(wave, SAMPLE_RATE)
            fits = g2pset.fit(probabilities, aligner.vocab, row["phonemes"], places, aligner.blank)
            best = {}  # the best other reading of each word
            for place, found in zip(places, fits or []):
                if place[0] not in best or found[1] < best[place[0]][1][1]:
                    best[place[0]] = (place, found)
            text, notes = g2pset.choose(row["phonemes"], [p for p, _ in best.values()], [f for _, f in best.values()], unknown)
            words.update(note["use"] for note in notes)
            row["sounds"] = [{"g2p": n["g2p"], "dictionary": n["misaki"], "fit": n["fit"], "use": n["use"].replace("misaki", "dictionary")} for n in notes]
            if fits is None or any(n["use"] == "left out" for n in notes):
                row["reason"] = "word: " + ", ".join(n["g2p"] for n in notes if n["use"] == "left out")
            elif text != row["phonemes"]:
                row["phonemes"] = text
                mine = np.array([0, *tokenize(text), 0], np.int16)
                times, distance = sound_times.place(mine, aligner.vocab, probabilities, wave, SAMPLE_RATE, curves[:, 2], aligner.blank)
                row["phone_distance"] = round(float(distance), 4)
                if times is None or distance > sound_times.MAX_DISTANCE:
                    row["reason"] = f"phonemes: {distance:.3f}"
        if "reason" not in row:
            row["tags"] = tag_sounds(row["text"], mine, times, curves)
            wrong = [w for t in row["tags"] if (w := bad_tag(t))]
            if wrong:
                row["reason"] = "tag: " + wrong[0]
        row["patterns"] = [k for k in KINDS if k in patterns(row["text"])]
        if "reason" in row:
            row["kept"] = False
            for key in ("audio", "tokens", "frames"):
                del row[key]
            continue
        share = HELD_OUT["tag at the end"] if "tag at the end" in row["patterns"] else HELD_OUT[None]
        row["split"] = "patterns" if seeded_fraction("patterns", normalize(row["text"])) < share else "train"
        row["tokens"], row["labels_sha256"] = [at, at + len(mine)], labels_sha256(mine, times)
        at += len(mine)
        new_ids.append(np.asarray(mine, np.int16))
        new_durations.append(np.asarray(times, np.int16))
    files = {"ids.npy": npy_bytes(np.concatenate(new_ids)), "durations.npy": npy_bytes(np.concatenate(new_durations)),
             "rows.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()}
    for file, content in files.items():
        atomic_write(new / file, content)
    for file in ("audio.npy", "prosody.npy"):
        _link(old / file, new / file)
    left = [r for r in rows if r["kept"]]
    fresh = {**done, "shard": number, "settings": settings, "files": {**done["files"], **{f: sha256(c) for f, c in files.items()}}, "kept": len(left),
             "seconds": round(sum(r["seconds"] for r in left), 3), "refused": dict(Counter(re.split("[:]", r["reason"])[0] for r in rows if not r["kept"])),
             "checked": want}
    atomic_write(new / "done.json", json.dumps(fresh, indent=1, ensure_ascii=False).encode())
    log(json.dumps({"shard": number, "of": len(rows), "kept": len(left), "refused": fresh["refused"], "words": dict(words)}))
    return fresh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "dictionary", "checked", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--part", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    dictionary, aligner = load(args.dictionary), sound_times.Aligner(args.device)
    manifests = [json.loads((p / "manifest.json").read_text()) for p in args.part]
    settings = {**manifests[0]["settings"], "text": {**manifests[0]["settings"]["text"], "margin": g2pset.MARGIN, "worst": g2pset.WORST},
                "pitch": same_pitch(json.loads((args.base / "manifest.json").read_text())["settings"]["pitch"], manifests[0]["settings"]["pitch"])}
    number, dones = 0, []
    for part, manifest in zip(args.part, manifests):
        if not manifest["complete"] or manifest["excluded_ids"]:
            raise ValueError(f"{part} is not finished, or it has clips that are too close to the test set")
        for name in manifest["shard_dirs"]:
            dones.append(check(part, dictionary, aligner, args.checked, number, name, settings, lambda s: print(s, flush=True)))
            number += 1
    names = [f"shards/{n:05d}" for n in range(number)]
    clips, hours, refused = Counter(), Counter(), Counter()
    for name in names:
        for row in read_rows(args.checked / name):
            if row["kept"]:
                clips[row["split"]] += 1
                hours[row["split"]] += row["seconds"] / 3600
            else:
                refused[row["reason"].split(":")[0]] += 1
    manifest = {**manifests[0], "settings": settings, "hours": round(sum(hours.values()), 4), "shards": number, "shard_dirs": names, "made_now": number,
                "clips": dict(clips), "hours_by_split": {k: round(v, 4) for k, v in hours.items()}, "refused": dict(refused), "by_source": {},
                "shard_sha256": {str(n): sha256(json.dumps(d["files"], sort_keys=True)) for n, d in enumerate(dones)}}
    atomic_write(args.checked / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    result = merge(args.base, [args.checked], args.out, allowed=(*ALLOWED, "text"))
    atomic_write(args.out / "g2p.safetensors", (args.base / "g2p.safetensors").read_bytes())
    print(json.dumps({"set": str(args.out), "clips": result["clips"], "hours": result["hours_by_split"], "new": dict(clips), "refused": dict(refused)}))


if __name__ == "__main__":
    main()
