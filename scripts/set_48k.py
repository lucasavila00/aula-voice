"""George's set at 48 kHz: the teacher speaks the texts of a 24 kHz set again (docs/model.md). scripts/george_48k.sh runs these steps.

    python scripts/set_48k.py texts --base <24 kHz set> --work <folder>
    python scripts/set_48k.py check --base <24 kHz set> --work <folder>
    python scripts/set_48k.py make  --base <24 kHz set> --work <folder> --out <48 kHz set> [--device cpu]

`texts` writes `texts.jsonl`, the text list of the render: the clips of the split `validation`, those of `patterns`, then those of `train` in a
mixed order. So the first shards are a small set of their own. It also writes `check.jsonl`: 25 of the clips, for `check`.

The seed of a text is its id, so a new take is almost always the stored one. But the rounding depends on the other texts of the batch, and
a take can leave the stored one in the middle. `difference` compares the two at 24 kHz:

- **The same take** keeps its labels. A frame is 12.5 ms at both rates.
- **A new take** gets new labels, with the phonemes of the stored clip: Whisper, the forced alignment, the pitch and the tags, with the limits of
  `aula_voice.data.build` and of `patterns_set.py`. A new take is left out if it has a word with two readings (`sounds` of its row): the
  stored reading is that of the old take.

`make` turns each finished shard of the render into a shard of the set, and then deletes the audio of that shard of the render: the disk never holds
all the audio twice. It can run while the render runs, and it resumes after a stop. The manifest names the shards that are made, so a training can
use a part of the set. `complete` says if it has them all.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from aula_voice.data import ming
from aula_voice.data.build import SAMPLE_RATE, atomic_write, from_pcm, labels_sha256, npy_bytes, read_rows, sha256, to_pcm
from aula_voice.data.screen import refused
from aula_voice.data.teacher import MingTools
from aula_voice.rate import half_rate
from patterns_set import bad_tag, tag_sounds

AUDIO = {"sample_rate": 48000, "hop": 600, "n_fft": 2400}
BLOCK = SAMPLE_RATE // 8
SAME_DB = -10.0  # takes that go on together are below -15 dB in almost all clips; takes that part are above 0 dB
MAX_SECONDS = 20.0  # as in the 24 kHz set
CHECK = {"longest": 3, "base": 12, "patterns": 10}


def difference(stored: np.ndarray, new: np.ndarray) -> float:
    """How far a take is from the stored clip, both at 24 kHz: the loudest eighth of a second of the difference, in dB against the clip."""
    n = min(len(stored), len(new))
    error = np.pad((stored[:n] - new[:n]) ** 2, (0, -n % BLOCK)).reshape(-1, BLOCK).mean(1)
    return float(10 * np.log10(error.max() / np.mean(stored**2) + 1e-12))


class Base:
    """The clips of the 24 kHz set, by id."""

    def __init__(self, root: Path):
        self.root, self.manifest = root, json.loads((root / "manifest.json").read_text())
        self.rows, self.exact_words = {}, {}
        excluded = set(self.manifest["excluded_ids"])
        for name in self.manifest["shard_dirs"]:
            self.exact_words[name] = json.loads((root / name / "done.json").read_text())["settings"].get("exact_words", 0)
            for row in read_rows(root / name):
                if row["kept"] and row["id"] not in excluded:
                    self.rows[row["id"]] = (name, row)

    def arrays(self, clip_id: str) -> tuple[dict, dict]:
        name, row = self.rows[clip_id]
        spans = {"audio": "audio", "ids": "tokens", "durations": "tokens", "prosody": "frames"}
        return row, {k: np.load(self.root / name / f"{k}.npy", mmap_mode="r")[slice(*row[span])] for k, span in spans.items()}


def write_texts(base: Base, work: Path):
    parts = {split: [] for split in ("validation", "patterns", "train")}
    for _, row in base.rows.values():
        parts[row["split"]].append({"id": row["id"], "text": row["text"], "source": row["source"]})
    mixed = random.Random(157)
    for rows in parts.values():
        mixed.shuffle(rows)
    longest = sorted(base.rows, key=lambda i: -base.rows[i][1]["seconds"])[:CHECK["longest"]]
    rest = [r for r in parts["train"] if r["id"] not in longest]
    pattern = [r for r in rest if r["source"].startswith("pattern")]
    other = [r for r in rest if not r["source"].startswith("pattern")]
    check = [r for rows in parts.values() for r in rows if r["id"] in longest]
    check += other[:CHECK["base"]] + pattern[:CHECK["patterns"]]
    for name, rows in (("texts", [r for rows in parts.values() for r in rows]), ("check", check)):
        atomic_write(work / f"{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
        print(json.dumps({name: len(rows), "hours": round(sum(base.rows[r["id"]][1]["seconds"] for r in rows) / 3600, 2)}))


def check(base: Base, work: Path):
    """The takes of `check.jsonl` against the stored clips, one line each."""
    directory, same = ming.shard_dir(work / "render-check", 0), 0
    rows = ming.read_rows(work / "check.jsonl")
    for index, text in enumerate(rows):
        full, meta = ming.read_clip(directory, index)
        new, stored = half_rate(torch.from_numpy(full)).numpy(), from_pcm(base.arrays(text["id"])[1]["audio"])
        n = min(len(new), len(stored))
        far = difference(stored, new)
        is_same = frames_of(full) * AUDIO["hop"] == 2 * len(stored) and far < SAME_DB
        same += is_same
        power = np.abs(np.fft.rfft(full)) ** 2
        high = 10 * np.log10(power[len(power) // 2 :].sum() / power.sum())
        print(f"{'same' if is_same else 'NEW '} {text['id']:28} {len(stored) / SAMPLE_RATE:6.2f} s, now {meta['seconds']:6.2f} s, correlation "
              f"{np.corrcoef(stored[:n], new[:n])[0, 1]:.4f}, difference {far:6.1f} dB, above 12 kHz {high:6.1f} dB")
    print(f"{same} of {len(rows)} takes are the stored ones")


def frames_of(full: np.ndarray) -> int:
    return -(-len(full) // AUDIO["hop"])


def new_labels(row: dict, ids: np.ndarray, audio: np.ndarray, exact_words: int, tools: MingTools) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """The fields, the durations and the prosody of a new take. A "reason" in the fields leaves it out."""
    if row.get("sounds"):
        return {"reason": "readings"}, None, None
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        return {"reason": "length"}, None, None
    audio, durations, found = tools.label(audio, ids[1:-1].tolist())
    if durations is None:
        return found, None, None
    prosody = tools.prosody(audio, len(audio) // 300).result()[0]
    heard, compared = tools.screen([audio], [row["text"]])[0]
    found.update(heard=heard, wer=round(compared["errors"] / max(compared["words"], 1), 4), errors=compared["errors"], words=compared["words"])
    if refused(compared["errors"], compared["words"], exact_words):
        found["reason"] = f"wer: {found['wer']}"
    elif any(bad_tag(t) for t in tag_sounds(row["text"], ids, durations, prosody)):
        found["reason"] = "tag"
    return found, durations, prosody


def make_shard(base: Base, render: Path, out: Path, number: int, tools: MingTools) -> dict:
    """Shard `number` of the set, from the same shard of the render."""
    clips = json.loads((render / "done.json").read_text())["texts"]
    parts, rows, at, takes = {k: [] for k in ("audio", "ids", "durations", "prosody")}, [], Counter(), Counter()
    for index in range(clips):
        full, meta = ming.read_clip(render, index)
        row, stored = base.arrays(meta["id"])
        row = {k: v for k, v in row.items() if k not in ("audio", "tokens", "frames")}
        ids, durations, prosody = stored["ids"], stored["durations"], stored["prosody"]
        frames = frames_of(full)
        full = np.pad(full, (0, frames * AUDIO["hop"] - len(full)))
        audio = half_rate(torch.from_numpy(full)).numpy()
        far = difference(from_pcm(stored["audio"]), audio)
        row.update(seconds=frames * AUDIO["hop"] / AUDIO["sample_rate"], difference_db=round(far, 1), take="same")
        if meta["nan"]:
            row["reason"] = "nan"
        elif len(audio) != len(stored["audio"]) or far >= SAME_DB:
            found, durations, prosody = new_labels(row, ids, audio, base.exact_words[base.rows[meta["id"]][0]], tools)
            row.update(found, take="new")
        takes[row["take"]] += 1
        rows.append(row)
        if "reason" in row:
            row["kept"] = False
            continue
        values = {"audio": to_pcm(full), "ids": np.asarray(ids, np.int16), "durations": np.asarray(durations, np.int16), "prosody": prosody}
        for span, key in (("audio", "audio"), ("tokens", "ids"), ("frames", "prosody")):
            row[span] = [at[span], at[span] + len(values[key])]
            at[span] += len(values[key])
        for key, value in values.items():
            parts[key].append(value)
        row.update(labels_sha256=labels_sha256(ids, durations), prosody_sha256=sha256(np.ascontiguousarray(prosody).tobytes()),
                   audio_sha256=sha256(values["audio"].tobytes()))
    directory = out / "shards" / f"{number:05d}"
    directory.mkdir(parents=True, exist_ok=True)
    files = {f"{k}.npy": npy_bytes(np.concatenate(v)) for k, v in parts.items()}
    files["rows.jsonl"] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    for name, data in files.items():
        atomic_write(directory / name, data)
    left_out = Counter(r["reason"].split(":")[0] for r in rows if not r["kept"])
    done = {"shard": number, "takes": dict(takes), "refused": dict(left_out), "files": {k: sha256(v) for k, v in files.items()}}
    atomic_write(directory / "done.json", json.dumps(done, indent=1).encode())
    return done


def make(base: Base, work: Path, out: Path, tools: MingTools):
    render = work / "render"
    total = -(-len(base.rows) // ming.SHARD_SIZE)
    names, clips, hours, left_out, takes, hashes, made = [], Counter(), Counter(), Counter(), Counter(), {}, None
    for number in range(total):
        source, directory = ming.shard_dir(render, number), out / "shards" / f"{number:05d}"
        if not (source / "done.json").is_file():
            break
        made = json.loads((source / "done.json").read_text())["settings"]
        if not (directory / "done.json").is_file():
            print(json.dumps({k: v for k, v in make_shard(base, source, out, number, tools).items() if k != "files"}), flush=True)
        for clip in source.glob("*.npy"):
            clip.unlink()
        done = json.loads((directory / "done.json").read_text())
        names.append(f"shards/{number:05d}")
        hashes[str(number)] = sha256(json.dumps(done["files"], sort_keys=True))
        left_out.update(done["refused"])
        takes.update(done["takes"])
        for row in read_rows(directory):
            if row["kept"]:
                clips[row["split"]] += 1
                hours[row["split"]] += row["seconds"] / 3600
    if not names:
        raise SystemExit(f"{render} has no finished shard")
    old = base.manifest["settings"]
    settings = {**old, "audio": {**old["audio"], **AUDIO}, "teacher": made}
    manifest = {"settings": settings, "testset": base.manifest["testset"], "from": base.root.name, "complete": len(names) == total,
                "shards": len(names), "shard_dirs": names, "clips": dict(clips), "hours": round(sum(hours.values()), 4),
                "hours_by_split": {k: round(v, 4) for k, v in hours.items()}, "takes": dict(takes), "refused": dict(left_out),
                "excluded_ids": [], "shard_sha256": hashes}
    atomic_write(out / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    atomic_write(out / "g2p.safetensors", (base.root / "g2p.safetensors").read_bytes())
    print(json.dumps({k: manifest[k] for k in ("complete", "shards", "clips", "hours", "takes", "refused")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("texts", "check", "make"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rmvpe", type=Path, default=Path("data/rmvpe"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    base = Base(args.base)
    if args.step == "texts":
        write_texts(base, args.work)
    elif args.step == "check":
        check(base, args.work)
    else:
        make(base, args.work, args.out, MingTools(args.work / "render", args.base / "g2p.safetensors", args.device, rmvpe_dir=args.rmvpe))


if __name__ == "__main__":
    main()
