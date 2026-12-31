"""The sets at 48 kHz of the voices that Ming teaches: George (English) and Jorge (Spanish). See docs/model.md. scripts/ming_48k.sh runs these steps.

    python scripts/set_48k.py texts --base <set at 24 kHz> --work <folder>
    python scripts/set_48k.py add   --base <set at 24 kHz> --list <texts.jsonl> --aula <aula clone> --work <folder of its own>
    python scripts/set_48k.py check --base <set at 24 kHz> --work <folder>
    python scripts/set_48k.py make  --base <set at 24 kHz> --work <folder> [--work <the folder of `add`>] --g2p <g2p.safetensors> --out <set>

The base gives the language, the texts and the splits:

- **A set that Ming spoke** (George). The seed of a text is its id, so a new take is almost always the stored one. But the rounding depends on the
  other texts of the batch, and a take can leave the stored one in the middle. `difference` compares the two at 24 kHz. The same take keeps its
  labels: a frame is 12.5 ms at both rates. A new take gets new labels, with the phonemes of the stored clip. It is left out if it has a word with
  two readings (`sounds` of its row): the stored reading is that of the old take.
- **A set of another teacher** (Dora, for Jorge). Only the texts and the splits stay. Each take is new, and its phonemes are those of `--g2p`.

New labels are Whisper, the forced alignment, the pitch and the tags, with the limits of `aula_voice.data.build` and of `patterns_set.py`.

`texts` writes `texts.jsonl`, the text list of the render: the clips of the split `validation`, those of `patterns`, then those of `train` in a
mixed order. So the first shards are a small set of their own. `said` is what the teacher reads (aula_voice.data.said). With a base that Ming spoke
it also writes `check.jsonl`: 25 of the clips, for `check`.

`add` writes the list of new texts, for a render of its own. It leaves out a text that the base has, and one that is too close to the test set
or to a validation clip. A share of the others (`HELD_OUT` of patterns_set.py) is the split `patterns`, which no training reads.

`make` turns each finished shard of the renders into a shard of the set. It can run while a render runs, and it resumes after a stop. The manifest
names the shards that are made, so a training can use a part of the set. `complete` says if it has them all. The renders stay: delete them when the
set is good. A shard that is made stays: to make new labels, write to a new folder.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from aula_voice.data import build, ming
from aula_voice.data.build import SAMPLE_RATE, atomic_write, from_pcm, labels_sha256, npy_bytes, read_rows, seeded_fraction, sha256, to_pcm
from aula_voice.data.said import clean, said, words
from aula_voice.data.screen import refused
from aula_voice.data.teacher import MingTools
from aula_voice.data.testset import TestSet, normalize
from aula_voice.rate import half_rate
from patterns_set import HELD_OUT, bad_tag, tag_sounds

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
        self.language = self.manifest["settings"].get("language", "en-GB")
        self.same_voice = self.manifest["settings"].get("teacher", {}).get("voice") == ming.VOICE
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


def write_list(path: Path, rows: list[dict], language: str):
    """The text list of a render. The teacher of George reads the text as it is written."""
    if language != "en-GB":
        for row in rows:
            row["text"] = clean(row["text"])
        short = [r["text"] for r in rows]
        rows = [{**row, "spoken": w, "said": s} for row, w, s in zip(rows, words(short, language[:2]), said(short, language[:2]), strict=True)]
    atomic_write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    print(json.dumps({"list": path.name, "texts": len(rows), "splits": Counter(r.get("split") for r in rows)}))


def write_texts(base: Base, work: Path):
    parts = {split: [] for split in ("validation", "patterns", "train")}
    for name, row in base.rows.values():
        parts[row["split"]].append({"id": row["id"], "text": row["text"], "source": row["source"], "split": row["split"],
                                    "exact_words": base.exact_words[name] if base.same_voice else 2})
    mixed = random.Random(157)
    for rows in parts.values():
        mixed.shuffle(rows)
    write_list(work / "texts.jsonl", [r for rows in parts.values() for r in rows], base.language)
    if not base.same_voice:
        return
    longest = sorted(base.rows, key=lambda i: -base.rows[i][1]["seconds"])[:CHECK["longest"]]
    rest = [r for r in parts["train"] if r["id"] not in longest]
    pattern = [r for r in rest if r["source"].startswith("pattern")]
    other = [r for r in rest if not r["source"].startswith("pattern")]
    check = [r for rows in parts.values() for r in rows if r["id"] in longest]
    check += other[:CHECK["base"]] + pattern[:CHECK["patterns"]]
    write_list(work / "check.jsonl", check, base.language)


def write_added(base: Base, texts: Path, aula: Path, work: Path):
    """The list of new texts: each has `id`, `text`, `source` and its `patterns`."""
    known = {normalize(row["text"]) for _, row in base.rows.values()}
    far = [TestSet.from_aula(aula), TestSet([row["text"] for _, row in base.rows.values() if row["split"] == "validation"])]
    out, why = [], Counter()
    for row in ming.read_rows(texts):
        key = normalize(row["text"])
        reason = "repeat" if key in known else "test" if any(t.match(row["text"]) for t in far) else None
        why[reason or "new"] += 1
        if reason is None:
            known.add(key)
            share = HELD_OUT["tag at the end"] if "tag at the end" in row["patterns"] else HELD_OUT[None]
            out.append({**row, "split": "patterns" if seeded_fraction("patterns", key) < share else "train", "exact_words": 2})
    print(json.dumps(why))
    mixed = random.Random(157)
    mixed.shuffle(out)
    write_list(work / "texts.jsonl", sorted(out, key=lambda r: r["split"]), base.language)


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


def new_labels(row: dict, ids: np.ndarray, audio: np.ndarray, tools: MingTools) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """The fields, the durations and the prosody of a new take. A "reason" in the fields leaves it out."""
    if row.get("sounds"):
        return {"reason": "readings"}, None, None
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        return {"reason": "length"}, None, None
    audio, durations, found = tools.label(audio, ids[1:-1].tolist())
    if durations is None:
        return found, None, None
    prosody = tools.prosody(audio, len(audio) // 300).result()[0]
    if any(bad_tag(t) for t in tag_sounds(row["text"], ids, durations, prosody, tools.short)):
        found["reason"] = "tag"
    return found, durations, prosody


def screen(clips: list[dict], tools: MingTools):
    """Whisper on the new takes: it must hear the words of the text, as written or as the voice says them."""
    for at in range(0, len(clips), tools.batch):
        part = clips[at : at + tools.batch]
        heard = tools.screen([c["audio"] for c in part], [c["row"]["text"] for c in part])
        for clip, (text, compared) in zip(part, heard, strict=True):
            row = clip["row"]
            if row.get("spoken"):
                compared = min(compared, tools.compare(row["spoken"], text), key=lambda c: c["errors"])
            row.update(heard=text, wer=round(compared["errors"] / max(compared["words"], 1), 4), errors=compared["errors"], words=compared["words"])
            if refused(compared["errors"], compared["words"], clip["exact_words"]):
                row["reason"] = f"wer: {row['wer']}"


def make_shard(base: Base, texts: list[dict], render: Path, directory: Path, number: int, tools: MingTools) -> dict:
    """Shard `number` of the set, from the takes of `texts` in the folder `render`."""
    parts, clips, at, takes = {k: [] for k in ("audio", "ids", "durations", "prosody")}, [], Counter(), Counter()
    spoken = [None] * len(texts) if base.same_voice else [runs[0] for runs in tools.tokens([t["text"] for t in texts])]
    for index, (text, said_now) in enumerate(zip(texts, spoken, strict=True)):
        full, meta = ming.read_clip(render, index)
        if meta["id"] != text["id"]:
            raise SystemExit(f"{render} is the render of another list: it has {meta['id']} at the place of {text['id']}")
        frames = frames_of(full)
        full = np.pad(full, (0, frames * AUDIO["hop"] - len(full)))
        audio = half_rate(torch.from_numpy(full)).numpy()
        same, stored = False, None
        if said_now is None:
            row, stored = base.arrays(meta["id"])
            row = {k: v for k, v in row.items() if k not in ("audio", "tokens", "frames")}
            far = difference(from_pcm(stored["audio"]), audio)
            same = len(audio) == len(stored["audio"]) and far < SAME_DB
            row["difference_db"] = round(far, 1)
        else:
            row = {**{k: v for k, v in text.items() if k != "exact_words"}, "kept": True, "speed": 1.0, "seed": meta["seed"], "phonemes": said_now["phonemes"],
                   "text_sha256": sha256(text["text"])}
            stored = {"ids": np.array([0, *said_now["ids"], 0])}
        row.update(seconds=frames * AUDIO["hop"] / AUDIO["sample_rate"], take="same" if same else "new", clipped=int((np.abs(full) >= 1).sum()))
        clip = {"row": row, "full": full, "audio": audio, "exact_words": text["exact_words"], "ids": stored["ids"]}
        if meta["nan"]:
            row["reason"] = "nan"
        elif same:
            clip.update(durations=stored["durations"], prosody=stored["prosody"])
        else:
            found, clip["durations"], clip["prosody"] = new_labels(row, stored["ids"], audio, tools)
            row.update(found)
        takes[row["take"]] += 1
        clips.append(clip)
    screen([c for c in clips if "reason" not in c["row"] and c["row"]["take"] == "new"], tools)
    for clip in clips:
        row = clip["row"]
        if "reason" in row:
            row["kept"] = False
            continue
        ids, durations, prosody = clip["ids"], clip["durations"], clip["prosody"]
        values = {"audio": to_pcm(clip["full"]), "ids": np.asarray(ids, np.int16), "durations": np.asarray(durations, np.int16), "prosody": prosody}
        for span, key in (("audio", "audio"), ("tokens", "ids"), ("frames", "prosody")):
            row[span] = [at[span], at[span] + len(values[key])]
            at[span] += len(values[key])
        for key, value in values.items():
            parts[key].append(value)
        row.update(labels_sha256=labels_sha256(ids, durations), prosody_sha256=sha256(np.ascontiguousarray(prosody).tobytes()),
                   audio_sha256=sha256(values["audio"].tobytes()))
    directory.mkdir(parents=True, exist_ok=True)
    rows = [c["row"] for c in clips]
    files = {f"{k}.npy": npy_bytes(np.concatenate(v)) for k, v in parts.items()}
    files["rows.jsonl"] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    for name, data in files.items():
        atomic_write(directory / name, data)
    left_out = Counter(r["reason"].split(":")[0] for r in rows if not r["kept"])
    done = {"shard": number, "takes": dict(takes), "refused": dict(left_out), "files": {k: sha256(v) for k, v in files.items()}}
    atomic_write(directory / "done.json", json.dumps(done, indent=1).encode())
    return done


def make(base: Base, works: list[Path], out: Path, tools: MingTools, g2p: Path):
    """The set of the finished shards of each folder of `works`. The shards of a folder come after all those of the folder before it."""
    names, clips, hours, left_out, takes, hashes, made, first = [], Counter(), Counter(), Counter(), Counter(), {}, None, 0
    for work in works:
        texts = ming.read_rows(work / "texts.jsonl")
        for part in range(-(-len(texts) // ming.SHARD_SIZE)):
            number, source = first + part, ming.shard_dir(work / "render", part)
            directory = out / "shards" / f"{number:05d}"
            if not (source / "done.json").is_file():
                continue
            made = json.loads((source / "done.json").read_text())["settings"]
            if not (directory / "done.json").is_file():
                chosen = texts[part * ming.SHARD_SIZE : (part + 1) * ming.SHARD_SIZE]
                done = make_shard(base, chosen, source, directory, number, tools)
                print(json.dumps({k: v for k, v in done.items() if k != "files"}), flush=True)
            done = json.loads((directory / "done.json").read_text())
            names.append(f"shards/{number:05d}")
            hashes[str(number)] = sha256(json.dumps(done["files"], sort_keys=True))
            left_out.update(done["refused"])
            takes.update(done["takes"])
            for row in read_rows(directory):
                if row["kept"]:
                    clips[row["split"]] += 1
                    hours[row["split"]] += row["seconds"] / 3600
        first += -(-len(texts) // ming.SHARD_SIZE)
    if not names:
        raise SystemExit(f"{works[0]} has no finished shard")
    settings = base.manifest["settings"]
    if not base.same_voice:
        settings = {**build.settings(0.0, MAX_SECONDS, ming.SHARD_SIZE, language=base.language, teacher=tools.settings()), "text": tools.text}
    settings = {**settings, "audio": {**settings["audio"], **AUDIO}, "teacher": made if base.same_voice else {**settings["teacher"], **made}}
    manifest = {"settings": settings, "testset": base.manifest["testset"], "from": base.root.name, "complete": len(names) == first,
                "shards": len(names), "shard_dirs": names, "clips": dict(clips), "hours": round(sum(hours.values()), 4),
                "hours_by_split": {k: round(v, 4) for k, v in hours.items()}, "takes": dict(takes), "refused": dict(left_out),
                "excluded_ids": [], "shard_sha256": hashes}
    atomic_write(out / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    atomic_write(out / "g2p.safetensors", g2p.read_bytes())
    print(json.dumps({k: manifest[k] for k in ("complete", "shards", "clips", "hours", "takes", "refused")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("texts", "add", "check", "make"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, action="append", help="`make` takes more than one")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", type=Path, help="the new texts of `add`")
    parser.add_argument("--aula", type=Path, help="a clone of aula: its projects/ are the test set of `add`")
    parser.add_argument("--g2p", type=Path, help="the G2P of new phonemes. Default: that of the base")
    parser.add_argument("--rmvpe", type=Path, default=Path("data/rmvpe"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    base, work = Base(args.base), args.work[0]
    if args.step == "texts":
        write_texts(base, work)
    elif args.step == "add":
        write_added(base, args.list, args.aula, work)
    elif args.step == "check":
        check(base, work)
    else:
        g2p = args.g2p or args.base / "g2p.safetensors"
        make(base, args.work, args.out, MingTools(work / "render", g2p, args.device, rmvpe_dir=args.rmvpe, language=base.language), g2p)


if __name__ == "__main__":
    main()
