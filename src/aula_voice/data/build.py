"""Make the dataset: Kokoro `bf_emma` speech and its labels for each text of a text list.

The input is a JSONL text list, one object per line: `id` (unique), `text`, `source`, and an
optional `speed`. Without `speed`, a seeded rule puts 10% of the clips at 0.9 (the speed of
headings). The list is read in order, and the build stops when the kept clips reach `--hours`. So
a smaller `--hours` gives a prefix of a larger one, and a second run with a larger `--hours`
continues the first one.

For each text, in order:
1. refuse it if it is too close to the test set (aula's `projects/` cues) or a repeat of a text before it;
2. phonemize it as aula does, and tokenize it with Kokoro's table (at most 510 tokens);
3. run Kokoro: the audio and each token's duration; refuse clips outside 2-15 s;
4. screen it with Whisper: refuse it above 15% word error rate;
5. label it: pitch, voicing and energy at hop 300.

Output (in `--out`):
    clips/<id>.wav      the audio, 24 kHz, 32-bit float
    labels/<id>.npz     ids (with the pads), durations (student frames, 300 samples), prosody (frames, 3)
    journal.jsonl       one record per text, kept or refused, with the reason (the resume point)
    train.jsonl, validation.jsonl   the kept clips of the slice
    manifest.json       the settings, the pins, the counts, the throughput

Each clip's row has the SHA-256 of its text, of its ids and durations (`labels_sha256`), of its
prosody and of its audio. Only the text and the labels hashes are expected to be the same on every
machine: the audio and so the prosody are the same bytes on one machine and one device, but not
between the CPU and CUDA or between GPU models (see kokoro.py).
"""

import concurrent.futures
import hashlib
import io
import json
import multiprocessing
import os
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from ..config import Config
from ..text import phonemize, tokenize
from . import pins
from .kokoro import Kokoro
from .prosody import timed_prosody
from .screen import Whisper
from .testset import TestSet, normalize

SEED = 20261201
SLOW_SPEED = 0.9
SLOW_SHARE = 0.10
VALIDATION_SHARE = 0.03
MAX_WER = 0.15
FORMAT = 1
_c = Config()
# The settings of the audio and of the labels (not of the model).
AUDIO = {k: getattr(_c, k) for k in ("sample_rate", "hop", "n_fft", "f0_min", "f0_max", "pitch_reference_hz")}


def seeded_fraction(*parts) -> float:
    """A number in [0, 1) fixed by `parts` and the seed."""
    digest = hashlib.sha256(":".join(map(str, (SEED, *parts))).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def speed_of(row: dict) -> float:
    if row.get("speed") is not None:
        return float(row["speed"])
    return SLOW_SPEED if seeded_fraction("speed", row["id"]) < SLOW_SHARE else 1.0


def split_of(text: str) -> str:
    """By the text, not the id: the same text is never in both splits."""
    return "validation" if seeded_fraction("split", normalize(text)) < VALIDATION_SHARE else "train"


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def labels_sha256(ids, durations) -> str:
    return sha256(json.dumps({"ids": [int(i) for i in ids], "durations": [int(d) for d in durations]}))


def read_texts(path: Path) -> list[dict]:
    rows, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("id"), str) or not row["id"] or "/" in row["id"]:
            raise ValueError(f"line {number}: `id` must be a nonempty string without '/'")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"line {number}: `text` must be a nonempty string")
        if row["id"] in seen:
            raise ValueError(f"line {number}: id {row['id']!r} is used twice")
        seen.add(row["id"])
        rows.append(row)
    return rows


def read_journal(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    data = path.read_text(encoding="utf-8")
    lines = data.split("\n")
    for line in lines[:-1] if not data.endswith("\n") else lines:  # a cut last line is dropped
        if line.strip():
            records.append(json.loads(line))
    if not data.endswith("\n") and data:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return records


def atomic_write(path: Path, data: bytes):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


class Stats:
    def __init__(self, previous: dict | None = None):
        self.seconds = Counter(previous or {})

    def add(self, key, value):
        self.seconds[key] += value


def identity(args, testset: TestSet, kokoro: Kokoro) -> dict:
    """What makes the data: if it changes, the output folder is stale."""
    return {
        "format": FORMAT,
        "seed": SEED,
        "slow_speed": SLOW_SPEED,
        "slow_share": SLOW_SHARE,
        "validation_share": VALIDATION_SHARE,
        "max_wer": MAX_WER,
        "min_seconds": args.min_seconds,
        "max_seconds": args.max_seconds,
        "kokoro": {
            "repo": pins.KOKORO_REPO,
            "revision": pins.KOKORO_REVISION,
            "files": {k: v[1] for k, v in pins.KOKORO_FILES.items()},
        },
        "whisper": {"repo": pins.WHISPER_REPO, "revision": pins.WHISPER_REVISION},
        "audio": AUDIO,
        "testset": testset.origin,
        "device": kokoro.device,
    }


def build(args):
    started = time.time()
    out: Path = args.out
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    rows = read_texts(args.texts)
    testset = TestSet.from_aula(args.aula)
    if args.device == "cuda":
        import torch  # loads CUDA before ONNX Runtime does

        gpu = torch.cuda.get_device_name(0)
    else:
        gpu = None
    kokoro = Kokoro(args.kokoro, args.device)
    made = identity(args, testset, kokoro)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if state and state["identity"] != made:
        changed = sorted(k for k in made if made[k] != state["identity"].get(k))
        raise ValueError(f"{out} was made with other settings ({', '.join(changed)}); use a new folder")
    atomic_write(state_path, json.dumps({"identity": made, "stats": state.get("stats", {})}, indent=1).encode())
    stats = Stats(state.get("stats"))

    journal_path = out / "journal.jsonl"
    journal = read_journal(journal_path)
    for record, row in zip(journal, rows):
        if record["id"] != row["id"] or record["text_sha256"] != sha256(row["text"]):
            raise ValueError(f"the text list changed at {row['id']!r}: the journal does not match it; use a new folder")
    goal = args.hours * 3600
    kept = sum(r["seconds"] for r in journal if r["kept"])
    seen = {normalize(row["text"]) for row in rows[: len(journal)]}
    todo = rows[len(journal) :]
    print(
        json.dumps(
            {
                "texts": len(rows),
                "done": len(journal),
                "kept_hours": round(kept / 3600, 3),
                "goal_hours": args.hours,
                "gpu": gpu,
            }
        ),
        flush=True,
    )

    whisper = Whisper(args.device)
    workers = args.workers or max(1, (os.cpu_count() or 2) - 2)
    with (
        journal_path.open("a", encoding="utf-8") as stream,
        concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool,
    ):
        at = 0
        while kept < goal and at < len(todo):
            chunk = todo[at : at + args.batch]
            at += len(chunk)
            records, pending = [], []
            began = time.time()
            for row in chunk:
                record = {
                    "id": row["id"],
                    "source": row.get("source"),
                    "text_sha256": sha256(row["text"]),
                    "text": row["text"],
                    "kept": False,
                    "seconds": 0.0,
                }
                records.append(record)
                key = normalize(row["text"])
                if key in seen:
                    record["reason"] = "repeat"
                    continue
                seen.add(key)
                why = testset.match(row["text"])
                if why:
                    record["reason"] = "test set: " + why
                    continue
                phonemes = phonemize(row["text"])
                ids = tokenize(phonemes)
                if not ids or len(ids) > 510:
                    record["reason"] = f"tokens: {len(ids)}"
                    continue
                speed = speed_of(row)
                t = time.time()
                audio, kokoro_frames = kokoro(ids, speed)
                stats.add("kokoro", time.time() - t)
                seconds = len(audio) / kokoro_sample_rate()
                record.update(seconds=round(seconds, 4), speed=speed, tokens=len(ids))
                if not args.min_seconds <= seconds <= args.max_seconds:
                    record["reason"] = f"length: {seconds:.2f} s"
                    continue
                stats.add("kokoro_audio", seconds)
                frames = int(kokoro_frames.sum()) * 2
                pending.append(
                    (
                        record,
                        row,
                        phonemes,
                        [0, *ids, 0],
                        audio,
                        2 * kokoro_frames,
                        frames,
                        pool.submit(timed_prosody, audio, frames),
                    )
                )
            if pending:
                t = time.time()
                heard = whisper.screen([p[4] for p in pending], [p[1]["text"] for p in pending], kokoro_sample_rate())
                stats.add("whisper", time.time() - t)
                stats.add("whisper_audio", sum(p[0]["seconds"] for p in pending))
            t = time.time()
            for (record, row, phonemes, ids, audio, durations, frames, future), (transcript, wer) in zip(
                pending, heard if pending else []
            ):
                record.update(wer=round(wer, 4), heard=transcript)
                if wer > MAX_WER:
                    future.cancel()
                    record["reason"] = f"wer: {wer:.3f}"
                    continue
                labels, cpu = future.result()
                stats.add("prosody_cpu", cpu)
                stats.add("prosody_audio", record["seconds"])
                buffer = io.BytesIO()
                sf.write(buffer, audio, kokoro_sample_rate(), subtype="FLOAT", format="WAV")
                atomic_write(out / "clips" / f"{row['id']}.wav", buffer.getvalue())
                buffer = io.BytesIO()
                np.savez(buffer, ids=np.array(ids, np.int16), durations=durations.astype(np.int16), prosody=labels)
                atomic_write(out / "labels" / f"{row['id']}.npz", buffer.getvalue())
                record.update(
                    kept=True,
                    split=split_of(row["text"]),
                    phonemes=phonemes,
                    frames=frames,
                    labels_sha256=labels_sha256(ids, durations),
                    prosody_sha256=sha256(labels.tobytes()),
                    audio_sha256=sha256(audio.tobytes()),
                )
            stats.add("prosody_wait", time.time() - t)
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if record["kept"]:
                    kept += record["seconds"]
            stream.flush()
            os.fsync(stream.fileno())
            journal.extend(records)
            stats.add("wall", time.time() - began)
            atomic_write(state_path, json.dumps({"identity": made, "stats": dict(stats.seconds)}, indent=1).encode())
            print(
                json.dumps(
                    {
                        "done": len(journal),
                        "kept_hours": round(kept / 3600, 3),
                        "elapsed_s": round(time.time() - started),
                    }
                ),
                flush=True,
            )
    write_manifest(out, journal, goal, made, stats, gpu, workers)


def kokoro_sample_rate() -> int:
    return Config().sample_rate


def write_manifest(out: Path, journal: list[dict], goal: float, made: dict, stats: Stats, gpu, workers):
    """The splits and the manifest of the slice: the journal's prefix up to `goal` seconds kept."""
    rows = {"train": [], "validation": []}
    refused = Counter()
    total = 0.0
    used = 0
    for record in journal:
        if total >= goal:
            break
        used += 1
        if not record["kept"]:
            refused[record["reason"].split(":")[0]] += 1
            continue
        total += record["seconds"]
        rows[record["split"]].append(
            {
                "id": record["id"],
                "source": record["source"],
                "split": record["split"],
                "text": record["text"],
                "phonemes": record["phonemes"],
                "speed": record["speed"],
                "seconds": record["seconds"],
                "frames": record["frames"],
                "tokens": record["tokens"] + 2,
                "wer": record["wer"],
                "audio": f"clips/{record['id']}.wav",
                "labels": f"labels/{record['id']}.npz",
                "text_sha256": record["text_sha256"],
                "labels_sha256": record["labels_sha256"],
                "prosody_sha256": record["prosody_sha256"],
                "audio_sha256": record["audio_sha256"],
            }
        )
    for split, payload in rows.items():
        atomic_write(
            out / f"{split}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in payload).encode()
        )
    kept = rows["train"] + rows["validation"]
    s = stats.seconds
    rate = lambda audio, work: round(s[audio] / s[work], 2) if s[work] else None  # noqa: E731
    manifest = {
        "identity": made,
        "complete": total >= goal,
        "hours": round(total / 3600, 4),
        "goal_hours": goal / 3600,
        "texts_read": used,
        "clips": {k: len(v) for k, v in rows.items()},
        "hours_by_split": {k: round(sum(r["seconds"] for r in v) / 3600, 4) for k, v in rows.items()},
        "slow_clips": sum(r["speed"] != 1.0 for r in kept),
        "refused": dict(refused),
        "seconds": {
            "min": min((r["seconds"] for r in kept), default=None),
            "mean": round(total / max(len(kept), 1), 3),
            "max": max((r["seconds"] for r in kept), default=None),
        },
        "sha256": {
            split: sha256("".join(r["id"] + r["labels_sha256"] for r in payload)) for split, payload in rows.items()
        },
        "throughput": {
            "note": "seconds of audio per second of work, summed over every run into this folder",
            "kokoro": rate("kokoro_audio", "kokoro"),
            "whisper": rate("whisper_audio", "whisper"),
            "prosody_per_cpu": rate("prosody_audio", "prosody_cpu"),
            "pipeline": rate("prosody_audio", "wall"),
            "wall_hours": round(s["wall"] / 3600, 3),
        },
        "machine": {
            "gpu": gpu,
            "cpus": os.cpu_count(),
            "prosody_workers": workers,
            "python": platform.python_version(),
        },
    }
    atomic_write(out / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    print(json.dumps({k: manifest[k] for k in ("hours", "clips", "refused", "throughput")}), flush=True)
