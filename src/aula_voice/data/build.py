"""Make the data on demand: Kokoro `bf_emma` speech and its labels for each text of a text list.

`ensure(out, texts, hours, ...)` makes sure that `out` holds the first `hours` of kept clips. The
training job calls it first. It reads what is already in `out`, makes only the shards that are
missing or incomplete, and returns the manifest. It is safe to stop at any moment and to call
again: a shard counts only when its `done.json` is there, and `done.json` is written last.

The text list is JSONL, one object per line: `id` (unique), `text`, `source`, and an optional
`speed`. Without `speed`, the speed is 1 (aula uses 0.9 only for headings, and the text list marks
them). The list is cut into shards of `shard_size` texts, in order. Shard k always holds the same texts, so a
smaller `hours` gives a prefix of a larger one, and a later call with more hours adds shards.

For each text of a shard, in order:
1. refuse it if it is a repeat of a text before it in the list, or too close to the test set
   (the cues of aula's `projects/`);
2. get its Kokoro token ids from aula's own text code (`aula tokens` of the pinned npm package,
   aula_text.py; one Node process for the shard); refuse it if aula would speak it in more than
   one Kokoro run (above 510 tokens);
3. run Kokoro: the audio and each token's duration; refuse clips outside 1-15 s;
4. screen it with Whisper: refuse it above 15% word error rate, after the fixed comparison of
   screen.py (one error is allowed in a text of fewer than 7 words). With `exact_words` N (the short
   clips of issue #111), a text of N words or fewer must match its transcript with no error;
5. label it: pitch, voicing and energy at hop 300. The pitch tracker is pYIN on the CPU (the
   default), or RMVPE on the device (`pitch_tracker="rmvpe"`, rmvpe.py, issue #33). With
   `pitch_tracker="kokoro"` (issue #63) there is no tracker: the pitch is Kokoro's own F0 curve, an
   extra output of the same Kokoro run (kokoro.py), and a frame is voiced when that F0 is above
   the 10 Hz threshold of Kokoro's sine source. The audio is the same bytes as without it.

A shard is a folder `shards/<k>` with:
    rows.jsonl      one row per text: kept or refused (with the reason); a kept row has its split,
                    phonemes, speed, Whisper transcript and word error rate, its spans in the
                    arrays below, and its hashes
    audio.npy       int16, 24 kHz: the kept clips one after the other (row: `audio` [start, end)),
                    16-bit PCM: Kokoro's float audio clipped to [-1, 1], times 32767, rounded.
                    Training divides by 32767 (`from_pcm`)
    ids.npy         int16: Kokoro token ids, with the pad 0 at both ends (row: `tokens`)
    durations.npy   int16: each token's duration in student frames of 300 samples (row: `tokens`)
    prosody.npy     float32 (frames, 3): log(F0 / 200 Hz), voicing, log energy (row: `frames`)
    done.json       written last: the settings, the counts, the timings, the SHA-256 of each file

The `.npy` files open with `numpy.load(..., mmap_mode="r")`. `manifest.json` in `out` lists the
shards of the slice, with the counts and the throughput. When the set is complete, the build also
writes one plain tar of it next to `out` (`<out>.tar` and `<out>.tar.sha256`, see pack.py): jobs pull
the tar, because Drive is slow with many small files.

Each kept row has the SHA-256 of its text, of its ids and durations (`labels_sha256`), of its
prosody and of its audio. Only the text and labels hashes are expected to be the same on every
machine. The audio, and so the prosody, are the same bytes on one machine and device, but not
between the CPU and CUDA or between GPU models (see kokoro.py).

Without `hours` (None), the build makes every shard of the list, and the set is complete when they
are all done. The short clips of issue #111 are made so (merge.py joins them to a finished set).

The test set is applied again when the manifest is made: a kept clip whose text is now too close to
a cue of aula's `projects/` is left out of the manifest. So new chapters in aula do not make the
shards stale.

Two jobs must not run `ensure` on the same folder at the same time: they would make the same
shard at once and break it. There is no lock, because a Google Drive mount has no file locks.
"""

import concurrent.futures
import hashlib
import io
import json
import multiprocessing
import os
import platform
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import Config
from .. import aula_text
from . import pins
from .pack import pack, tar_path
from .screen import MAX_WER, NORMALIZATION, SHORT_WORDS, refused
from .testset import TestSet, normalize

SEED = 20261201
SLOW_SPEED = 0.9
SLOW_SHARE = 0.0  # the speed comes only from the text list
VALIDATION_SHARE = 0.03
SHARD_SIZE = 256
FORMAT = 2  # 2: audio as 16-bit PCM (1 was float32)
_c = Config()
# The settings of the audio and of the labels (not of the model).
AUDIO = {k: getattr(_c, k) for k in ("sample_rate", "hop", "n_fft", "f0_min", "f0_max", "pitch_reference_hz")}
SAMPLE_RATE = _c.sample_rate
ARRAYS = ("audio", "ids", "durations", "prosody")


def to_pcm(audio: np.ndarray) -> np.ndarray:
    """Float audio as 16-bit PCM: clipped to [-1, 1], times 32767, rounded."""
    return np.rint(np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def from_pcm(pcm: np.ndarray) -> np.ndarray:
    return (np.asarray(pcm, dtype=np.float32) / 32767).astype(np.float32)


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
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"line {number}: `id` must be a nonempty string")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"line {number}: `text` must be a nonempty string")
        if row["id"] in seen:
            raise ValueError(f"line {number}: id {row['id']!r} is used twice")
        seen.add(row["id"])
        rows.append(row)
    return rows


def atomic_write(path: Path, data: bytes):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def pitch_settings(pitch_tracker: str) -> dict | None:
    """The pitch tracker in the settings: None for pYIN (so sets made before the option stay
    valid), else its name and pinned weights."""
    if pitch_tracker == "pyin":
        return None
    if pitch_tracker == "rmvpe":
        from .rmvpe import VOICING_THRESHOLD

        return {
            "tracker": "rmvpe",
            "repo": pins.RMVPE_REPO,
            "revision": pins.RMVPE_REVISION,
            "file": pins.RMVPE_FILE[1],
            "voicing_threshold": VOICING_THRESHOLD,
        }
    if pitch_tracker == "kokoro":
        from .kokoro import F0_HOP, F0_TENSOR, F0_VOICED_HZ

        return {"tracker": "kokoro", "tensor": F0_TENSOR, "hop": F0_HOP, "voicing_threshold_hz": F0_VOICED_HZ}
    raise ValueError(f"unknown pitch tracker {pitch_tracker!r}")


def settings(
    min_seconds: float, max_seconds: float, shard_size: int, pitch_tracker: str = "pyin", exact_words: int = 0,
    teacher: dict | None = None,
) -> dict:
    """What makes a shard: a shard made with other settings is made again. `exact_words` is in the
    settings only when it is on, so the sets made before it stay valid. `teacher`: the settings of
    another teacher than Kokoro (teacher.py), with its pitch and durations."""
    pitch = pitch_settings(pitch_tracker)
    if teacher is not None:
        made = settings(min_seconds, max_seconds, shard_size, "pyin", exact_words)
        del made["kokoro"]
        return {**made, **teacher}
    return {
        "format": FORMAT,
        "seed": SEED,
        "slow_speed": SLOW_SPEED,
        "slow_share": SLOW_SHARE,
        "validation_share": VALIDATION_SHARE,
        "max_wer": MAX_WER,
        "short_words": SHORT_WORDS,
        **({"exact_words": exact_words} if exact_words else {}),
        "normalization": NORMALIZATION,
        "min_seconds": min_seconds,
        "max_seconds": max_seconds,
        "shard_size": shard_size,
        "kokoro": {
            "repo": pins.KOKORO_REPO,
            "revision": pins.KOKORO_REVISION,
            "files": {k: v[1] for k, v in pins.KOKORO_FILES.items()},
        },
        "whisper": {"repo": pins.WHISPER_REPO, "revision": pins.WHISPER_REVISION},
        "audio": AUDIO,
        "text": {"aula": aula_text.PIN},
        **({"pitch": pitch} if pitch else {}),
    }


class Tools:
    """Kokoro, Whisper and the pitch tracker, loaded on first use: a call to `ensure` that finds
    every shard done loads none of them and needs no GPU."""

    def __init__(
        self,
        kokoro_dir: Path,
        device: str = "cuda",
        workers: int | None = None,
        batch: int = 32,
        pitch_tracker: str = "pyin",
        rmvpe_dir: Path = Path("data/rmvpe"),
    ):
        self.kokoro_dir, self.device, self.batch = kokoro_dir, device, batch
        self.pitch_tracker, self.rmvpe_dir = pitch_tracker, rmvpe_dir
        self.workers = workers or max(1, (os.cpu_count() or 2) - 2)
        self._kokoro = self._whisper = self._pool = self._rmvpe = None
        self._f0 = None  # Kokoro's F0 curve of the last `speak` (pitch_tracker="kokoro")
        self.gpu = None

    def speed(self, row: dict) -> float:
        return speed_of(row)

    def voice(self, row: dict, ids: list[int], speed: float) -> tuple[np.ndarray, np.ndarray | None, dict]:
        """The teacher's audio of one text, each token's duration in student frames (the pads
        included), and more fields for the row (a "reason" refuses the clip). Kokoro: `speak`."""
        audio, frames = self.speak(ids, speed)
        return audio, 2 * frames, {}

    def tokens(self, texts: list[str]) -> list[list[dict]]:
        """aula's Kokoro batches of each text (aula_text.py)."""
        return aula_text.token_batches(texts)

    def speak(self, ids: list[int], speed: float) -> tuple[np.ndarray, np.ndarray]:
        if self._kokoro is None:
            if self.device == "cuda":
                import torch  # loads CUDA before ONNX Runtime does

                self.gpu = torch.cuda.get_device_name(0)
            from .kokoro import Kokoro

            self._kokoro = Kokoro(self.kokoro_dir, self.device, f0=self.pitch_tracker == "kokoro")
        audio, frames = self._kokoro(ids, speed)
        self._f0 = self._kokoro.last_f0
        return audio, frames

    def screen(self, waves: list[np.ndarray], texts: list[str]) -> list[tuple[str, dict]]:
        if self._whisper is None:
            from .screen import Whisper

            self._whisper = Whisper(self.device)
        return self._whisper.screen(waves, texts, SAMPLE_RATE)

    def prosody(self, audio: np.ndarray, frames: int) -> concurrent.futures.Future:
        if self.pitch_tracker == "rmvpe":
            return self._rmvpe_prosody(audio, frames)
        if self.pitch_tracker == "kokoro":
            return self._kokoro_prosody(audio, frames)
        if self._pool is None:
            # spawn: a forked child of a process with CUDA and ONNX Runtime threads can crash.
            context = multiprocessing.get_context("spawn")
            self._pool = concurrent.futures.ProcessPoolExecutor(self.workers, mp_context=context)
        from .prosody import timed_prosody

        return self._pool.submit(timed_prosody, audio, frames)

    def _rmvpe_prosody(self, audio: np.ndarray, frames: int) -> concurrent.futures.Future:
        """RMVPE on the device, now, in this process (a done future: the same interface as pYIN's
        pool). The time is wall time, as the GPU does the work."""
        from .prosody import prosody

        if self._rmvpe is None:
            from .rmvpe import Rmvpe

            self._rmvpe = Rmvpe(self.rmvpe_dir, self.device)
        started = time.time()
        future = concurrent.futures.Future()
        future.set_result((prosody(audio, frames, tracker=self._rmvpe), time.time() - started))
        return future

    def _kokoro_prosody(self, audio: np.ndarray, frames: int) -> concurrent.futures.Future:
        """The labels from Kokoro's F0 curve of the last `speak` (it must be the run of `audio`),
        and the RMS energy of `audio`. A done future, as for RMVPE."""
        from .prosody import KokoroF0, prosody

        if self._f0 is None:
            raise RuntimeError("no Kokoro F0 curve: call speak first")
        f0, self._f0 = self._f0, None
        started = time.process_time()
        future = concurrent.futures.Future()
        future.set_result((prosody(audio, frames, tracker=KokoroF0(f0)), time.process_time() - started))
        return future

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None


def shard_dir(out: Path, number: int) -> Path:
    return out / "shards" / f"{number:05d}"


def read_done(directory: Path, made: dict, texts_sha: str) -> dict | None:
    """The `done.json` of a complete shard made with these settings and texts, or None."""
    try:
        done = json.loads((directory / "done.json").read_text())
    except (OSError, ValueError):
        return None
    if done.get("settings") != made or done.get("texts_sha256") != texts_sha:
        return None
    if not all((directory / f"{name}.npy").is_file() for name in ARRAYS) or not (directory / "rows.jsonl").is_file():
        return None
    return done


def make_shard(
    directory: Path,
    number: int,
    rows: list[dict],
    earlier: set[str],
    testset: TestSet,
    tools: Tools,
    made: dict,
    texts_sha: str,
    log=print,
) -> dict:
    """Make shard `number` from its `rows`. `earlier` holds the normalized texts before it in the list."""
    if directory.exists():
        shutil.rmtree(directory)  # an incomplete or stale shard
    directory.mkdir(parents=True)
    began = time.time()
    stats = Counter()
    seen = set(earlier)
    records, waiting = [], []  # waiting: kept so far, before the Whisper screen

    def screen():
        if not waiting:
            return
        t = time.time()
        heard = tools.screen([w[1] for w in waiting], [w[0]["text"] for w in waiting])
        stats["whisper_s"] += time.time() - t
        stats["whisper_audio_s"] += sum(w[0]["seconds"] for w in waiting)
        for item, (transcript, compared) in zip(waiting, heard):
            errors, words = compared["errors"], compared["words"]
            wer = errors / max(words, 1)
            raw = compared["raw_errors"] / max(compared["raw_words"], 1)
            item[0].update(heard=transcript, wer=round(wer, 4), errors=errors, words=words, raw_wer=round(raw, 4))
            if refused(errors, words, made.get("exact_words", 0)):
                item[0]["reason"] = f"wer: {wer:.3f}"
                item[4].cancel()
        waiting.clear()

    for row in rows:
        record = {"id": row["id"], "source": row.get("source"), "text": row["text"], "kept": False, "seconds": 0.0}
        records.append(record)
        key = normalize(row["text"])
        if key in seen:
            record["reason"] = "repeat"
            continue
        seen.add(key)
        why = testset.match(row["text"])
        if why:
            record["reason"] = "test set: " + why
    speakable = [(row, record) for row, record in zip(rows, records) if "reason" not in record]
    t = time.time()
    batches = tools.tokens([row["text"] for row, _ in speakable])
    stats["tokens_s"] += time.time() - t

    pending = []
    for (row, record), runs in zip(speakable, batches):
        if len(runs) != 1:
            record["reason"] = f"kokoro runs: {len(runs)}"
            continue
        phonemes, ids = runs[0]["phonemes"], runs[0]["ids"]
        if not ids:
            record["reason"] = "tokens: 0"
            continue
        speed = tools.speed(row)
        t = time.time()
        audio, durations, extra = tools.voice(row, ids, speed)
        stats["kokoro_s"] += time.time() - t
        seconds = len(audio) / SAMPLE_RATE
        stats["kokoro_audio_s"] += seconds
        record.update(seconds=round(seconds, 4), speed=speed, phonemes=phonemes, **extra)
        if "reason" in record:
            continue
        if not made["min_seconds"] <= seconds <= made["max_seconds"]:
            record["reason"] = f"length: {seconds:.2f} s"
            continue
        frames = int(durations.sum())
        pcm = to_pcm(audio)
        record["clipped"] = int((np.abs(audio) > 1.0).sum())  # samples beyond full scale (rare, a few)
        audio = from_pcm(pcm)  # Whisper and the pitch tracker hear what training will read
        item = (record, audio, np.array([0, *ids, 0]), durations, tools.prosody(audio, frames), pcm)
        waiting.append(item)
        pending.append(item)
        if len(waiting) >= tools.batch:
            screen()
    screen()

    t = time.time()
    parts = {name: [] for name in ARRAYS}
    at = Counter()
    for record, audio, ids, durations, future, pcm in pending:
        if "reason" in record:
            continue
        labels, cpu = future.result()
        stats["prosody_cpu_s"] += cpu
        stats["prosody_audio_s"] += record["seconds"]
        spans = {}
        for name, value in (("audio", audio), ("tokens", ids), ("frames", labels)):
            spans[name] = [at[name], at[name] + len(value)]
            at[name] += len(value)
        parts["audio"].append(pcm)
        parts["ids"].append(ids.astype(np.int16))
        parts["durations"].append(durations.astype(np.int16))
        parts["prosody"].append(labels)
        record.update(
            kept=True,
            split=split_of(record["text"]),
            **spans,
            text_sha256=sha256(record["text"]),
            labels_sha256=labels_sha256(ids, durations),
            prosody_sha256=sha256(labels.tobytes()),
            audio_sha256=sha256(pcm.tobytes()),
        )
    stats["prosody_wait_s"] += time.time() - t
    for record in records:
        if not record["kept"]:
            record.setdefault("reason", "?")
    empty = {
        "audio": np.zeros(0, np.int16),
        "ids": np.zeros(0, np.int16),
        "durations": np.zeros(0, np.int16),
        "prosody": np.zeros((0, 3), np.float32),
    }
    hashes = {}
    for name in ARRAYS:
        data = npy_bytes(np.concatenate(parts[name]) if parts[name] else empty[name])
        hashes[f"{name}.npy"] = sha256(data)
        atomic_write(directory / f"{name}.npy", data)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    hashes["rows.jsonl"] = sha256(data)
    atomic_write(directory / "rows.jsonl", data)
    stats["wall_s"] = time.time() - began
    kept = [r for r in records if r["kept"]]
    done = {
        "shard": number,
        "settings": made,
        "texts_sha256": texts_sha,
        "texts": len(records),
        "kept": len(kept),
        "seconds": round(sum(r["seconds"] for r in kept), 3),
        "refused": dict(Counter(reason_of(r) for r in records if not r["kept"])),
        "by_source": by_source(records),
        "testset_sha256": testset.origin["sha256"],
        "device": tools.device,
        "gpu": tools.gpu,
        "cpus": os.cpu_count(),
        "prosody_workers": tools.workers,
        "python": platform.python_version(),
        "stats": {k: round(v, 3) for k, v in stats.items()},
        "files": hashes,
    }
    atomic_write(directory / "done.json", json.dumps(done, indent=1, ensure_ascii=False).encode())
    log(
        json.dumps(
            {"shard": number, "kept": done["kept"], "seconds": done["seconds"], "wall_s": round(stats["wall_s"], 1)}
        )
    )
    return done


def shard_texts_sha(rows: list[dict]) -> str:
    return sha256(json.dumps([[r["id"], r["text"], r.get("speed")] for r in rows], ensure_ascii=False))


def ensure(
    out: Path,
    texts: Path,
    hours: float | None,
    aula: Path,
    kokoro_dir: Path = Path("data/kokoro"),
    device: str = "cuda",
    shard_size: int = SHARD_SIZE,
    min_seconds: float = 1.0,
    max_seconds: float = 15.0,
    workers: int | None = None,
    batch: int = 32,
    tools: Tools | None = None,
    testset: TestSet | None = None,
    log=print,
    pitch_tracker: str = "pyin",
    rmvpe_dir: Path = Path("data/rmvpe"),
    exact_words: int = 0,
    teacher: str = "kokoro",
    render: Path | None = None,
) -> dict:
    """Make sure `out` holds the first `hours` of kept clips of `texts` (None: every text); return
    the manifest."""
    out = Path(out)
    rows = read_texts(Path(texts))
    testset = testset or TestSet.from_aula(Path(aula))
    own_tools = tools is None
    if teacher == "ming":
        from .teacher import MingTools

        tools = tools or MingTools(Path(render), device, batch, Path(rmvpe_dir))
        made = settings(min_seconds, max_seconds, shard_size, exact_words=exact_words, teacher=tools.settings())
    else:
        made = settings(min_seconds, max_seconds, shard_size, pitch_tracker, exact_words)
        tools = tools or Tools(Path(kokoro_dir), device, workers, batch, pitch_tracker, Path(rmvpe_dir))
    goal = float("inf") if hours is None else hours * 3600
    shards, total, made_now = [], 0.0, 0
    try:
        for number, start in enumerate(range(0, len(rows), shard_size)):
            if total >= goal:
                break
            part = rows[start : start + shard_size]
            texts_sha = shard_texts_sha(part)
            directory = shard_dir(out, number)
            done = read_done(directory, made, texts_sha)
            if done is None:
                earlier = {normalize(r["text"]) for r in rows[:start]}
                done = make_shard(directory, number, part, earlier, testset, tools, made, texts_sha, log)
                made_now += 1
            shards.append((number, directory, done))
            if made_now:
                log(source_report([d for _, _, d in shards]))
            total += kept_seconds(directory, testset)
    finally:
        if own_tools:
            tools.close()
    manifest = write_manifest(out, shards, goal, made, testset, made_now)
    log(json.dumps({k: manifest[k] for k in ("hours", "complete", "shards", "made_now", "clips", "refused")}))
    log(source_report([d for _, _, d in shards]))
    tar = tar_path(out)
    if manifest["complete"] and (made_now or not Path(f"{tar}.sha256").exists()):
        log(f"{tar}: sha256 {pack(out, tar)}")
    return manifest


def reason_of(record: dict) -> str:
    return record["reason"].split(":")[0]


def by_source(records: list[dict]) -> dict:
    """For each source: its texts, and its refusals by reason."""
    out = {}
    for record in records:
        source = out.setdefault(str(record.get("source")), {"texts": 0, "refused": {}})
        source["texts"] += 1
        if not record["kept"]:
            reason = reason_of(record)
            source["refused"][reason] = source["refused"].get(reason, 0) + 1
    return out


# Above this share of refusals (Whisper or length) for a source, look at the source before going on.
SOURCE_ALARM = 0.10


def sources(dones: list[dict]) -> dict:
    """The refusals per source over these shards. `refused` counts Whisper and length refusals (the
    ones that say Kokoro or the screen failed); repeats and the test set are left out."""
    total = {}
    for done in dones:
        for name, part in done.get("by_source", {}).items():
            row = total.setdefault(name, {"texts": 0, "refused": {}})
            row["texts"] += part["texts"]
            for reason, count in part["refused"].items():
                row["refused"][reason] = row["refused"].get(reason, 0) + count
    for row in total.values():
        bad = sum(row["refused"].get(reason, 0) for reason in ("wer", "length", "tokens"))
        row["share"] = round(bad / max(row["texts"], 1), 4)
        row["alarm"] = row["share"] > SOURCE_ALARM
    return total


def source_report(dones: list[dict]) -> str:
    """One line for the log: the refusals per source so far, and the sources above 10%."""
    table = sources(dones)
    return json.dumps(
        {
            "refused_by_source": {k: [v["share"], v["texts"]] for k, v in sorted(table.items())},
            "above_10_percent": sorted(k for k, v in table.items() if v["alarm"]),
        }
    )


def read_rows(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line]


def kept_seconds(directory: Path, testset: TestSet) -> float:
    return sum(r["seconds"] for r in read_rows(directory) if r["kept"] and not testset.match(r["text"]))


def write_manifest(out: Path, shards: list, goal: float, made: dict, testset: TestSet, made_now: int) -> dict:
    """`goal` in seconds; infinite: every shard of the list (`shards` holds them all, so it is complete)."""
    clips = Counter()
    hours = Counter()
    refused = Counter()
    stats = Counter()
    slow = 0
    excluded = []
    for _, directory, done in shards:
        refused.update(done["refused"])
        stats.update(done["stats"])
        for row in read_rows(directory):
            if not row["kept"]:
                continue
            if testset.match(row["text"]):
                refused["test set (now)"] += 1
                excluded.append(row["id"])
                continue
            clips[row["split"]] += 1
            hours[row["split"]] += row["seconds"] / 3600
            slow += row["speed"] != 1.0
    rate = lambda audio, work: round(stats[audio] / stats[work], 2) if stats[work] else None  # noqa: E731
    manifest = {
        "settings": made,
        "testset": testset.origin,
        "goal_hours": None if goal == float("inf") else goal / 3600,
        "hours": round(sum(hours.values()), 4),
        "complete": goal == float("inf") or sum(hours.values()) * 3600 >= goal,
        "shards": len(shards),
        "shard_dirs": [str(d.relative_to(out)) for _, d, _ in shards],
        "made_now": made_now,
        "clips": dict(clips),
        "hours_by_split": {k: round(v, 4) for k, v in hours.items()},
        "slow_clips": slow,
        "refused": dict(refused),
        "by_source": sources([d for _, _, d in shards]),
        "excluded_ids": excluded,
        "throughput": {
            "note": "seconds of audio per second of work, over the shards of the slice",
            "kokoro": rate("kokoro_audio_s", "kokoro_s"),
            "whisper": rate("whisper_audio_s", "whisper_s"),
            "prosody_per_cpu": rate("prosody_audio_s", "prosody_cpu_s"),
            "pipeline": rate("prosody_audio_s", "wall_s"),
        },
        "shard_sha256": {str(n): sha256(json.dumps(d["files"], sort_keys=True)) for n, _, d in shards},
    }
    atomic_write(out / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False).encode())
    return manifest


def iter_clips(out: Path, split: str | None = None):
    """Each kept clip of the slice in `out/manifest.json`: its row and its arrays (memory-mapped)."""
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    excluded = set(manifest["excluded_ids"])
    for name in manifest["shard_dirs"]:
        directory = out / name
        arrays = {k: np.load(directory / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
        for row in read_rows(directory):
            if not row["kept"] or row["id"] in excluded or (split and row["split"] != split):
                continue
            yield (
                row,
                {
                    "audio": arrays["audio"][slice(*row["audio"])],
                    "ids": arrays["ids"][slice(*row["tokens"])],
                    "durations": arrays["durations"][slice(*row["tokens"])],
                    "prosody": arrays["prosody"][slice(*row["frames"])],
                },
            )


def relabel(
    source: Path,
    out: Path,
    pitch_tracker: str,
    device: str = "cuda",
    workers: int | None = None,
    rmvpe_dir: Path = Path("data/rmvpe"),
    tools: Tools | None = None,
    log=print,
) -> dict:
    """Copy the finished set `source` to `out` with new pitch, voicing and energy labels from
    `pitch_tracker`, made from the stored audio. The audio, tokens, durations and rows stay the
    same; `prosody.npy`, the prosody hashes, `done.json` and `manifest.json` change. The result is
    what `ensure(..., pitch_tracker=...)` makes on this machine, so a later `ensure` on `out` finds
    every shard done. Like `ensure`, it makes only the shards that are missing."""
    if pitch_tracker == "kokoro":
        raise ValueError("Kokoro's F0 curve comes from a Kokoro run: make the set with `build`, not `relabel`")
    source, out = Path(source), Path(out)
    manifest = json.loads((source / "manifest.json").read_text())
    made = {k: v for k, v in manifest["settings"].items() if k != "pitch"}
    pitch = pitch_settings(pitch_tracker)
    if pitch:
        made["pitch"] = pitch
    own_tools = tools is None
    tools = tools or Tools(Path("."), device, workers, pitch_tracker=pitch_tracker, rmvpe_dir=Path(rmvpe_dir))
    shard_sha, made_now = {}, 0
    try:
        for name in manifest["shard_dirs"]:
            old, new = source / name, out / name
            done = json.loads((old / "done.json").read_text())
            fresh = read_done(new, made, done["texts_sha256"])
            if fresh is None:
                fresh = relabel_shard(old, new, done, made, tools)
                made_now += 1
                log(json.dumps({"shard": name, "kept": fresh["kept"], "wall_s": fresh["relabeled"]["stats"]["wall_s"]}))
            shard_sha[str(fresh["shard"])] = sha256(json.dumps(fresh["files"], sort_keys=True))
    finally:
        if own_tools:
            tools.close()
    result = {**manifest, "settings": made, "made_now": made_now, "shard_sha256": shard_sha,
              "relabeled_from": {"set": str(source), "shard_sha256": manifest["shard_sha256"]}}
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    return result


def relabel_shard(old: Path, new: Path, done: dict, made: dict, tools: Tools) -> dict:
    if new.exists():
        shutil.rmtree(new)
    new.mkdir(parents=True)
    began = time.time()
    rows = read_rows(old)
    audio = np.load(old / "audio.npy", mmap_mode="r")
    labels = np.load(old / "prosody.npy").copy()
    futures = [
        (row, tools.prosody(from_pcm(audio[slice(*row["audio"])]), row["frames"][1] - row["frames"][0]))
        for row in rows
        if row["kept"]
    ]
    stats = Counter()
    for row, future in futures:
        values, seconds = future.result()
        labels[slice(*row["frames"])] = values
        row["prosody_sha256"] = sha256(values.tobytes())
        stats["prosody_cpu_s"] += seconds
        stats["prosody_audio_s"] += row["seconds"]
    hashes = {}
    for name in ARRAYS:
        if name == "prosody":
            data = npy_bytes(labels)
            atomic_write(new / "prosody.npy", data)
            hashes["prosody.npy"] = sha256(data)
        else:
            shutil.copyfile(old / f"{name}.npy", new / f"{name}.npy")
            hashes[f"{name}.npy"] = done["files"][f"{name}.npy"]
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    hashes["rows.jsonl"] = sha256(data)
    atomic_write(new / "rows.jsonl", data)
    stats["wall_s"] = time.time() - began
    fresh = {
        **done,
        "settings": made,
        "files": hashes,
        "relabeled": {
            "from_files": done["files"],
            "device": tools.device,
            "prosody_workers": tools.workers,
            "stats": {k: round(v, 3) for k, v in stats.items()},
        },
    }
    atomic_write(new / "done.json", json.dumps(fresh, indent=1, ensure_ascii=False).encode())
    return fresh
