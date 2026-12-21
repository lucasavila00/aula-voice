"""The Ming-3.0-tts teacher (issue #143): render each text of a text list with the built-in voice `UK_George`.

    MING_DTYPE=bf16 python src/aula_voice/data/ming.py --texts data/texts/train.jsonl --out <render folder> \\
        --ming-code <Ming-3.0-tts clone> --ming-weights <Ming-3.0-tts-0.5b weights> [--worker 0 --workers 2]

This file runs in Ming's own environment (Python 3.10, torch 2.6, transformers 4.46.3: Ming's
`requirements.txt`), not in the environment of aula-voice. So it imports only the standard library,
numpy and torch. `setup_ming.sh` in scripts/ makes that environment, the Ming clone at `MING_COMMIT`
(with `ming_dtype.patch`) and the weights at `MING_REVISION`.

The render is the first half of the data job. The second half (`build --teacher ming`, teacher.py)
aligns, screens and labels the clips, and writes the usual shards.

For each text, in the shards of `build` (shard k: texts [k * shard_size, (k + 1) * shard_size)):

- the seed is fixed by the text id (`seed_of`), and set before each clip: the take is the same on
  every run on one machine and dtype;
- no control tags: the task `IP` with `{"ip": "UK_George"}`, a zero speaker embedding, no prompt
  audio, prompt caching off, Ming's text normalization off (it needs pynini; aula's texts give no
  digits to Ming's model that it does not read), Ming's own split of long texts at clauses and its
  trim of the trailing silence;
- the audio (44.1 kHz) is resampled to 24 kHz on the CPU and stored as float32 `<index>.npy`, with
  `<index>.json` (the id, the seed, the time). Both are written to a temporary name first, the
  `.json` last, so a clip counts only when its `.json` is there;
- a clip with a NaN sample is stored too, and `build` refuses it.

`done.json` of a shard is written when all its clips are there. It is safe to stop at any moment
and to start again: the render goes on from the first missing clip. `--workers N --worker w` renders
only the shards k with k % N == w, so N processes can share one GPU. `--blocks 3,4,5` renders only
those shards (the George shards of `scripts/george_shard.sh` are groups of them).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MING_GIT = "https://github.com/inclusionAI/Ming-3.0-tts.git"
MING_COMMIT = "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1"
MING_REPO = "inclusionAI/Ming-3.0-tts-0.5B"
MING_REVISION = "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9"
MING_WEIGHTS_SHA256 = "45c4d78d8ad6b1d942e3da86ba035fece02de569f7b2ca7e9d121dfaf18d674c"  # model.safetensors
VOICE = "UK_George"
SAMPLE_RATE = 24000
SEED = 20261207
SHARD_SIZE = 256


def settings(dtype: str) -> dict:
    """What makes a render: a render made with other settings is made again."""
    return {
        "teacher": "ming",
        "code": {"git": MING_GIT, "commit": MING_COMMIT, "patch": "ming_dtype.patch"},
        "weights": {"repo": MING_REPO, "revision": MING_REVISION, "model.safetensors": MING_WEIGHTS_SHA256},
        "voice": VOICE,
        "task": "IP",
        "seed": SEED,
        "dtype": dtype,
        "text_normalization": False,
        "cache_prompts": False,
        "sample_rate": SAMPLE_RATE,
    }


def seed_of(clip_id: str) -> int:
    """The seed of one clip: fixed by its id."""
    return int.from_bytes(hashlib.sha256(f"{SEED}:{clip_id}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def texts_sha(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps([[r["id"], r["text"]] for r in rows], ensure_ascii=False).encode()).hexdigest()


def shard_dir(out: Path, number: int) -> Path:
    return Path(out) / f"{number:05d}"


def clip_done(directory: Path, index: int) -> bool:
    return (directory / f"{index:04d}.json").is_file() and (directory / f"{index:04d}.npy").is_file()


def read_done(directory: Path, made: dict, sha: str) -> dict | None:
    """The `done.json` of a complete shard rendered with these settings and texts, or None."""
    try:
        done = json.loads((directory / "done.json").read_text())
    except (OSError, ValueError):
        return None
    return done if done.get("settings") == made and done.get("texts_sha256") == sha else None


def _write(path: Path, data: bytes):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_clip(directory: Path, index: int, audio: np.ndarray, meta: dict):
    import io

    buffer = io.BytesIO()
    np.save(buffer, np.asarray(audio, np.float32))
    _write(directory / f"{index:04d}.npy", buffer.getvalue())
    _write(directory / f"{index:04d}.json", json.dumps(meta, ensure_ascii=False).encode())


def read_clip(directory: Path, index: int) -> tuple[np.ndarray, dict]:
    meta = json.loads((directory / f"{index:04d}.json").read_text())
    return np.load(directory / f"{index:04d}.npy"), meta


def start_shard(directory: Path, made: dict, sha: str):
    """Keep the clips of a shard begun with the same settings and texts; else start it again."""
    marker = directory / "settings.json"
    want = {"settings": made, "texts_sha256": sha}
    if marker.is_file() and json.loads(marker.read_text()) == want:
        return
    if directory.exists():
        import shutil

        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    _write(marker, json.dumps(want).encode())


class Ming:
    """Ming-3.0-tts-0.5B with the voice UK_George, one clip at a time."""

    def __init__(self, code: Path, weights: Path, device: str = "cuda"):
        sys.path.insert(0, str(code))
        os.chdir(code)  # Ming reads some files by relative path
        from ming_tts import MingTTS  # noqa: E402

        self.tts = MingTTS(str(weights), device=device, text_normalization=False, cache_prompts=False)
        self.rate = self.tts.sample_rate
        import torch

        self.gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None

    def __call__(self, text: str, seed: int) -> np.ndarray:
        """24 kHz float32 audio of `text`."""
        import random

        import torch
        import torchaudio

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        wave = self.tts.synthesize(task="IP", text=text, language_id="en", controls={"ip": VOICE},
                                   use_zero_spk_emb=True)
        wave = wave.detach().float().cpu().reshape(-1).double()
        return torchaudio.functional.resample(wave, self.rate, SAMPLE_RATE).float().numpy()


def render(texts: Path, out: Path, code: Path, weights: Path, dtype: str, shard_size: int = SHARD_SIZE,
           worker: int = 0, workers: int = 1, limit: int | None = None, log=print, blocks: set[int] | None = None):
    rows = read_rows(texts)
    if limit:
        rows = rows[:limit]
    made = settings(dtype)
    out = Path(out).resolve()
    ming = None
    def is_mine(n: int) -> bool:
        return n % workers == worker and (blocks is None or n in blocks)

    mine = [n for n in range(-(-len(rows) // shard_size)) if is_mine(n)]
    total = sum(len(rows[n * shard_size:(n + 1) * shard_size]) for n in mine)
    # Progress over this call: clips made, audio seconds per second of work, and the time left.
    progress = {"clips": 0, "audio_s": 0.0, "work_s": 0.0, "left": total}
    for number, start in enumerate(range(0, len(rows), shard_size)):
        if not is_mine(number):
            continue
        part = rows[start:start + shard_size]
        sha = texts_sha(part)
        directory = shard_dir(out, number)
        if read_done(directory, made, sha):
            progress["left"] -= len(part)
            continue
        start_shard(directory, made, sha)
        began, audio_s, work_s = time.time(), 0.0, 0.0
        for index, row in enumerate(part):
            if clip_done(directory, index):
                continue
            if ming is None:
                ming = Ming(code, weights)
                log(json.dumps({"loaded": dtype, "gpu": getattr(ming, "gpu", None)}))
            seed = seed_of(row["id"])
            t = time.time()
            audio = ming(row["text"], seed)
            spent = time.time() - t
            seconds = len(audio) / SAMPLE_RATE
            audio_s, work_s = audio_s + seconds, work_s + spent
            progress["clips"] += 1
            progress["audio_s"] += seconds
            progress["work_s"] += spent
            write_clip(directory, index, audio, {"id": row["id"], "seed": seed, "seconds": round(seconds, 4),
                                                 "render_s": round(spent, 3), "nan": int(np.isnan(audio).sum())})
        done = {"shard": number, "settings": made, "texts_sha256": sha, "texts": len(part),
                "audio_s": round(audio_s, 2), "render_s": round(work_s, 2), "wall_s": round(time.time() - began, 2)}
        _write(directory / "done.json", json.dumps(done, indent=1).encode())
        progress["left"] -= len(part)
        per_clip = progress["work_s"] / max(progress["clips"], 1)
        log(json.dumps({**{k: done[k] for k in ("shard", "texts", "audio_s", "render_s", "wall_s")},
                        "clips_made": progress["clips"], "clips_left": progress["left"],
                        "audio_per_work": round(progress["audio_s"] / max(progress["work_s"], 1e-9), 3),
                        "eta_h": round(progress["left"] * per_clip / 3600, 2), "time": time.strftime("%H:%M")}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ming-code", type=Path, required=True)
    p.add_argument("--ming-weights", type=Path, required=True)
    p.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, help="only the first N texts (a smoke test)")
    p.add_argument("--blocks", help="only these shards, comma-separated (e.g. 0,1,2)")
    a = p.parse_args()
    dtype = os.environ.get("MING_DTYPE", "bf16")
    a.out.mkdir(parents=True, exist_ok=True)
    render(a.texts.resolve(), a.out, a.ming_code.resolve(), a.ming_weights.resolve(), dtype, a.shard_size,
           a.worker, a.workers, a.limit, log=lambda s: print(s, flush=True),
           blocks={int(b) for b in a.blocks.split(",")} if a.blocks else None)


if __name__ == "__main__":
    main()
