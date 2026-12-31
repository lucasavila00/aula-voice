"""The Ming-3.0-tts teacher (issue #143): render each text of a text list with the built-in voice `UK_George`. It speaks
English for George, and Spanish for Jorge (`--language es`, issue #192).

    MING_DTYPE=bf16 python src/aula_voice/data/ming.py --texts data/texts/train.jsonl --out <render folder> \\
        --ming-code <Ming-3.0-tts clone> --ming-weights <Ming-3.0-tts-0.5b weights> [--worker 0 --workers 2]

This file runs in Ming's own environment (Python 3.10, torch 2.6, transformers 4.46.3: Ming's
`requirements.txt`), not in the environment of aula-voice. So it imports only the standard library,
numpy and torch. `setup_ming.sh` in scripts/ makes that environment, the Ming clone at `MING_COMMIT`
(with `ming_dtype.patch`) and the weights at `MING_REVISION`.

The render is the first half of the data job. The second half (`build`, teacher.py)
finds the time of each sound in the clips, screens and labels them, and writes the usual shards.

For each text, in the shards of `build` (shard k: texts [k * shard_size, (k + 1) * shard_size)):

- the seed is fixed by the text id (`seed_of`), and set before each clip: the take is the same on
  every run on one machine and dtype;
- no control tags: the task `IP` with `{"ip": "UK_George"}`, a zero speaker embedding, no prompt
  audio, prompt caching off, Ming's text normalization off (it needs pynini; aula's texts give no
  digits to Ming's model that it does not read), Ming's own split of long texts at clauses and its
  trim of the trailing silence. A row with `said` has the text in words ("84" as "ochenta y cuatro"), and
  the teacher reads that;
- the audio (44.1 kHz) is resampled to 48 kHz on the CPU and stored as int16 `<index>.npy` (the full scale is 32,767),
  with `<index>.json` (the id, the seed, the time). Both are written to a temporary name first, the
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
SAMPLE_RATE = 48000
SEED = 20261207
SHARD_SIZE = 256


def settings(dtype: str, language: str = "en") -> dict:
    """What makes a render: a render made with other settings is made again."""
    return {
        "teacher": "ming",
        "code": {"git": MING_GIT, "commit": MING_COMMIT, "patch": "ming_dtype.patch"},
        "weights": {"repo": MING_REPO, "revision": MING_REVISION, "model.safetensors": MING_WEIGHTS_SHA256},
        "voice": VOICE,
        "task": "IP",
        "language": language,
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


def said(row: dict) -> str:
    """What the teacher reads for a text."""
    return row.get("said") or row["text"]


def texts_sha(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps([[r["id"], said(r)] for r in rows], ensure_ascii=False).encode()).hexdigest()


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
    np.save(buffer, np.rint(np.clip(np.nan_to_num(audio), -1.0, 1.0) * 32767).astype(np.int16))
    _write(directory / f"{index:04d}.npy", buffer.getvalue())
    _write(directory / f"{index:04d}.json", json.dumps(meta, ensure_ascii=False).encode())


def read_clip(directory: Path, index: int) -> tuple[np.ndarray, dict]:
    """The clip as float32, and its `.json`."""
    meta = json.loads((directory / f"{index:04d}.json").read_text())
    return np.load(directory / f"{index:04d}.npy").astype(np.float32) / 32767, meta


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


def stored(wave, rate: int) -> np.ndarray:
    """Ming's audio at `SAMPLE_RATE`. The filter is sharp (64 zero crossings), so the sound up to 21 kHz keeps its level."""
    import torchaudio

    return torchaudio.functional.resample(wave.double(), rate, SAMPLE_RATE, lowpass_filter_width=64).float().numpy()


class Ming:
    """Ming-3.0-tts-0.5B with the voice UK_George, one clip at a time."""

    def __init__(self, code: Path, weights: Path, device: str = "cuda", language: str = "en"):
        self.language = language
        sys.path.insert(0, str(code))
        os.chdir(code)  # Ming reads some files by relative path
        from ming_tts import MingTTS  # noqa: E402

        self.tts = MingTTS(str(weights), device="cpu", text_normalization=False, cache_prompts=False)
        # The audio encoder is only for a prompt of audio, and this voice has none: it stays on the CPU (1.7 GB in fp32).
        audio = self.tts.model.audio
        encoder, audio.encoder = audio.encoder, None
        self.tts.model.to(device)
        audio.encoder, self.tts.device = encoder, device
        self.rate = self.tts.sample_rate
        import torch

        self.gpu = torch.cuda.get_device_name(0) if device.startswith("cuda") else None

    def __call__(self, text: str, seed: int) -> np.ndarray:
        """48 kHz float32 audio of `text`."""
        import random

        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        wave = self.tts.synthesize(task="IP", text=text, language_id=self.language, controls={"ip": VOICE},
                                   use_zero_spk_emb=True)
        wave = wave.detach().float().cpu().reshape(-1)
        return stored(wave, self.rate)

    def together(self, texts: list[str], seeds: list[int]) -> list[np.ndarray]:
        """What `__call__` gives for each text, in one batch: the same prompt, noise, steps and trim. The noise of a clip comes from a
        generator of its own, which starts at the seed of the clip, so it does not depend on the other clips. Only the rounding differs."""
        import torch
        import tts_tasks
        from ming_tts import SPEAKER_EMBEDDING_DIM, trim_trailing_silence

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        made = [tts_tasks.build_task_generation_kwargs("IP", text=text, language_id=self.language, controls={"ip": VOICE}, instruction=None,
                                                       instruction_schema=None, prompt_wav_path=None, prompt_text=None, spk_emb_path=None,
                                                       use_spk_emb=False, use_zero_spk_emb=True, cfg=2.0, sigma=0.25, temperature=0.0)
                for text in texts]
        parts = [self.tts.prepare_text(m["text"], m["taskname"], m["text_language"], 24) for m in made]
        noise = [torch.Generator(self.tts.model.device).manual_seed(seed) for seed in seeds]
        waves = [[] for _ in texts]
        for n in range(max(map(len, parts))):  # the first fragment of each text, then the second one of those that have it
            rows = [i for i, p in enumerate(parts) if n < len(p)]
            speaker = [torch.zeros(1, SPEAKER_EMBEDDING_DIM)]
            with torch.inference_mode(), torch.autocast("cuda", dtype=self.tts.model.llm_dytpe):
                latents = self._latents([self.tts.model.prepare_input_embed(
                    prompt=made[i]["prompt"], text=parts[i][n], spk_emb=speaker, instruction=made[i]["instruction"],
                    use_zero_spk_emb=True)[1] for i in rows], [noise[i] for i in rows], made[0]["cfg"])
                for i, latent in zip(rows, latents):
                    speech = self.tts.model.audio.decode(latent, past_key_values=None, use_cache=False, last_chunk=True)[0]
                    waves[i].append(trim_trailing_silence(speech.cpu().float()[0], self.rate))
        return [stored(torch.cat(w, dim=-1).reshape(-1), self.rate) for w in waves]

    def _latents(self, inputs: list, noise: list, cfg: float) -> list:
        """The loop of Ming's `sample` for several texts: a text leaves the batch when its stop head says so."""
        import torch
        from transformers import DynamicCache

        model = self.tts.model
        n, longest = len(inputs), max(x.shape[1] for x in inputs)
        x = inputs[0].new_zeros(n, longest, inputs[0].shape[-1])
        mask = torch.zeros(n, longest, dtype=torch.long, device=x.device)
        for i, row in enumerate(inputs):  # the padding is before the text, so all the texts end at the same place
            x[i, longest - row.shape[1]:], mask[i, longest - row.shape[1]:] = row[0], 1
        position = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        history = x.new_zeros(n, model.history_patch_size, model.latent_dim)
        past, live, out = DynamicCache(), list(range(n)), [[] for _ in inputs]
        for step in range(1000):  # Ming's max_decode_steps
            # The language model with no word head: this loop reads only the last state.
            found = model.model.model(attention_mask=mask, position_ids=position, inputs_embeds=x, use_cache=True, past_key_values=past)
            z = found.last_hidden_state[:, -1:, :]
            shape = (1, model.patch_size, model.latent_dim)
            # The order of `FlowLoss.sample`: the start noise, then the noise of the 10 steps.
            draws = [(torch.randn(shape, generator=noise[i], device=z.device, dtype=z.dtype),
                      torch.randn((10, *shape), generator=noise[i], device=z.device, dtype=z.dtype)) for i in live]
            latent = model.flowloss.cfm.sample(noise=torch.cat([a for a, _ in draws]), c=z, latent_history=history,
                                               sde_noise=torch.cat([b for _, b in draws], dim=1), cfg_scale=cfg,
                                               patch_size=model.patch_size, sigma=0.25, temperature=0.0)
            for row, i in enumerate(live):
                out[i].append(latent[row:row + 1])
            stop = (model.stop_head(z)[:, 0].softmax(dim=-1)[:, 1] > 0.5) & (step > 3)
            history = torch.cat([history[:, model.patch_size:], latent], dim=1)
            x, position = model.linear_proj_audio(latent), position[:, -1:] + 1
            mask = torch.cat([mask, mask.new_ones(len(mask), 1)], dim=1)
            if stop.any():
                stay = (~stop).nonzero()[:, 0]
                live = [live[row] for row in stay.tolist()]
                if not live:
                    break
                x, position, mask, history = x[stay], position[stay], mask[stay], history[stay]
                past.batch_select_indices(stay)
        return [torch.cat(row, dim=1) for row in out]


def render(texts: Path, out: Path, code: Path, weights: Path, dtype: str, shard_size: int = SHARD_SIZE,
           worker: int = 0, workers: int = 1, limit: int | None = None, log=print, blocks: set[int] | None = None,
           batch: int = 1, language: str = "en"):
    rows = read_rows(texts)
    if limit:
        rows = rows[:limit]
    made = settings(dtype, language)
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
        left = [index for index in range(len(part)) if not clip_done(directory, index)]
        if batch > 1:  # texts of about the same length together
            left.sort(key=lambda index: len(said(part[index])))
        for first in range(0, len(left), batch):
            group = left[first:first + batch]
            if ming is None:
                ming = Ming(code, weights, language=language)
                log(json.dumps({"loaded": dtype, "gpu": getattr(ming, "gpu", None)}))
            seeds = [seed_of(part[index]["id"]) for index in group]
            texts_now = [said(part[index]) for index in group]
            t = time.time()
            waves = ming.together(texts_now, seeds) if batch > 1 else [ming(texts_now[0], seeds[0])]
            spent = time.time() - t
            work_s += spent
            progress["work_s"] += spent
            for index, seed, audio in zip(group, seeds, waves):
                seconds = len(audio) / SAMPLE_RATE
                audio_s += seconds
                progress["clips"] += 1
                progress["audio_s"] += seconds
                write_clip(directory, index, audio, {"id": part[index]["id"], "seed": seed, "seconds": round(seconds, 4),
                                                     "render_s": round(spent / len(group), 3), "nan": int(np.isnan(audio).sum())})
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
    p.add_argument("--batch", type=int, default=1, help="texts at one time (`Ming.together`)")
    p.add_argument("--language", choices=("en", "es"), default="en", help="the language that the voice speaks")
    p.add_argument("--blocks", help="only these shards, comma-separated (e.g. 0,1,2)")
    a = p.parse_args()
    dtype = os.environ.get("MING_DTYPE", "bf16")
    a.out.mkdir(parents=True, exist_ok=True)
    render(a.texts.resolve(), a.out, a.ming_code.resolve(), a.ming_weights.resolve(), dtype, a.shard_size,
           a.worker, a.workers, a.limit, log=lambda s: print(s, flush=True),
           blocks={int(b) for b in a.blocks.split(",")} if a.blocks else None, batch=a.batch, language=a.language)


if __name__ == "__main__":
    main()
