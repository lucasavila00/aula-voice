"""The labels of the Ming-3.0-tts audio (issue #143): the second half of the data job.

    uv run --frozen python -m aula_voice.data build --render <render folder> --g2p <g2p.safetensors> \\
        --texts data/texts/train.jsonl --aula <aula clone> --out data/sets/full-014-george

ming.py renders the audio in Ming's own environment. `build` reads it and makes the
usual shards (build.py), with these changes for each clip:

- the phonemes are those of our G2P (`--g2p`), which reads the text as aula gives it (g2p/front.py);
- the audio is the stored render (48 kHz) cut to 24 kHz, padded with silence to a whole frame of 300 samples;
- the speed is 1 for every clip: Ming has no speed control for its built-in voice;
- the pitch is RMVPE's (rmvpe.py) and the energy the RMS of prosody.py;
- the durations come from the forced aligner (sound_times.py); a clip that it cannot read, or whose
  labels are far from its tokens (`sound_times.MAX_DISTANCE`), is refused (reason `align` or `phonemes`);
- the voicing comes from the phonemes on these durations (phonevoice.py, rule 1 with no offset: the
  windows hold their own sound), and a frame is voiced only where RMVPE also hears a pitch;
- a clip with a NaN sample is refused (reason `nan`).

The Whisper screen, the length limits, the test set and the splits are those of build.py. The
labels are "exact" (pretrain.py `--pitch-labels exact`): the pitch and voicing are used as they are.
"""

import concurrent.futures
import json
from pathlib import Path

import numpy as np
import torch

from . import ming, phonevoice, sound_times
from .build import SAMPLE_RATE, Tools, from_pcm, pitch_settings, sha256, to_pcm
from ..config import Config
from ..g2p import front
from ..g2p.evaluate import read_texts
from ..g2p.model import load_model
from ..rate import half_rate
from ..text import tokenize


class MingTools(Tools):
    """Tools that read the Ming render, find the time of each sound and label it with RMVPE."""

    def __init__(self, render: Path, g2p: Path, device: str = "cuda", batch: int = 32, rmvpe_dir: Path = Path("data/rmvpe"),
                 dtype: str | None = None, language: str = "en-GB", hiss_end: bool = True):
        """`language`: that of the set ("en-GB" or "es-419"). The G2P, the aligner and Whisper use it. `hiss_end`: rule 7 of sound_times.py."""
        super().__init__(Path("."), device, 1, batch, "rmvpe", rmvpe_dir, language=language)
        self.short, self.hiss_end = language[:2], hiss_end
        self.render, self.g2p = Path(render), Path(g2p)
        self.text = {"g2p": sha256(self.g2p.read_bytes()), "aula": front.pin()}
        self.dtype = dtype
        self._where = None
        self._aligner = None
        self._labels = None
        self.config = Config()

    def settings(self) -> dict:
        """The teacher's part of the shard settings: the render, the pitch and the durations."""
        render = self.render_settings()
        pitch = pitch_settings("rmvpe")
        voicing = {**phonevoice.settings(offset=0), "and_tracker_voiced": True}
        del voicing["and_kokoro_f0_hz_above"]
        return {"teacher": render, "pitch": {**pitch, "voicing": voicing, "labels": "exact"},
                "durations": sound_times.settings(self.short, self.hiss_end)}

    def render_settings(self) -> dict:
        for done in sorted(self.render.glob("*/done.json")):
            return json.loads(done.read_text())["settings"]
        if self.dtype is None:
            raise ValueError(f"{self.render} holds no finished render shard")
        return ming.settings(self.dtype, self.short)

    def speed(self, row: dict) -> float:
        return 1.0

    def tokens(self, texts: list[str]) -> list[list[dict]]:
        said = read_texts(load_model(self.g2p).to(self.device), texts, self.short)
        return [[{"phonemes": ipa, "ids": tokenize(ipa)}] for ipa in said]

    def _find(self, clip_id: str) -> tuple[Path, int]:
        if self._where is None:
            self._where = {}
            for directory in sorted(p for p in self.render.iterdir() if p.is_dir()):
                for meta in sorted(directory.glob("*.json")):
                    if meta.stem.isdigit():
                        self._where[json.loads(meta.read_text())["id"]] = (directory, int(meta.stem))
        if clip_id not in self._where:
            raise FileNotFoundError(f"{clip_id}: no render in {self.render}: render it first (ming.py)")
        return self._where[clip_id]

    def take(self, row, ids, speed):
        directory, index = self._find(row["id"])
        audio, meta = ming.read_clip(directory, index)
        extra = {"seed": meta["seed"]}
        audio = half_rate(torch.from_numpy(audio)).numpy()
        if meta["nan"]:
            return audio, None, {**extra, "reason": "nan"}
        audio, durations, found = self.label(audio, ids)
        return audio, durations, {**extra, **found}

    def label(self, audio: np.ndarray, ids: list[int]) -> tuple[np.ndarray, np.ndarray | None, dict]:
        """The labels of 24 kHz audio that says `ids` (no pads): the audio in whole frames, the durations and the fields for the row
        (a "reason" refuses the clip). `prosody` then gives the pitch, the voicing and the energy."""
        extra = {}
        frames = max(1, -(-len(audio) // self.config.hop))
        audio = from_pcm(to_pcm(np.pad(audio, (0, frames * self.config.hop - len(audio)))))
        labels = self._prosody_now(audio, frames)
        if self._aligner is None:
            self._aligner = sound_times.Aligner(self.device, self.short, self.hiss_end)
        padded = [0, *ids, 0]
        durations, distance = self._aligner(padded, audio, SAMPLE_RATE, labels[:, 2])
        extra["phone_distance"] = round(float(distance), 4)
        if durations is None:
            return audio, None, {**extra, "reason": "align"}
        if distance > sound_times.MAX_DISTANCE:
            return audio, None, {**extra, "reason": f"phonemes: {distance:.3f}"}
        self._labels = phonevoice.relabel_clip(padded, durations, labels, offset=0)
        return audio, durations, extra

    def _prosody_now(self, audio, frames) -> np.ndarray:
        from .prosody import prosody

        if self._rmvpe is None:
            from .rmvpe import Rmvpe

            self._rmvpe = Rmvpe(self.rmvpe_dir, self.device)
        return prosody(audio, frames, tracker=self._rmvpe)

    def prosody(self, audio, frames):
        """The labels of the last `voice` (it must be the clip of `audio`): a done future."""
        if self._labels is None or len(self._labels) != frames:
            raise RuntimeError("no labels for this clip: call voice first")
        labels, self._labels = self._labels, None
        future = concurrent.futures.Future()
        future.set_result((labels, 0.0))
        return future

