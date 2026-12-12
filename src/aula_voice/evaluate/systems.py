"""The systems of the gate, and their speech for each cue of the test set (on the CPU).

A system is given as `NAME=KIND[:PATH][:voice=N]`, or only `KIND`:

- `kokoro`: Kokoro v1.0 `bf_emma`, the pinned ONNX (aula_voice.data.pins). No path.
- `tiny-voca:PATH`: a tiny-voca ONNX export (tokens, stress, voice, speed, pitch_shift, pitch_range
  in; audio, durations out) with tiny-voca's own front end. The default voice is 1 (M2, the voice
  aula uses). Run 0 is a tiny-voca model trained here: `run0=tiny-voca:runs/run0/model.onnx:voice=0`.
- `student:PATH`: an ONNX export of the student (aula_voice.export: input_ids, voice, speed in). If the
  graph also has a `given_durations` input (the speed-check export), it gets Kokoro's durations.

Each system is called as aula calls it: Kokoro and the student get the token ids of aula's own text
code (`aula tokens` of the pinned npm package, aula_voice.aula_text): one call per batch of the cue,
with aula's cut above 510 tokens (`splitPhonemes`). The silence at both ends of each batch is cut
(aula's `trimSpan`), and the pause that the last mark of a batch calls for follows it (aula's
`pauseAfter`). tiny-voca gets one call per sentence, joined as aula joins them.
"""

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import aula_text
from .cues import file_name, write_atomic

SAMPLE_RATE = 24000
KINDS = ("kokoro", "tiny-voca", "student")
# aula's `pauseAfter`: the silence after a batch (not the last) that ends with a sentence or a clause mark.
SENTENCE_MARKS, CLAUSE_MARKS = ".!?…", ",;:"
SENTENCE_PAUSE, CLAUSE_PAUSE = 0.25, 0.1
PEAK = 0.99


@dataclass
class System:
    name: str
    kind: str
    path: Path | None = None
    voice: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def spec(self) -> str:
        out = f"{self.name}={self.kind}"
        if self.path:
            out += f":{self.path}"
        if self.voice is not None:
            out += f":voice={self.voice}"
        return out


def parse_system(text: str) -> System:
    head, *rest = text.split(":")
    name, _, kind = head.partition("=")
    kind = kind or name
    if kind not in KINDS:
        raise ValueError(f"{text!r}: the kind must be one of {', '.join(KINDS)}")
    path = voice = None
    for part in rest:
        if part.startswith("voice="):
            voice = int(part.removeprefix("voice="))
        elif part:
            path = Path(part)
    if kind == "kokoro" and path:
        raise ValueError(f"{text!r}: Kokoro is the pinned model; give no path")
    if kind != "kokoro" and not path:
        raise ValueError(f"{text!r}: give the path of the ONNX file")
    if kind == "tiny-voca" and voice is None:
        voice = 1
    if kind == "student" and voice is None:
        voice = 0
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"{text!r}: the name may have only letters, digits, '.', '_' and '-'")
    return System(name, kind, path, voice)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def trim_span(audio: np.ndarray) -> tuple[int, int]:
    """The non-silent span of `audio`: aula's `trimSpan` (librosa's `trim`, 60 dB, frames of 2048,
    hop 512, centred)."""
    frame, hop = 2048, 512
    count = 1 + len(audio) // hop
    padded = np.pad(audio.astype(np.float64), (frame // 2, frame // 2 + hop))
    rms = np.array([np.sqrt(np.mean(padded[f * hop : f * hop + frame] ** 2)) for f in range(count)])
    db = 20 * np.log10(np.maximum(rms, 1e-5))
    loud = np.nonzero(db - db.max() > -60)[0]
    if not len(loud):
        return 0, 0
    return int(loud[0] * hop), int(min(len(audio), (loud[-1] + 1) * hop))


def token_edges(durations, samples: int) -> list[int]:
    """aula's `tokenEdges`: the sample where each token starts, and the end."""
    frames = np.concatenate(([0], np.cumsum(np.asarray(durations, dtype=np.int64))))
    total = int(frames[-1])
    return [int(np.round(f * samples / total)) if total else 0 for f in frames]


def limited(audio: np.ndarray) -> np.ndarray:
    loudest = float(np.abs(audio).max()) if len(audio) else 0.0
    return audio * (PEAK / loudest) if loudest > PEAK else audio


def pause_after(phonemes: str) -> float:
    """aula's `pauseAfter`: seconds of silence after a batch that ends with these phonemes."""
    last = phonemes.rstrip()[-1:]
    if last and last in SENTENCE_MARKS:
        return SENTENCE_PAUSE
    if last and last in CLAUSE_MARKS:
        return CLAUSE_PAUSE
    return 0.0


def session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class KokoroLabels:
    """Kokoro's phonemes, token ids (no pads) and durations (Kokoro frames, with pads) for each
    batch of a cue, as aula makes them (`aula tokens`). The durations are made only when they are
    asked for (they need a Kokoro run). The cache holds the aula pin: another pin empties it."""

    def __init__(self, kokoro_dir: Path, cache: Path, language: str | None = None, voice: str | None = None):
        self.kokoro_dir = kokoro_dir
        self.cache_path = cache
        self.language = language  # None is English: aula tokens gets no language flag
        self.voice = voice  # None loads bf_emma
        saved = json.loads(cache.read_text()) if cache.exists() else {}
        same_pin = saved.get("aula") == aula_text.PIN and saved.get("language") == language
        self.cache = saved.get("cues", {}) if same_pin else {}
        self._kokoro = None

    def prepare(self, cues: list[dict]):
        """Get the batches of the cues that are not in the cache: one call of `aula tokens`."""
        missing = [c for c in cues if c["id"] not in self.cache]
        if not missing:
            return
        texts = [c["text"] for c in missing]
        found = aula_text.token_batches(texts) if self.language is None else aula_text.token_batches(texts, language=self.language)
        for cue, batches in zip(missing, found):
            if not batches:
                raise ValueError(f"cue {cue['id']} has no phonemes")
            self.cache[cue["id"]] = batches
        self.save()

    def batches(self, cue: dict) -> list[dict]:
        self.prepare([cue])
        return self.cache[cue["id"]]

    def kokoro(self):
        if self._kokoro is None:
            from ..data.kokoro import Kokoro

            self._kokoro = Kokoro(self.kokoro_dir, "cpu") if self.voice is None else Kokoro(self.kokoro_dir, "cpu", voice=self.voice)
        return self._kokoro

    def durations(self, cue: dict) -> list[list[int]]:
        batches = self.batches(cue)
        for batch in batches:
            if "durations" not in batch:
                _, frames = self.kokoro()(batch["ids"], 1.0)
                batch["durations"] = frames.tolist()
        return [b["durations"] for b in batches]

    def save(self):
        payload = {"aula": aula_text.PIN, "cues": self.cache}
        if self.language:
            payload["language"] = self.language
        write_atomic(self.cache_path, json.dumps(payload, ensure_ascii=False))


class TinyVocaFrontend:
    """tiny-voca's model calls for each cue, made in tiny-voca's own environment and cached."""

    def __init__(self, root: Path | None, cache: Path):
        self.root = root
        self.cache_path = cache
        self.cache = json.loads(cache.read_text()) if cache.exists() else {}

    def prepare(self, cues: list[dict]):
        missing = [c for c in cues if c["id"] not in self.cache]
        if not missing:
            return
        if self.root is None:
            raise ValueError("tiny-voca's front end needs a clone of tiny-voca with its environment: --tiny-voca DIR")
        python = self.root / ".venv" / "bin" / "python"
        script = Path(__file__).with_name("tiny_voca_frontend.py")
        env = {**os.environ, "DIZIONE_DATA": str(self.root / "weights" / "phonemizer"), "TINY_VOCA_FRONTEND": "own"}
        result = subprocess.run([str(python), "-I", str(script)], input=json.dumps([c["text"] for c in missing]),
                                capture_output=True, text=True, env=env, check=False)
        if result.returncode:
            raise RuntimeError(f"tiny-voca's front end failed:\n{result.stderr}")
        for cue, calls in zip(missing, json.loads(result.stdout)):
            self.cache[cue["id"]] = calls
        write_atomic(self.cache_path, json.dumps(self.cache))

    def calls(self, cue: dict) -> list[dict]:
        return self.cache[cue["id"]]


class Synthesizer:
    def __init__(self, system: System, labels: KokoroLabels, tiny: TinyVocaFrontend):
        self.system = system
        self.labels = labels
        self.tiny = tiny
        if system.kind == "kokoro":
            self.model = labels.kokoro()
            self.path = labels.kokoro_dir / "model.onnx"
        else:
            self.path = system.path
            self.session = session(system.path)
            self.inputs = {i.name for i in self.session.get_inputs()}

    def __call__(self, cue: dict) -> np.ndarray:
        kind = self.system.kind
        if kind == "tiny-voca":
            return self.tiny_voca(self.tiny.calls(cue))
        pieces = []
        batches = self.labels.batches(cue)
        given = self.labels.durations(cue) if kind == "student" and "given_durations" in self.inputs else None
        for number, batch in enumerate(batches):
            if kind == "kokoro":
                audio, frames = self.model(batch["ids"], 1.0)
                batch["durations"] = frames.tolist()
            else:
                feed = {"input_ids": np.array([[0, *batch["ids"], 0]], np.int64),
                        "voice": np.array([self.system.voice], np.int64), "speed": np.array([1.0], np.float32)}
                if given is not None:
                    feed["given_durations"] = 2 * np.array([given[number]], np.int64)
                audio = self.session.run(["audio"], feed)[0][0]
            head, tail = trim_span(audio)
            pieces.append(audio[head:tail])
            if number < len(batches) - 1:
                pieces.append(np.zeros(int(pause_after(batch["phonemes"]) * SAMPLE_RATE), np.float32))
        return np.concatenate(pieces).astype(np.float32)

    def tiny_voca(self, calls: list[dict]) -> np.ndarray:
        """aula's `speakTinyVoca`: the sentences joined as they come, without the start token of the
        first and the end token of the last, scaled down if louder than 0.99."""
        pieces = []
        for call in calls:
            audio, durations = self.session.run(["audio", "durations"], {
                "tokens": np.array([call["ids"]], np.int64), "stress": np.array([call["stress"]], np.int64),
                "voice": np.array([self.system.voice], np.int64), "speed": np.array([1.0], np.float32),
                "pitch_shift": np.array([0.0], np.float32), "pitch_range": np.array([1.0], np.float32)})
            audio = audio.reshape(-1)
            pieces.append((audio, token_edges(durations[0], len(audio))))
        head = pieces[0][1][1]
        last_audio, last_edges = pieces[-1]
        tail = len(last_audio) - last_edges[-2]
        joined = np.concatenate([p[0] for p in pieces])
        return limited(joined[head : len(joined) - tail]).astype(np.float32)


def synthesize(system: System, cues: list[dict], folder: Path, labels: KokoroLabels, tiny: TinyVocaFrontend) -> dict:
    """The audio of each cue in `folder/<cue>.wav` (16-bit, 24 kHz) and `folder/index.json`. A cue
    that is already there is not made again, unless the model file changed. Each file is written to a
    temporary name and then renamed, and the index is written after each cue, so a stop at any moment
    loses at most one cue."""
    folder.mkdir(parents=True, exist_ok=True)
    synthesizer = Synthesizer(system, labels, tiny)
    model_sha = file_sha256(synthesizer.path)
    index_path = folder / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    # tiny-voca has its own front end: aula's pin does not change its audio.
    text = aula_text.PIN if system.kind != "tiny-voca" else None
    if index.get("model_sha256") != model_sha or index.get("spec") != system.spec or index.get("aula") != text:
        index = {"spec": system.spec, "model_sha256": model_sha, "model_bytes": synthesizer.path.stat().st_size,
                 "aula": text, "cues": {}}
    for number, cue in enumerate(cues):
        wav = folder / f"{file_name(cue['id'])}.wav"
        if cue["id"] in index["cues"] and wav.exists():
            continue
        start = time.perf_counter()
        audio = synthesizer(cue)
        spent = time.perf_counter() - start
        temporary = wav.with_name(wav.name + ".part")
        sf.write(temporary, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
        os.replace(temporary, wav)
        index["cues"][cue["id"]] = {"file": wav.name, "seconds": len(audio) / SAMPLE_RATE, "compute_seconds": spent}
        print(f"{system.name} {number + 1}/{len(cues)} {cue['id']}: {len(audio) / SAMPLE_RATE:.1f} s", flush=True)
        write_atomic(index_path, json.dumps(index, indent=1))
        if number % 8 == 7:
            labels.save()
    labels.save()
    write_atomic(index_path, json.dumps(index, indent=1))
    return index
