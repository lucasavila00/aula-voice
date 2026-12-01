"""Speed and size: each ONNX system on one WebAssembly thread in headless Chrome (bench/time.mjs),
against tiny-voca, as in step 1. Kokoro is not timed (it is the teacher, not a candidate).

The ratio of a system is its time per second of audio over tiny-voca's, on the same cue, and the
geometric mean over the cues. Above 1 is slower than tiny-voca.

Sizes: the ONNX file (fp32), and the fp16 file made by aula_voice.export.to_fp16.
"""

import hashlib
import json
import math
import subprocess
from pathlib import Path

from .cues import write_atomic
from .systems import KokoroLabels, System, TinyVocaFrontend, file_sha256

BENCH = Path(__file__).resolve().parents[3] / "bench"


def job_cues(cues: list[dict], labels: KokoroLabels, tiny: TinyVocaFrontend, need_given: bool) -> list[dict]:
    out = []
    for cue in cues:
        batches = labels.batches(cue)
        durations = labels.durations(cue) if need_given else [None] * len(batches)
        student = []
        for batch, frames in zip(batches, durations):
            call = {"input_ids": [0, *batch["ids"], 0]}
            if frames is not None:
                call["given_durations"] = [2 * f for f in frames]
            student.append(call)
        out.append({"id": cue["id"], "student": student, "tiny": tiny.calls(cue) if cue["id"] in tiny.cache else []})
    labels.save()
    return out


def has_input(path: Path, name: str) -> bool:
    import onnx

    return any(i.name == name for i in onnx.load(str(path), load_external_data=False).graph.input)


def time_systems(systems: list[System], cues: list[dict], labels: KokoroLabels, tiny: TinyVocaFrontend, folder: Path,
                 chrome: str | None = None) -> dict:
    graphs = [s for s in systems if s.kind != "kokoro"]
    if not (BENCH / "node_modules" / "onnxruntime-web").exists():
        raise RuntimeError(f"the speed check needs its packages: npm ci --prefix {BENCH}")
    need_given = any(s.kind == "student" and has_input(s.path, "given_durations") for s in graphs)
    folder.mkdir(parents=True, exist_ok=True)
    job = {"graphs": [{"name": s.name, "kind": s.kind, "path": str(s.path.resolve()), "voice": s.voice,
                       "sha256": file_sha256(s.path)} for s in graphs],
           "cues": job_cues(cues, labels, tiny, need_given), "out": str((folder / "speed.json").resolve())}
    # The same job (graphs, their bytes and the cues) is not timed again.
    job_sha = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    done = folder / "speed.json"
    if done.exists() and json.loads(done.read_text()).get("job_sha256") == job_sha:
        return json.loads(done.read_text())
    write_atomic(folder / "speed-job.json", json.dumps(job))
    command = ["node", str(BENCH / "time.mjs"), str(folder / "speed-job.json")] + ([chrome] if chrome else [])
    subprocess.run(command, check=True)
    result = {**json.loads(done.read_text()), "job_sha256": job_sha}
    write_atomic(done, json.dumps(result, indent=1))
    return result


def ratios(result: dict, baseline: str) -> dict:
    """For each system: real time factor (geometric mean of audio seconds per compute second) and the
    time ratio against `baseline` (geometric mean over the cues)."""
    geo = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))  # noqa: E731
    base = {r["id"]: r for r in result["results"][baseline]}
    out = {}
    for name, rows in result["results"].items():
        rows = [r for r in rows if r["seconds"] > 0 and base[r["id"]]["seconds"] > 0]
        out[name] = {
            "x_real_time": geo([r["seconds"] / (r["ms"] / 1000) for r in rows]),
            "vs_baseline": geo([(r["ms"] / r["seconds"]) / (base[r["id"]]["ms"] / base[r["id"]]["seconds"]) for r in rows]),
            "audio_seconds": sum(r["seconds"] for r in rows),
            "cues": len(rows),
        }
    return out


def sizes(system: System, path: Path, folder: Path) -> dict:
    """The fp32 size, and the size after aula_voice.export.to_fp16 (None if the conversion fails)."""
    out = {"fp32_mb": path.stat().st_size / 1e6, "fp16_mb": None}
    if system.kind == "kokoro":
        return out
    half = folder / f"{system.name}.fp16.onnx"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        from ..export import to_fp16

        source = folder / f"{system.name}.fp16.source"
        sha = file_sha256(path)
        if not (half.exists() and source.exists() and source.read_text() == sha):
            temporary = folder / f"{system.name}.part.onnx"
            to_fp16(path, temporary)
            temporary.replace(half)
            write_atomic(source, sha)
        out["fp16_mb"] = half.stat().st_size / 1e6
    except Exception as error:  # noqa: BLE001 - a graph the converter cannot take has no fp16 size
        out["fp16_error"] = f"{type(error).__name__}: {error}"[:200]
    return out
