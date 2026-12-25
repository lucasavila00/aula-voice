"""Kokoro audio on the student's own pitch (issue #120).

At inference the head gets the student's own prosody (pitch, voicing, energy), but in training it got
Kokoro's labels with Kokoro's audio. When the head instead gets its own prosody with Kokoro's audio
(#117, arms 27 and 28), the target asks for harmonics at a pitch that the input does not have, and the
head learns to blur them.

Here the target agrees with the input: Kokoro makes each clip again with the F0 curve and the voicing
that a student checkpoint predicts for it. Kokoro's own F0 curve (`kokoro.F0_TENSOR`) becomes a graph
input; its durations, energy and voice stay. The new set keeps the ids, durations and prosody labels
(the predictors still learn Kokoro's prosody); it has the new audio, and `condition.npy`: the
student's hard prosody per frame (`Student.hard_prosody`), the exact input of the acoustic stack and
the head for that audio. Train with `--stored-condition`.

Usage: python -m aula_voice.data.ownpitch SOURCE_SET OUT_SET --checkpoint MILESTONE.pt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .build import ARRAYS, atomic_write, npy_bytes, read_rows, sha256, to_pcm
from .kokoro import F0_HOP, F0_TENSOR, MAX_TOKENS, STYLE
from .phonevoice import _link

F0_INPUT = "f0_in"


def with_f0_input(model):
    """The ONNX `model` (a ModelProto, changed in place and returned) with Kokoro's F0 curve as the
    graph input `f0_in` [1, frames] (Hz; unvoiced: 0). The decoder reads the input; the predicted
    curve is no longer used."""
    import onnx

    if F0_TENSOR not in {o for n in model.graph.node for o in n.output}:
        raise RuntimeError(f"the graph has no tensor {F0_TENSOR}")
    for node in model.graph.node:
        node.input[:] = [F0_INPUT if name == F0_TENSOR else name for name in node.input]
    model.graph.input.append(onnx.helper.make_tensor_value_info(F0_INPUT, onnx.TensorProto.FLOAT, [1, "f0_frames"]))
    return model


class PitchedKokoro:
    """Kokoro that makes its audio on a given F0 curve."""

    def __init__(self, directory: Path, device: str = "cuda", voice: str | None = None):
        import onnx
        import onnxruntime as ort

        from .pins import KOKORO_VOICE, kokoro_files

        voice = voice or KOKORO_VOICE
        files = kokoro_files(directory, voice)
        self.voice = voice
        self.styles = np.fromfile(files[f"{voice}.bin"], dtype="<f4").reshape(-1, STYLE)
        options = ort.SessionOptions()
        options.use_deterministic_compute = True
        options.log_severity_level = 3
        ort.set_default_logger_severity(3)
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}), *providers]
        graph = with_f0_input(onnx.load(str(files["model.onnx"]))).SerializeToString()
        self.session = ort.InferenceSession(graph, options, providers=providers)
        if device == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX Runtime has no CUDA here")

    def __call__(self, ids: list[int], f0: np.ndarray, speed: float) -> np.ndarray:
        """The audio (float32, 24 kHz) of `ids` (no pads) on `f0` (Hz, one value per 300 samples)."""
        if not 0 < len(ids) <= MAX_TOKENS:
            raise ValueError(f"{len(ids)} tokens; Kokoro takes 1 to {MAX_TOKENS}")
        audio = self.session.run(["waveform"], {
            "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
            "style": self.styles[min(len(ids), len(self.styles)) - 1][None],
            "speed": np.array([speed], dtype=np.float32),
            F0_INPUT: np.asarray(f0, np.float32)[None],
        })[0][0]
        if len(audio) != len(f0) * F0_HOP:
            raise RuntimeError(f"{len(audio)} samples for an F0 curve of {len(f0)} values")
        return np.ascontiguousarray(audio, dtype=np.float32)


def own_prosody(student, ids: np.ndarray, durations: np.ndarray):
    """The student's hard prosody for one clip on its set durations (`ids` with the pads), as
    Student.synthesize gives it to the acoustic stack and the head, and the F0 curve in Hz that it
    means (0 where unvoiced). Returns `(condition [frames, 3] float32, f0 [frames] float32)`."""
    import torch

    c = student.config
    device = next(student.parameters()).device
    tokens = torch.as_tensor(np.asarray(ids, np.int64), device=device)[None]
    lengths = torch.tensor([tokens.shape[1]], device=device)
    speakers = torch.zeros(1, dtype=torch.long, device=device)
    with torch.no_grad():
        hidden, mask = student.encode(tokens, lengths, speakers)
        steps = torch.as_tensor(np.asarray(durations, np.int64), device=device)[None]
        frames, frame_mask, _, owner = student.expand(hidden, steps, mask, speakers)
        _, prediction = student.predict_prosody(frames, frame_mask, tokens)
        own = prediction.float().clone()
        vowel = student.vowel_tokens[tokens].gather(1, owner) & frame_mask
        own[..., 1] = torch.where(vowel, own[..., 1].clamp_min(2.0), own[..., 1])
        condition = student.hard_prosody(own)[0]
        f0 = (c.pitch_reference_hz * torch.exp(condition[:, 0])).clamp(c.f0_min, c.f0_max) * condition[:, 1]
    return condition.cpu().numpy().astype(np.float32), f0.cpu().numpy().astype(np.float32)


def relabel(source: Path, out: Path, student, speak, log=print) -> dict:
    """Copy the set `source` to `out` with Kokoro audio on the student's own pitch.

    `speak(ids_without_pads, f0, speed) -> audio` makes the audio (PitchedKokoro). The ids,
    durations and prosody are hard links; `audio.npy`, `condition.npy`, `rows.jsonl`, `done.json` and
    `manifest.json` are new. Rows that are not kept get no new audio and a zero condition. It makes
    only the shards that are missing."""
    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve():
        raise ValueError("write the new set to another folder: the source set must not change")
    manifest = json.loads((source / "manifest.json").read_text())
    made = {**manifest["settings"], "own_pitch": {"issue": 120, "student": getattr(student, "source", "")}}
    shard_sha, made_now = {}, 0
    for name in manifest["shard_dirs"]:
        old, new = source / name, out / name
        done = json.loads((old / "done.json").read_text())
        fresh = None
        if (new / "done.json").is_file():
            fresh = json.loads((new / "done.json").read_text())
            if fresh.get("settings") != made or fresh.get("relabeled", {}).get("from_files") != done["files"]:
                fresh = None
        if fresh is None:
            began = time.time()
            if new.exists():
                import shutil

                shutil.rmtree(new)
            new.mkdir(parents=True)
            rows = read_rows(old)
            ids = np.load(old / "ids.npy", mmap_mode="r")
            durations = np.load(old / "durations.npy", mmap_mode="r")
            audio = np.load(old / "audio.npy").copy()
            frames_total = len(np.load(old / "prosody.npy", mmap_mode="r"))
            condition = np.zeros((frames_total, 3), np.float32)
            for row in rows:
                if not row["kept"]:
                    continue
                tokens, frames, samples = slice(*row["tokens"]), slice(*row["frames"]), slice(*row["audio"])
                own, f0 = own_prosody(student, ids[tokens], durations[tokens])
                if len(f0) != frames.stop - frames.start:
                    raise RuntimeError(f"{row['id']}: {len(f0)} frames of prosody for {frames.stop - frames.start}")
                wave = speak([int(i) for i in ids[tokens][1:-1]], f0, float(row.get("speed", 1.0)))
                if len(wave) != samples.stop - samples.start:
                    raise RuntimeError(f"{row['id']}: {len(wave)} samples, the set has {samples.stop - samples.start}")
                pcm = to_pcm(wave)
                row["own_pitch_clipped"] = int((np.abs(wave) > 1.0).sum())
                audio[samples] = pcm
                condition[frames] = own
            hashes = {}
            for array in (*ARRAYS, "condition"):
                if array in ("audio", "condition"):
                    data = npy_bytes(audio if array == "audio" else condition)
                    atomic_write(new / f"{array}.npy", data)
                    hashes[f"{array}.npy"] = sha256(data)
                else:
                    _link(old / f"{array}.npy", new / f"{array}.npy")
                    hashes[f"{array}.npy"] = done["files"][f"{array}.npy"]
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            hashes["rows.jsonl"] = sha256(data)
            atomic_write(new / "rows.jsonl", data)
            fresh = {**done, "settings": made, "files": hashes,
                     "relabeled": {"from_files": done["files"], "audio": "own pitch (#120)",
                                   "stats": {"wall_s": round(time.time() - began, 3)}}}
            atomic_write(new / "done.json", json.dumps(fresh, indent=1, ensure_ascii=False).encode())
            made_now += 1
            log(json.dumps({"shard": name, "kept": fresh.get("kept"), "wall_s": fresh["relabeled"]["stats"]["wall_s"]}))
        shard_sha[str(fresh["shard"])] = sha256(json.dumps(fresh["files"], sort_keys=True))
    result = {**manifest, "settings": made, "made_now": made_now, "shard_sha256": shard_sha,
              "relabeled_from": {"set": str(source), "shard_sha256": manifest["shard_sha256"]}}
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    return result


def main(argv=None):
    import torch

    from ..listen import student_from_checkpoint

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True, help="the student whose pitch Kokoro plays")
    p.add_argument("--kokoro-dir", type=Path, default=Path("data/kokoro"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    student = student_from_checkpoint(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    student = student.to(args.device).eval()
    student.source = f"{args.checkpoint.parent.name}/{args.checkpoint.name}"
    from .pins import KOKORO_VOICE

    manifest = json.loads((args.source / "manifest.json").read_text())
    voice = manifest.get("settings", {}).get("voice", KOKORO_VOICE)
    relabel(args.source, args.out, student, PitchedKokoro(args.kokoro_dir, args.device, voice))


if __name__ == "__main__":
    main()
