"""The f16 weights of a release: smaller, lossy, and not byte-identical to the fp32 master.

    uv run --frozen python -m aula_voice.f16 RELEASE_DIR OUT_DIR [--no-onnx]

RELEASE_DIR holds the release files (`model.safetensors` and `config.json`, see aula_voice.release). The
command writes two formats to OUT_DIR, each with the ONNX reference of its dequantized weights:

    model.f16.safetensors                    Every tensor rounded to the nearest float16 (ties to even).
    model.f16-dequantized.onnx               The ONNX graph of aula_voice.export with those values as float32.
    model.f16-text-fp32.safetensors          The same, but the text side keeps its float32 tensors (`TEXT_SIDE`: the
    model.f16-text-fp32-dequantized.onnx     token and voice tables, the text encoder, the duration predictor).

Why the second format: with every tensor in float16, the durations of 17 of the 102 cues of aula's `projects/`
change by one frame (12.5 ms) against fp32 (the audio after the change moves in time). With the text side in
float32, no duration of those 102 cues changes. The text side is 1.7M of the 8.4M weights. Refer to the PR that
added this file for the numbers.

The engine of aula (aula-tts) reads float16 weights and widens each value to float32 for the math (dtype "f16" of
its weight file), so the model that it runs is the one of `dequantize`: the fp32 model with the rounded weights.
The ONNX file is the reference for a byte-parity check of that model (aula#433): its weights are exactly the values
that the engine reads. Only the weights are rounded; the activations stay float32.

Float16 cannot hold every float32 value, so this is a lossy format. The audio is not byte-identical with the audio
of the fp32 model. `compare` measures the difference of two models on token ids.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .export import export
from .model import Student
from .release import METADATA, load, sha256

F16_WEIGHTS = "model.f16.safetensors"
F16_ONNX = "model.f16-dequantized.onnx"
MIXED_WEIGHTS = "model.f16-text-fp32.safetensors"
MIXED_ONNX = "model.f16-text-fp32-dequantized.onnx"
# The tensors that decide the durations: the token and voice tables, the text encoder, the duration predictor.
TEXT_SIDE = ("tokens.", "voices.", "encoder.", "duration.")
# The text side and the tensors that decide the pitch, the voicing and the energy of each frame (frame transformer
# A and its output layer, and the frame features before it). With the head convnext-src, a tiny change of F0 moves
# the running phase of the source, so this keeps F0 equal to fp32 (issue #99).
TEXT_PROSODY_SIDE = (*TEXT_SIDE, "frame_position.", "frame_voices.", "prosody_stack.", "prosody_head.")
HALF_MAX = float(torch.finfo(torch.float16).max)


def quantize(state, keep=()):
    """The tensors of `state` rounded to float16, except those whose name starts with a prefix of `keep`
    (they stay float32). Fails when a value does not fit (|x| > 65504)."""
    out = {}
    for name, tensor in state.items():
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} is {tensor.dtype}, not float32")
        if name.startswith(tuple(keep)):
            out[name] = tensor.contiguous().clone()
            continue
        if not torch.isfinite(tensor).all() or tensor.abs().max() > HALF_MAX:
            raise ValueError(f"{name} has a value that float16 cannot hold")
        out[name] = tensor.to(torch.float16).contiguous().clone()
    return out


def dequantize(state):
    """The float16 tensors of `state` as float32: exactly the values of the half tensors."""
    return {name: tensor.to(torch.float32).contiguous().clone() for name, tensor in state.items()}


def rounding_report(state, keep=()):
    """How the rounding changed the weights of `state` (float32 tensors): counts and errors."""
    half = dequantize(quantize(state, keep))
    total = changed = flushed = 0
    worst = 0.0
    for name, tensor in state.items():
        diff = (half[name] - tensor).abs()
        total += tensor.numel()
        changed += int((diff != 0).sum())
        flushed += int(((half[name] == 0) & (tensor != 0)).sum())
        kept = (half[name] != 0) & (tensor != 0)
        if kept.any():
            worst = max(worst, float((diff[kept] / tensor[kept].abs()).max()))
    return {"values": total, "changed": changed, "flushed_to_zero": flushed, "max_relative_error_kept": worst}


def half_model(model, keep=()):
    """A Student with the weights of `model` rounded to float16 and widened again (what the engine runs),
    except the tensors that `keep` names."""
    other = Student(model.config)
    other.load_state_dict(dequantize(quantize(model.state_dict(), keep)))
    return other.eval()


def write_f16(release_dir, out_dir, onnx=True):
    """Write the f16 files of the release folder `release_dir` to `out_dir`. Returns their paths."""
    release_dir, out = Path(release_dir), Path(out_dir)
    model = load(release_dir)
    state = {name: tensor.detach().clone() for name, tensor in sorted(model.state_dict().items())}
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for weights, reference, keep in ((F16_WEIGHTS, F16_ONNX, ()), (MIXED_WEIGHTS, MIXED_ONNX, TEXT_SIDE)):
        save_file(quantize(state, keep), str(out / weights), metadata=METADATA)
        paths.append(out / weights)
        if onnx:
            paths.append(export(half_model(model, keep), out / reference))
    return paths


def load_f16(path, config):
    """The Student of an f16 weight file (`model.f16*.safetensors`): its values widened to float32."""
    model = Student(config)
    model.load_state_dict(dequantize(load_file(str(path))))
    return model.eval()


def speak(model, batches, voice=0):
    """The audio and the durations (frames of `hop` samples) of the Kokoro runs `batches`
    (lists of token ids without the pads), joined in order. A float32 array and a list of integers."""
    waves, durations = [], []
    with torch.inference_mode():
        for ids in batches:
            tokens = torch.tensor([[0, *ids, 0]])
            wave, samples, frames = model.synthesize(tokens, torch.tensor([tokens.shape[1]]), torch.tensor([voice]))
            waves.append(wave[0, : int(samples[0])].float().numpy())
            durations += frames[0].tolist()
    return np.concatenate(waves), durations


def snr_db(reference, other):
    """The signal-to-noise ratio of `other` against `reference`, in dB (inf for equal audio)."""
    noise = float(np.sum((reference.astype(np.float64) - other.astype(np.float64)) ** 2))
    if noise == 0:
        return float("inf")
    return 10 * float(np.log10(np.sum(reference.astype(np.float64) ** 2) / noise))


def compare(reference, other):
    """The difference of two renderings `(audio, durations)` of the same text."""
    (wave_a, frames_a), (wave_b, frames_b) = reference, other
    same_length = wave_a.shape == wave_b.shape
    count = min(wave_a.size, wave_b.size)
    return {
        "samples": [int(wave_a.size), int(wave_b.size)],
        "same_samples": same_length,
        "same_durations": frames_a == frames_b,
        "max_duration_difference_frames": max((abs(a - b) for a, b in zip(frames_a, frames_b)), default=0),
        "snr_db": snr_db(wave_a[:count], wave_b[:count]),
        "max_sample_difference": float(np.max(np.abs(wave_a[:count] - wave_b[:count]))) if count else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Write the f16 weights of a release (lossy, not byte-identical)")
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--no-onnx", action="store_true", help="Do not write the ONNX references")
    args = parser.parse_args()
    model = load(args.release_dir)
    state = {n: t.detach() for n, t in model.state_dict().items()}
    print("f16:", rounding_report(state))
    print("f16-text-fp32:", rounding_report(state, TEXT_SIDE))
    for path in write_f16(args.release_dir, args.out_dir, onnx=not args.no_onnx):
        print(f"{sha256(path)}  {path.name}  {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
