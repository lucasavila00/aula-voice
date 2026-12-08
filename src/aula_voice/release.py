"""The release files: the raw fp32 master weights, the settings to run them, and the ONNX reference graph.

    uv run --frozen python -m aula_voice.release CHECKPOINT OUT_DIR [--no-onnx]

It writes three files to OUT_DIR:

    model.safetensors  The Student's fp32 weights, by their PyTorch names (the checkpoint's `model` state dict).
    config.json        All that is necessary to make the Student again and run it (see `release_config`).
    model.onnx         The ONNX graph of aula_voice.export, for parity checks.

The bytes of model.safetensors and config.json are the same on each export of the same checkpoint: the
tensors are sorted by name, the metadata is fixed, and the JSON keys are sorted. Engine formats are not
made here: aula makes them from these files (aula#433). A release has no f16 files.
"""

import argparse
import hashlib
from dataclasses import asdict
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .config import REMOVED, Config
from .export import INPUTS, OUTPUTS, export
from .model import Student
from .text import PAD, VOCAB_SIZE, VOWEL_IDS

FORMAT = "aula-voice-raw"
FORMAT_VERSION = 1
WEIGHTS = "model.safetensors"
CONFIG = "config.json"
ONNX = "model.onnx"
METADATA = {"format": "pt"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def student_config(config):
    """Every setting of `config`, also at its default (issue #140): aula checks each one and refuses a missing
    key. A model with an aperiodic part also gets `aperiodic_noise` "time": the setting was removed (#160), but
    aula's engine reads a missing key as the fixed phase table of v0.2.11 and earlier."""
    value = asdict(config) | {"speakers": list(config.speakers)}
    if config.head == "convnext-src" and config.source_aperiodic:
        value["aperiodic_noise"] = REMOVED["aperiodic_noise"]
    return value


def release_config(config, state, checkpoint_sha256, step=None):
    """The contents of config.json."""
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "architecture": "aula_voice.model.Student",
        "student_config": student_config(config),
        "sample_rate": config.sample_rate,
        "hop": config.hop,
        "voices": list(config.speakers),
        "tokens": {
            "table": "Kokoro v1.0 (src/aula_voice/kokoro_vocab.json)",
            "size": VOCAB_SIZE,
            "pad_id": PAD,
            "pad": "at both ends",
            # The model keeps the frames of these tokens voiced. It is not a weight, so it is here.
            # Empty when the model has no such rule (Config.voiced_vowels off, run 4).
            "vowel_ids": list(VOWEL_IDS) if config.voiced_vowels else [],
        },
        "inputs": {
            INPUTS[0]: {"dtype": "int64", "shape": [1, "N"], "note": "Kokoro token ids, with the pad id at both ends"},
            INPUTS[1]: {"dtype": "int64", "shape": [1], "note": "index into voices"},
            INPUTS[2]: {"dtype": "float32", "shape": [1], "note": "1.0 = as predicted, larger is faster"},
        },
        "outputs": {
            OUTPUTS[0]: {"dtype": "float32", "shape": [1, "samples"], "note": "mono audio at sample_rate"},
            OUTPUTS[1]: {"dtype": "int64", "shape": [1, "N"], "note": "frames of hop samples for each input token"},
        },
        "weights": {
            "file": WEIGHTS,
            "dtype": "float32",
            "names": "PyTorch state dict of the Student",
            "tensors": len(state),
            "parameters": sum(t.numel() for t in state.values()),
        },
        "source_checkpoint": {"sha256": checkpoint_sha256, "step": step},
    }


def write_json(value, path):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"]) if "config" in state else Config()
    weights = state.get("model", state)
    return config, weights, state.get("step")


def release(checkpoint, out_dir, onnx=True):
    """Write the release files of `checkpoint` to `out_dir`. Returns their paths."""
    config, weights, step = read_checkpoint(checkpoint)
    model = Student(config)
    model.load_state_dict(weights)
    state = {name: tensor.detach().to(torch.float32).contiguous().clone()
             for name, tensor in sorted(model.state_dict().items())}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / WEIGHTS), metadata=METADATA)
    write_json(release_config(config, state, sha256(checkpoint), step), out / CONFIG)
    paths = [out / WEIGHTS, out / CONFIG]
    if onnx:
        paths.append(export(model.eval(), out / ONNX))
    return paths


def load(directory):
    """The Student of a release folder (model.safetensors and config.json), in eval mode."""
    directory = Path(directory)
    value = json.loads((directory / CONFIG).read_text(encoding="utf-8"))
    if value.get("format") != FORMAT or value.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{directory / CONFIG} is not {FORMAT} version {FORMAT_VERSION}")
    model = Student(Config.from_dict(value["student_config"]))
    model.load_state_dict(load_file(str(directory / WEIGHTS)))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Write the release files of a checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--no-onnx", action="store_true", help="Do not write model.onnx")
    args = parser.parse_args()
    for path in release(args.checkpoint, args.out_dir, onnx=not args.no_onnx):
        print(f"{sha256(path)}  {path.name}  {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
