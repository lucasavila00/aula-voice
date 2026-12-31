"""The release files: the raw fp32 master weights, the settings to run them, and the ONNX reference graph.

    uv run --frozen python -m aula_voice.release CHECKPOINT OUT_DIR [--no-onnx] [--g2p aula-en] [--breath-noise] [--eq EQ.json]
        [--text-model FOLDER SCALE.pt]

It writes three files to OUT_DIR:

    model.safetensors  The Student's fp32 weights, by their PyTorch names (the checkpoint's `model` state dict).
    config.json        All that is necessary to make the Student again and run it (see `release_config`).
    model.onnx         The ONNX graph of aula_voice.export, for parity checks.

The bytes of model.safetensors and config.json are the same on each export of the same checkpoint: the
tensors are sorted by name, the metadata is fixed, and the JSON keys are sorted. Engine formats are not
made here: aula makes them from these files (aula#433). A release has no f16 files.

`student_config.g2p` of config.json is the kind of phonemes that the voice reads (Config.g2p). It is left out for
misaki's. --g2p gives it for a checkpoint that does not have the setting (arm 44).
In the same way, --breath-noise gives Config.breath_noise, which is left out when it is off.
--eq gives Config.eq, the equalizer of the voice, from a JSON file. Only config.json has it: the weights and the ONNX graph
make the sound before the equalizer.

--text-model gives the language model of a voice with Config.text_states: its folder of the transformers library, and the
scale.pt of aula_voice.meaning. model.safetensors has its weights as `text_model.*`, and its vocabulary in the metadata.

A checkpoint with `parts` "durations" writes only the tensors of `tokens`, `voices`, `encoder` and
`duration`. Its model.onnx takes `input_ids` and `voice` and returns integer durations. A full student
keeps today's synthesis graph, and its config.json has no `parts` key.
"""

import argparse
import hashlib
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .config import AVERAGE, G2PS, LANGUAGE_EN, MISAKI, Config
from .export import INPUTS, OUTPUTS, TEXT_INPUTS, export, export_durations
from .model import TIMING_MODULES, Student
from .text import PAD, VOCAB_SIZE, VOWEL_IDS
from .text_model import TextModel

FORMAT = "aula-voice-raw"
FORMAT_VERSION = 1
WEIGHTS = "model.safetensors"
CONFIG = "config.json"
ONNX = "model.onnx"
METADATA = {"format": "pt"}
VOCABULARY = "vocabulary"   # the key of the pieces of the language model in the metadata of model.safetensors


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _student_config(config):
    """The student settings of config.json. English omits `language`. The full student omits `parts`. A voice that
    reads misaki's phonemes omits `g2p`, and a voice without the noise rule of a breath omits `breath_noise`,
    a voice without an equalizer omits `eq`, a voice without the levels of the highs omits `high_levels`, a voice without a number
    for how lively it reads omits `lively`, a voice with one text part omits `reading_encoder`, a voice
    that reads the sounds only omits `text_states`, and a voice that does not sample omits `prosody`.
    `context` is always false: aula's engine checks it (the context encoder was removed, Config.REMOVED)."""
    value = asdict(config) | {"speakers": list(config.speakers), "context": False}
    if value.get("language") == LANGUAGE_EN:
        del value["language"]
    if value.get("parts", "full") == "full":
        del value["parts"]
    if value.get("g2p", MISAKI) == MISAKI:
        value.pop("g2p", None)
    for name in ("prosody", "durations"):
        if value[name] == AVERAGE:
            del value[name]
    if not value["breath_noise"]:
        del value["breath_noise"]
    if not value["high_levels"]:
        del value["high_levels"]
    for name in ("pops", "reading_encoder", "text_states"):
        if not value[name]:
            del value[name]
    for name in ("lively", "eq"):
        if value[name] is None:
            del value[name]
    return value


def release_config(config, state, checkpoint_sha256, step=None):
    """The contents of config.json."""
    if config.parts == "durations":
        inputs = {
            "input_ids": {"dtype": "int64", "shape": [1, "N"], "note": "Kokoro token ids, with the pad id at both ends"},
            "voice": {"dtype": "int64", "shape": [1], "note": "index into voices"},
        }
        outputs = {
            "durations": {
                "dtype": "int64", "shape": [1, "N"],
                "note": "frames of hop samples for each input token, at speed 1",
            },
        }
    else:
        inputs = {
            INPUTS[0]: {"dtype": "int64", "shape": [1, "N"], "note": "Kokoro token ids, with the pad id at both ends"},
            INPUTS[1]: {"dtype": "int64", "shape": [1], "note": "index into voices"},
            INPUTS[2]: {"dtype": "float32", "shape": [1], "note": "1.0 = as predicted, larger is faster"},
        }
        if config.text_states:
            inputs |= {
                TEXT_INPUTS[0]: {"dtype": "int64", "shape": [1, "P"], "note": "the pieces of the words of the text, with [CLS] and [SEP]"},
                TEXT_INPUTS[1]: {"dtype": "int64", "shape": [1, "P"], "note": "the word or the mark of each piece, from 1; 0 for the ends"},
                TEXT_INPUTS[2]: {"dtype": "int64", "shape": [1, "N"], "note": "the word or the mark of each input token, from 1; 0 for none"},
            }
        outputs = {
            OUTPUTS[0]: {"dtype": "float32", "shape": [1, "samples"], "note": "mono audio at sample_rate"},
            OUTPUTS[1]: {"dtype": "int64", "shape": [1, "N"], "note": "frames of hop samples for each input token"},
        }
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "architecture": "aula_voice.model.Student",
        # Every setting, also at its default (issue #140): aula checks each one and refuses a missing key.
        # English omits the language, so an English config.json keeps its bytes. A Portuguese release writes it.
        # The full student omits `parts`, so an English config.json keeps its bytes. A timing model writes it.
        "student_config": _student_config(config),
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
        "inputs": inputs,
        "outputs": outputs,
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


def release(checkpoint, out_dir, onnx=True, g2p=None, breath_noise=False, eq=None, text_model=None):
    """Write the release files of `checkpoint` to `out_dir`. Returns their paths."""
    config, weights, step = read_checkpoint(checkpoint)
    if g2p:
        config = replace(config, g2p=g2p)
    if breath_noise:
        config = replace(config, breath_noise=True)
    if eq:
        config = replace(config, eq=eq)
    if config.parts == "durations":
        weights = {k: v for k, v in weights.items() if k.split(".", 1)[0] in TIMING_MODULES}
    if bool(config.text_states) != bool(text_model):
        raise ValueError("a voice with Config.text_states needs its language model (--text-model), and no other voice takes one")
    model = Student(config)
    model.load_state_dict(weights)
    if text_model:
        model.text_model = TextModel.of(*text_model)
    state = {name: tensor.detach().to(torch.float32).contiguous().clone()
             for name, tensor in sorted(model.state_dict().items())}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # One key only: safetensors writes several in a random order.
    save_file(state, str(out / WEIGHTS), metadata={VOCABULARY: model.text_model.vocabulary} if text_model else METADATA)
    write_json(release_config(config, state, sha256(checkpoint), step), out / CONFIG)
    paths = [out / WEIGHTS, out / CONFIG]
    if onnx:
        write = export_durations if config.parts == "durations" else export
        paths.append(write(model.eval(), out / ONNX))
    return paths


def load(directory):
    """The Student of a release folder (model.safetensors and config.json), in eval mode."""
    directory = Path(directory)
    value = json.loads((directory / CONFIG).read_text(encoding="utf-8"))
    if value.get("format") != FORMAT or value.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{directory / CONFIG} is not {FORMAT} version {FORMAT_VERSION}")
    model = Student(Config.from_dict(value["student_config"]))
    if model.config.text_states:
        with safe_open(str(directory / WEIGHTS), "pt") as file:
            model.text_model = TextModel(file.metadata()[VOCABULARY], file.get_slice("text_model.tokens.weight").get_shape()[1])
    model.load_state_dict(load_file(str(directory / WEIGHTS)))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Write the release files of a checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--no-onnx", action="store_true", help="Do not write model.onnx")
    parser.add_argument("--g2p", choices=G2PS, help="The phonemes that the voice reads, when the checkpoint does not say it")
    parser.add_argument("--breath-noise", action="store_true", help="Config.breath_noise, when the checkpoint does not say it")
    parser.add_argument("--eq", type=Path, help="A JSON file with the equalizer of the voice (Config.eq)")
    parser.add_argument("--text-model", type=Path, nargs=2, metavar=("FOLDER", "SCALE"), help="The language model of a voice with Config.text_states, and the scale of its states")
    args = parser.parse_args()
    eq = json.loads(args.eq.read_text(encoding="utf-8")) if args.eq else None
    for path in release(args.checkpoint, args.out_dir, onnx=not args.no_onnx, g2p=args.g2p,
                        breath_noise=args.breath_noise, eq=eq, text_model=args.text_model):
        print(f"{sha256(path)}  {path.name}  {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
