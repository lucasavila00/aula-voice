"""Join two trainings of the pretraining: the sound part of one checkpoint in the voice of another. The result is the checkpoint of a release.

    python -m aula_voice.join --sound <checkpoint of pretrain.py --sound-part> --voice <checkpoint of learn_reading or learn_flow> --out <file>

The sound part is `acoustic_stack` and `head`, and `Config.pops`. All else is that of `--voice`. The sound part reads the states of the other parts,
so it must have trained on the same ones: this stops if they differ. A sound part of `pretrain.py --text-part` brings the ones that it reads (`TEXT_PART`). Only the row of the hyphen in the token table may differ, which
`aula_voice.learn_symbol` trains.
"""

import argparse
import dataclasses
from pathlib import Path

import torch

from .config import Config
from .learn_reading import ALONE, COPIES
from .learn_symbol import HYPHEN
from .model import Student
from .pretrain import TEXT_PART, atomic_save

SOUND = ("acoustic_stack", "head")
OWN = (*COPIES.values(), *ALONE)   # what the sound part does not read


def join(sound, voice, text_part=False):
    """(the Config, the weights) of the voice `voice` with the sound part of `sound`: two checkpoints. `text_part`: with its text part."""
    parts = SOUND + (TEXT_PART if text_part else ())
    config, other = Config.from_dict(voice["config"]), Config.from_dict(sound["config"])
    config = dataclasses.replace(config, pops=other.pops)
    if dataclasses.replace(other, reading_encoder=config.reading_encoder, text_states=config.text_states) != config:
        raise SystemExit("the two voices have other settings")
    out = {name: value for name, value in voice["model"].items() if name.partition(".")[0] not in parts}
    for name, value in sound["model"].items():
        part = name.partition(".")[0]
        if part in parts:
            out[name] = value
        elif part not in OWN:
            changed = value != out[name]
            if name == "tokens.weight":
                changed[HYPHEN] = False
            if changed.any():
                raise SystemExit(f"the sound part trained on another {name}")
    Student(config).load_state_dict(out)
    return config, out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("sound", "voice", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--text-part", action="store_true", help="the sound part is one of pretrain.py --text-part")
    args = p.parse_args(argv)
    sound, voice = (torch.load(path, map_location="cpu", weights_only=True, mmap=True) for path in (args.sound, args.voice))
    config, weights = join(sound, voice, args.text_part)
    atomic_save({"format": 1, "config": config.to_dict(), "model": weights, "step": sound["step"]}, args.out)
    print(f"{args.out}: the sound part of step {sound['step']}, the rest of step {voice['step']}, {config.sample_rate} Hz")


if __name__ == "__main__":
    main()
