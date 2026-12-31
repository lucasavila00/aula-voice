"""Make a voice at 24 kHz into a voice at 48 kHz, as the start of its training (docs/model.md, "The training at 48 kHz"). A step of the pretraining.

    python -m aula_voice.to_48k voice   --init-from <24 kHz checkpoint> --out <start checkpoint>
    python -m aula_voice.to_48k critics --voice <48 kHz checkpoint> --init-from <24 kHz checkpoint with critics> --out <start checkpoint>

`voice`: up to 12 kHz the new voice sounds as the old one. A frame has the same time and a bin of the head has the same 40 Hz, so the
weights of a bin are copied. The inverse STFT divides by its size, so the levels of all the bins are twice as high (`TWICE`). The bins
above 12 kHz are new:

- their two levels start as the bin at 9.6 kHz, `SLOPE` lower for each kHz above it. So they follow the sounds from the first step.
- their pulses (`Config.pops`) have the share and the phase of the bin at 9.6 kHz.
- the rest of their phase starts from random weights, and they do not hear the source, which has nothing there.
- the network of the pitch, if it has the levels of the highs, also gives those of the new bands. They start as the band at 9.6 kHz, lower
  by the same slope, and the network does not hear them yet.

`critics`: the voice, with the critics that its next training loads (pretrain.py --init-critics). Those of Vocos hear the sound cut to
24 kHz, so they are those of the 24 kHz checkpoint, which know this voice, or the public ones if it has none. Those of BigVGAN are the public ones for 44.1 kHz.
"""

import argparse
import dataclasses
import math
from pathlib import Path

import torch

from . import bigvgan_critics
from . import critics as vocos_critics
from .config import FLOW, Config
from .flow import CURVES
from .levels import BIN_HZ, HIGH, LOW, SCALE
from .model import Student, source_band
from .pretrain import atomic_save

TWICE = math.log(2)
LIKE = 240   # the bin at 9.6 kHz: the filter of the 24 kHz clips takes sound away above it
SLOPE = 0.25   # nepers for each kHz (2.2 dB): the mean of 128 clips of the teacher, from 9.6 to 19 kHz
VOCOS = "sets.0."


def corner(old, new):
    """`old` in the first places of `new`."""
    new = new.clone()
    new[tuple(slice(size) for size in old.shape)] = old
    return new


def head_weights(config, old, new):
    """The weights of the head that have a size of bins, from those of the voice at 24 kHz. `new`: the random ones."""
    bins, more = config.istft_fft // 2 + 1, config.istft_fft + 1
    lower = SLOPE * BIN_HZ / 1000 * (torch.arange(bins, more) - LIKE)
    out = {}

    weight, bias = old["out.weight"].view(3, bins, -1), old["out.bias"].view(3, bins)
    wide, start = corner(weight, new["out.weight"].view(3, more, -1)), corner(bias, new["out.bias"].view(3, more))
    for level in (0, 2):   # the harmonic part and the aperiodic part; 1 is the phase
        wide[level, bins:] = weight[level, LIKE]
        start[level, bins:] = bias[level, LIKE] - lower
        start[level] += TWICE
    out["out.weight"], out["out.bias"] = wide.flatten(0, 1), start.flatten()

    source = old["source_in.weight"].view(-1, 3, bins)
    out["source_in.weight"] = corner(source, torch.zeros(len(source), 3, more)).flatten(1)
    # The STFT of the source is twice as large too: its log is an input (ConvNeXtSourceHead.source_features).
    heard = ~source_band(config, config.source_fade)
    out["source_in.bias"] = old["source_in.bias"] - source[:, 0, heard].sum(1) * TWICE / 5

    if config.high_levels:
        out["level_in.weight"] = corner(old["level_in.weight"], torch.zeros_like(new["level_in.weight"]))
        rows = torch.cat((old["level_out.weight"], old["level_out.weight"][LIKE].expand(more - bins, -1)))
        out["level_out.weight"] = corner(rows, torch.zeros_like(new["level_out.weight"]))
    if config.pops:
        for name in ("pop_out.weight", "pop_out.bias"):
            value = old[name].unflatten(0, (2, bins))
            out[name] = torch.cat((value, value[:, LIKE:LIKE + 1].expand(2, more - bins, *value.shape[2:])), dim=1).flatten(0, 1)
    return out


def flow_weights(old, new):
    """The weights of the network of the pitch with the levels of the new bands. `new`: the random ones, for their shapes."""
    first, bins, count = HIGH
    like = CURVES + (LIKE - LOW[0]) // LOW[1]
    centres = first + bins * (torch.arange(count) + 0.5)
    lower = 2 * SLOPE * BIN_HZ / 1000 * (centres - LIKE) / SCALE   # twice: a level is the log of a power
    return old | {"mean": corner(old["mean"], torch.zeros_like(new["mean"])), "scale": corner(old["scale"], torch.ones_like(new["scale"])),
                  "curves.weight": corner(old["curves.weight"], torch.zeros_like(new["curves.weight"])),
                  "out.weight": torch.cat((old["out.weight"], old["out.weight"][like].expand(count, -1))),
                  "out.bias": torch.cat((old["out.bias"], old["out.bias"][like] - lower))}


def convert(config, weights):
    """(the Config at 48 kHz, its weights) of a voice at 24 kHz with the head convnext-src and Config.source_aperiodic."""
    if config.sample_rate != 24000 or not config.source_aperiodic or source_band(config) is None:
        raise SystemExit("the voice must have 24 kHz, a harmonic source with a lowered limit, and noise in time")
    wide = dataclasses.replace(config, sample_rate=48000, hop=2 * config.hop, n_fft=2 * config.n_fft, head_fft=2 * config.head_fft,
                               harmonic_limit=config.harmonic_limit / 2)
    torch.manual_seed(48)
    own = Student(wide).state_dict()

    def part(name):
        return ({k.removeprefix(name): v for k, v in w.items() if k.startswith(name)} for w in (weights, own))

    out = weights | {f"head.{k}": v for k, v in head_weights(config, *part("head.")).items()}
    if config.high_levels and config.prosody == FLOW:
        out |= {f"prosody_flow.{k}": v for k, v in flow_weights(*part("prosody_flow.")).items()}
    Student(wide).load_state_dict(out)   # a wrong shape is an error
    return wide, out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("voice", "critics"))
    p.add_argument("--init-from", type=Path, required=True)
    p.add_argument("--voice", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    old = torch.load(args.init_from, map_location="cpu", weights_only=True, mmap=True)
    if args.what == "voice":
        config, weights = convert(Config.from_dict(old["config"]), old["model"])
        value = {"format": 1, "config": config.to_dict(), "model": weights, "step": 0}
    else:
        voice = torch.load(args.voice, map_location="cpu", weights_only=True, mmap=True)
        critics = {k: v for k, v in old.get("critics", {}).items() if k.startswith(VOCOS)}
        if not critics:
            critics = {f"{VOCOS}{k}": v for k, v in vocos_critics.load(48000).state_dict().items()}
        critics |= {f"sets.1.{k}": v for k, v in bigvgan_critics.load(48000).state_dict().items()}
        value = {**{k: voice[k] for k in ("format", "config", "model", "system", "step")}, "critics": critics}
    atomic_save(value, args.out)
    print(f"{args.out}: {args.what}")


if __name__ == "__main__":
    main()
