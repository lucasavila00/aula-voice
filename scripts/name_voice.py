"""Write a copy of a checkpoint with new names for its voices (issue #143).

    uv run --frozen python scripts/name_voice.py <checkpoint.pt> <copy.pt> UK_George

The name of a voice is a label only: the weights do not depend on it. Arm 37 began before the trainer
read the voice of a Ming set, so its checkpoints name voice 0 `bf_emma`. Run this on a milestone before
`export` or `release`, which read the names from the checkpoint. It never writes over a file.
"""

import argparse
from pathlib import Path

import torch


def name_voices(source: Path, target: Path, names: list[str]):
    if target.exists():
        raise FileExistsError(f"{target} exists: give a new file")
    state = torch.load(source, map_location="cpu", weights_only=True)
    old = list(state["config"]["speakers"])
    if len(old) != len(names):
        raise ValueError(f"the checkpoint has {len(old)} voices ({old}), not {len(names)}")
    state["config"] = {**state["config"], "speakers": tuple(names)}
    torch.save(state, target)
    return old


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("copy", type=Path)
    p.add_argument("names", nargs="+", help="the new names, one for each voice")
    a = p.parse_args()
    old = name_voices(a.checkpoint, a.copy, a.names)
    print(f"{a.copy}: voices {old} -> {a.names}")


if __name__ == "__main__":
    main()
