"""The start of a voice that reads the phonemes of this G2P, from a voice that reads misaki's (issue #189).

    .venv/bin/python -m aula_voice.g2p.start <checkpoint> <new checkpoint>

The token table stays Kokoro's: it has each symbol of the G2P. A row that both G2Ps use for the same sound stays.
`START` gives the other rows. Only the token table changes. The new checkpoint is for `aula_voice.train --init-from`:
it has no optimizer.
"""

import argparse
from pathlib import Path

import torch

from ..text import VOCAB

# A symbol of the G2P -> the symbols of misaki whose mean row it starts from.
START = {
    "æ": "a",  # misaki writes the vowel of "cat" as "a"
    "a": "IW",  # so "a" is a new sound here: the start of "eye" and "how"
    "e": "A",  # only in the vowel of "day"
    "x": "k",  # "loch"
    "…": ".",
    "\u0303": "ː",  # a mark that changes the vowel before it
}


def start_rows(table: torch.Tensor) -> torch.Tensor:
    """A copy of the token table [symbols, channels] with the rows of `START`."""
    out = table.clone()
    for symbol, sources in START.items():
        out[VOCAB[symbol]] = table[[VOCAB[s] for s in sources]].mean(0)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    names = ("format", "config", "step", "model", "system", "critics", "prosody_critic")
    kept = {name: state[name] for name in names if name in state}
    table = start_rows(state["model"]["tokens.weight"])
    kept["model"]["tokens.weight"] = kept["system"]["model.tokens.weight"] = table
    temporary = args.out.with_name(args.out.name + ".tmp")
    torch.save(kept, temporary)
    temporary.replace(args.out)
    print(f"{args.out}: new rows for {' '.join(START)}")


if __name__ == "__main__":
    main()
