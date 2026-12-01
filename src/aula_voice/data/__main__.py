"""The data pipeline. See build.py.

    uv run python -m aula_voice.data build --texts texts.jsonl --aula ../aula --out data/set --hours 1
    uv run python -m aula_voice.data verify --out data/set --count 50 --device cpu

`verify` makes the first clips of a set again and compares their hashes: the labels (token ids
and durations) and the audio.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def verify(args):
    from ..text import tokenize
    from .build import labels_sha256, sha256
    from .kokoro import Kokoro

    rows = [
        json.loads(line)
        for split in ("train", "validation")
        for line in (args.out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    rows = rows[: args.count]
    if args.device == "cuda":
        import torch  # noqa: F401
    kokoro = Kokoro(args.kokoro, args.device)
    same_labels = same_audio = 0
    worst = 0.0
    for row in rows:
        audio, frames = kokoro(tokenize(row["phonemes"]), row["speed"])
        ids = [0, *tokenize(row["phonemes"]), 0]
        same_labels += labels_sha256(ids, 2 * frames) == row["labels_sha256"]
        same_audio += sha256(audio.tobytes()) == row["audio_sha256"]
        stored, _ = sf.read(args.out / row["audio"], dtype="float32")
        if len(stored) == len(audio):
            worst = max(worst, float(np.abs(stored - audio).max()))
        else:
            worst = float("inf")
    print(
        json.dumps(
            {
                "device": args.device,
                "clips": len(rows),
                "same_labels": same_labels,
                "same_audio": same_audio,
                "max_abs_difference": worst,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(
        prog="python -m aula_voice.data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="make (or continue) a data set")
    build.add_argument("--texts", type=Path, required=True, help="JSONL text list: id, text, source, optional speed")
    build.add_argument("--aula", type=Path, required=True, help="a clone of aula: its projects/ are the test set")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--hours", type=float, required=True, help="stop when the kept clips reach this many hours")
    build.add_argument(
        "--kokoro", type=Path, default=Path("data/kokoro"), help="the pinned Kokoro files (downloaded if missing)"
    )
    build.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    build.add_argument("--min-seconds", type=float, default=2.0)
    build.add_argument("--max-seconds", type=float, default=15.0)
    build.add_argument("--batch", type=int, default=32, help="clips per Whisper batch")
    build.add_argument("--workers", type=int, help="processes for the pitch tracker (default: CPUs - 2)")
    check = commands.add_parser("verify", help="make the first clips again and compare their hashes")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--kokoro", type=Path, default=Path("data/kokoro"))
    check.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    check.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    if args.command == "build":
        from .build import build as run

        run(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
