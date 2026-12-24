"""The texts that the G2P gets in aula: the program of `front/`, which has aula's own code. No other code here prepares a text.

    .venv/bin/python -m aula_voice.g2p.front en < texts.txt      # one text on each line, one line for each text of the model

The first use builds the program with cargo.
"""

import json
import subprocess
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[3] / "front"


def inputs(texts: Iterable[str], language: str) -> list[list[str]]:
    """What the model gets for each text: one text for each sentence, and none for a text with no words. `language` is `en`,
    `pt` or `es`, or a longer code ("en-GB")."""
    lines = "".join(json.dumps([language[:2], text]) + "\n" for text in texts)
    command = ["cargo", "run", "--quiet", "--release", "--locked"]
    done = subprocess.run(command, cwd=FOLDER, input=lines.encode(), stdout=subprocess.PIPE, check=True)
    return [json.loads(line) for line in done.stdout.decode().split("\n")[:-1]]


def pin() -> str:
    """The commit of aula that the program has."""
    return tomllib.loads((FOLDER / "Cargo.toml").read_text(encoding="utf-8"))["dependencies"]["aula-voice-g2p"]["rev"]


def refuse(texts: Iterable[str], language: str) -> None:
    """An error when aula does not give one of `texts` to the model as it is: with a digit, a symbol or two sentences."""
    texts = list(texts)
    wrong = [(text, found) for text, found in zip(texts, inputs(texts, language), strict=True) if found != [text]]
    if wrong:
        shown = "\n".join(f"  {text!r}: aula gives {found}" for text, found in wrong[:20])
        raise SystemExit(f"{len(wrong)} texts are not texts that aula gives to the G2P:\n{shown}")


if __name__ == "__main__":
    for found in inputs(sys.stdin.read().splitlines(), sys.argv[1]):
        print("\n".join(found))
