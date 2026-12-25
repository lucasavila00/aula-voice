"""The texts that the G2P gets in aula: the program of `front/`, which has aula's own code. No other code here prepares a text.

    .venv/bin/python -m aula_voice.g2p.front en < texts.txt      # one text on each line, one line for each text of the model

The first use builds the program with cargo.
"""

import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[3] / "front"
MARKS = ";:,.!?—…\"()“”¿¡"
WORDS = re.compile(rf"(?:[^\W\d_]|[ '\-{re.escape(MARKS)}])*")  # no digit and no sign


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


def stay(texts: Iterable[str], language: str) -> list[bool]:
    """True for each text that aula gives to the model as it is, all in words. aula takes the signs out of a word that it cannot
    read ("@a/b" is "a b") and warns the author: no training and no test has such a text."""
    texts = list(texts)
    return [found == [text] and bool(WORDS.fullmatch(text)) for text, found in zip(texts, inputs(texts, language), strict=True)]


def refuse(texts: Iterable[str], language: str) -> None:
    """An error when one of `texts` does not `stay`: it has a digit, a symbol or two sentences."""
    texts = list(texts)
    wrong = [text for text, good in zip(texts, stay(texts, language), strict=True) if not good]
    if wrong:
        shown = "\n".join(f"  {text!r}" for text in wrong[:20])
        raise SystemExit(f"{len(wrong)} texts are not texts that aula gives to the G2P:\n{shown}")


if __name__ == "__main__":
    for found in inputs(sys.stdin.read().splitlines(), sys.argv[1]):
        print("\n".join(found))
