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
MARKS = ";:,.!?—…\"()“”¿¡"


def read(texts: Iterable[str], language: str) -> list[tuple[list[str], list[str]]]:
    """For each text, what the model gets (`inputs`), and the written words that no rule of aula reads whole ("24/7", "@a/b"). aula says
    only the numbers and the letters of such a word, and warns the author. `language` is `en`, `pt` or `es`, or a longer code ("en-GB")."""
    lines = "".join(json.dumps([language[:2], text]) + "\n" for text in texts)
    command = ["cargo", "run", "--quiet", "--release", "--locked"]
    done = subprocess.run(command, cwd=FOLDER, input=lines.encode(), stdout=subprocess.PIPE, check=True)
    return [tuple(json.loads(line)) for line in done.stdout.decode().split("\n")[:-1]]


def inputs(texts: Iterable[str], language: str) -> list[list[str]]:
    """What the model gets for each text: one text for each sentence, and none for a text with no words."""
    return [found for found, _ in read(texts, language)]


def whole(texts: Iterable[str], language: str) -> list[list[str]]:
    """`inputs` for a training: none for a text with a word that aula does not read whole."""
    return [[] if unread else found for found, unread in read(texts, language)]


def pin() -> str:
    """The commit of aula that the program has."""
    return tomllib.loads((FOLDER / "Cargo.toml").read_text(encoding="utf-8"))["dependencies"]["aula-voice-g2p"]["rev"]


def stay(texts: Iterable[str], language: str) -> list[bool]:
    """True for each text that aula gives to the model as it is. A text with a digit or a sign never is one."""
    texts = list(texts)
    return [found == [text] for text, found in zip(texts, inputs(texts, language), strict=True)]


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
