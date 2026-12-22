"""The words with more than one pronunciation: the model file has a list of them, and the output is always one of the list.

    .venv/bin/python -m aula_voice.g2p.choice <run folder>/g2p.safetensors --data <data folder>

This command makes the list and puts it in the model file. Each slot of the model chooses its symbol alone, so where the model
hesitates between two pronunciations, a word can get a part of each ("router" as /ɹˈauːtə/). `choose` gives each
pronunciation in the list a score: its chance (CTC) in the slots of that word. The best one replaces the word.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .inflect import add_s
from .symbols import SOUNDS

WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*'?")


def find(word: str, readings: dict[str, list[str]]) -> list[str]:
    """The pronunciations of `word` in the list, or none. A word in capitals is another word ("US")."""
    small = word if word.isupper() and len(word) > 1 else word.lower()
    if found := readings.get(word) or readings.get(small):
        return found
    if word.endswith("'s"):
        return [add_s(ipa) for ipa in find(word[:-2], readings)]
    return find(word[:-1], readings) if word.endswith("'") else []


def chance(scores: np.ndarray, symbols: np.ndarray) -> float:
    """The log chance (CTC) that slots with these scores [S, symbols + 1] (log) give `symbols`."""
    states = np.zeros(2 * len(symbols) + 1, dtype=np.int64)  # "nothing" is before, between and after the symbols
    states[1::2] = symbols
    skips = np.zeros(len(states), dtype=bool)  # from a symbol to the next one, when they differ
    skips[3::2] = states[3::2] != states[1:-2:2]
    row = np.full(len(states) + 2, -np.inf)  # two more at the start, that nothing reaches
    row[2] = 0.0
    for n, slot in enumerate(scores):
        before = np.logaddexp(row[2:], row[1:-1]) if n else np.where(np.arange(len(states)) < 2, 0.0, -np.inf)
        row[2:] = np.where(skips, np.logaddexp(before, row[:-2]), before) + slot[states]
    return float(np.logaddexp(row[-1], row[-2]))


def choose(text: str, scores: np.ndarray, slots: np.ndarray, codec, readings: dict[str, list[str]]) -> str:
    """The phonemes of `text`. `scores` [S, symbols + 1] has the log chances of each slot, and `slots` the slots of each
    character."""
    best = scores.argmax(-1)
    ends = np.cumsum(slots)
    words = [(int(ends[m.start()] - slots[m.start()]), int(ends[m.end() - 1]), find(m.group(), readings))
             for m in WORD.finditer(text)]
    spaces = [-1, *np.nonzero(best == codec.symbol_table[" "])[0].tolist(), len(best)]
    out, done = "", 0
    for n, (first, last, options) in enumerate(words):
        if not options:
            continue
        # A sound can come out some slots early or late, so the word is the part between two spaces of the output that has
        # most of its slots. Its own slots are the word when that part has another word too.
        place = max(range(len(spaces) - 1), key=lambda k: min(last, spaces[k + 1]) - max(first, spaces[k] + 1))
        start, end = spaces[place] + 1, spaces[place + 1]
        if end <= start or any(start <= (a + b) // 2 < end for a, b, _ in words[:n] + words[n + 1 :]):
            start, end = first, last
        start, end = max(start, done), max(end, done)
        old = codec.decode(best[start:end])
        sounds = [k for k, symbol in enumerate(old) if symbol in SOUNDS]
        left, right = (old[: sounds[0]], old[sounds[-1] + 1 :]) if sounds else (old, "")  # punctuation
        new = [left + ipa + right for ipa in options]
        out += codec.decode(best[done:start]) + max(new, key=lambda ipa: chance(scores[start:end], codec.encode_symbols(ipa)))
        done = end
    return out + codec.decode(best[done:])


def make(data: Path) -> dict[str, list[str]]:
    """The words of the dictionary with more than one pronunciation that are in labelled sentences. The others are rare, and
    the model did not learn when each pronunciation is right. The small words ("that", "to") are not in the list: the
    model is better without it."""
    from . import words
    from .sentences import WEAK

    dictionary = words.load(data)
    labelled = {line.split("\t")[0] for line in
                (data / "en-GB" / "label" / "readings.tsv").read_text(encoding="utf-8").splitlines()}

    def of(word: str) -> list[str]:
        return list(dict.fromkeys(r["ipa"] for r in dictionary[word]["readings"])) if word in dictionary else []

    found = {}
    for word, entry in sorted(dictionary.items()):
        small = word.lower()
        if word.isalpha() and small in labelled and small not in WEAK and entry["sure"] and len(of(word)) > 1:
            found[word] = of(word)
            # At the start of a sentence a name and a word look the same ("Mores").
            both = list(dict.fromkeys(of(small.capitalize()) + of(small)))
            if both != of(small):
                found[small.capitalize()] = both
    return found


def main(argv=None):
    from .model import load_model, save_model

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    model = load_model(args.model)
    model.readings = make(args.data)
    save_model(model, args.model)
    print(json.dumps({"words": len(model.readings), "bytes of the list": len(json.dumps(model.readings, ensure_ascii=False).encode()),
                      "bytes of the model file": args.model.stat().st_size}))


if __name__ == "__main__":
    main()
