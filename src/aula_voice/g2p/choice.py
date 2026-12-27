"""What the model file has besides the weights: the words with more than one pronunciation, and the words of the training.

    .venv/bin/python -m aula_voice.g2p.choice <run folder>/g2p.safetensors --data <data folder>

This command makes both from the data and puts them in the model file.

**The pronunciations.** The output of a listed word is always one of the list. Each slot of the model chooses its symbol
alone, so where the model hesitates between two pronunciations, a word can get a part of each ("router" as /ɹˈauːtə/).
`choose` gives each pronunciation in the list a score: its chance (CTC) in the slots of that word. The best one replaces the
word.

**The known words.** The model gives phonemes for each word, also for one that it never saw, and about half of these are
wrong. `choose` marks each word that is not in the training, each word whose phonemes have less than half of the
chance, and each word with impossible phonemes ("Run" as /ɹˈn/).
"""

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .inflect import add_s

STRESS = "ˈˌ"
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*'?")
HALF = float(np.log(0.5))
HYPHEN = "-"  # stands in the place of the space between two spoken words that the text joins with a hyphen


def sounds_of(ipa: str) -> list[str]:
    """The words of the phonemes `ipa`, with their punctuation. A space or a hyphen is between two words."""
    return re.findall("[^ -]+", ipa)


def find(word: str, readings: dict[str, list[str]]) -> list[str]:
    """The pronunciations of `word` in the list, or none. A word in capitals is another word ("US")."""
    small = word if word.isupper() and len(word) > 1 else word.lower()
    if found := readings.get(word) or readings.get(small):
        return found
    if word.endswith("'s"):
        return [add_s(ipa) for ipa in find(word[:-2], readings)]
    return find(word[:-1], readings) if word.endswith("'") else []


class Shape:
    """The words that the symbols of a model can make: consonants and whole vowels, each stress mark before a vowel, and one
    main stress at most. The vowels are the symbols that also exist with a stress. So each language has its own rule."""

    def __init__(self, symbols: list[str]):
        vowels = [symbol[1:] for symbol in symbols if symbol[0] == STRESS[0]]
        consonants = [symbol for symbol in symbols if symbol[0] not in STRESS and symbol[0].isalpha() and symbol not in vowels]
        self.sounds = STRESS + "".join(dict.fromkeys("".join(vowels + consonants)))
        vowel, consonant = ("|".join(sorted(map(re.escape, part), key=len, reverse=True)) for part in (vowels, consonants))
        self._word = re.compile(f"(?:(?:{consonant})*[{STRESS}]?(?:{vowel}))+(?:{consonant})*")

    def well_formed(self, word: str) -> bool:
        return bool(self._word.fullmatch(word)) and word.count(STRESS[0]) < 2

    def right(self, ipa: str) -> bool:
        """Each word of `ipa` is well formed, and there is one or more."""
        words = re.findall(f"[{re.escape(self.sounds)}]+", ipa)
        return bool(words) and all(map(self.well_formed, words))


class Known:
    """The words of the training, as a Bloom filter: fingerprints with no text. It always knows a word of the training, and
    it also takes about 1 in 100 other words for one."""

    def __init__(self, table: np.ndarray):
        self.table = table  # bytes, the lowest bit of each first

    @classmethod
    def of(cls, words: Iterable[str]) -> "Known":
        names = {base(word) for word in words}
        filled = cls(np.zeros(max(64, len(names) * 6 // 5), dtype=np.uint8))  # 9.6 bits for a word
        for name in names:
            for bit in filled.bits(name):
                filled.table[bit // 8] |= 1 << bit % 8
        return filled

    def bits(self, name: str) -> list[int]:
        """The seven bits of a word, from two halves of its 64-bit FNV-1a hash."""
        mixed = 0xCBF29CE484222325
        for byte in name.encode():
            mixed = (mixed ^ byte) * 0x100000001B3 % 2**64
        low, high = mixed % 2**32, mixed >> 32
        return [(low + n * high) % (8 * len(self.table)) for n in range(7)]

    def __contains__(self, word: str) -> bool:
        return not len(self.table) or all(self.table[bit // 8] >> bit % 8 & 1 for bit in self.bits(base(word)))


def base(word: str) -> str:
    """The word that the filter has: with no "'s", in small letters. A word in capitals stays, as in `find`."""
    word = word.removesuffix("'").removesuffix("'s")
    return word if word.isupper() and len(word) > 1 else word.lower()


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


class Word(NamedTuple):
    """A word of the text. `start` is its place in the text. `doubt` says why its phonemes can be wrong: "new" (it is not in
    the training), "unsure" (the model gives them less than half of the
    chance, or they are no possible word: "ɹˈn"), or None."""
    text: str
    start: int
    ipa: str
    doubt: str | None


class Answer(NamedTuple):
    ipa: str
    words: list[Word]


def choose(text: str, scores: np.ndarray, slots: np.ndarray, codec, readings: dict[str, list[str]], known: Known) -> Answer:
    """The phonemes of `text`, and its words. `scores` [S, symbols + 1] has the log chances of each slot, and `slots` the
    slots of each character."""
    best, top = scores.argmax(-1), scores.max(-1)
    ends = np.cumsum(slots)
    matches = list(WORD.finditer(text))
    spans = [(int(ends[m.start()] - slots[m.start()]), int(ends[m.end() - 1])) for m in matches]
    between = [codec.symbol_table[symbol] for symbol in (" ", HYPHEN) if symbol in codec.symbol_table]
    spaces = [-1, *np.nonzero(np.isin(best, between))[0].tolist(), len(best)]
    out, done, words = "", 0, []
    for n, (match, (first, last)) in enumerate(zip(matches, spans, strict=True)):
        # A sound can come out some slots early or late, so the word is the part between two spaces (or hyphens) of the
        # output that has most of its slots.
        place = max(range(len(spaces) - 1), key=lambda k: min(last, spaces[k + 1]) - max(first, spaces[k] + 1))
        start, end = spaces[place] + 1, spaces[place + 1]
        options = find(match.group(), readings)
        if options:
            # Its own slots are the word when that part has another word too.
            if end <= start or any(start <= (a + b) // 2 < end for a, b in spans[:n] + spans[n + 1 :]):
                start, end = first, last
            start, end = max(start, done), max(end, done)
        old = codec.decode(best[start:end])
        sounds = [k for k, symbol in enumerate(old) if symbol in codec.shape.sounds]
        left, right = (old[: sounds[0]], old[sounds[-1] + 1 :]) if sounds else (old, "")  # punctuation
        ipa = old[len(left) : len(old) - len(right)]
        if options:
            chances = [chance(scores[start:end], codec.encode_symbols(left + one + right)) for one in options]
            ipa = options[int(np.argmax(chances))]
            out += codec.decode(best[done:start]) + left + ipa + right
            done = end
        new = left + ipa + right
        # The best symbol of each slot is one of the ways to `old`. When that way alone has over a half, `chance` is not needed.
        sure = codec.shape.right(ipa) and (new == old and top[start:end].sum() > HALF
                                     or chance(scores[start:end], codec.encode_symbols(new)) > HALF)
        words.append(Word(match.group(), match.start(), ipa, "new" if match.group() not in known else None if sure else "unsure"))
    return Answer(out + codec.decode(best[done:]), words)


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
        if word.isalpha() and (small in labelled or entry.get("hand")) and small not in WEAK and entry["sure"] and len(of(word)) > 1:
            found[word] = of(word)
            # At the start of a sentence a name and a word look the same ("Mores").
            both = list(dict.fromkeys(of(small.capitalize()) + of(small)))
            if both != of(small):
                found[small.capitalize()] = both
    return found


def trained(folder: Path) -> Known:
    """The words of each row of the training set."""
    with (folder / "train.jsonl").open(encoding="utf-8") as stream:
        return Known.of({word for line in stream for word in WORD.findall(json.loads(line)["text"])})


def main(argv=None):
    from .model import load_model, save_model
    from .romance.data import pronunciations

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--language", choices=("en-GB", "pt-BR", "es-419"), default="en-GB")
    args = parser.parse_args(argv)
    model = load_model(args.model)
    model.readings = make(args.data) if args.language == "en-GB" else pronunciations(args.data, args.language)
    model.known = trained(args.data / args.language)
    save_model(model, args.model)
    print(json.dumps({"words": len(model.readings), "bytes of the list": len(json.dumps(model.readings, ensure_ascii=False).encode()),
                      "bytes of the known words": len(model.known.table), "bytes of the model file": args.model.stat().st_size}))


if __name__ == "__main__":
    main()
