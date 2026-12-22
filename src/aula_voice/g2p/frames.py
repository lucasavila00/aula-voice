"""Technical sentences with certain labels: a frame ("Open {file} in the editor.") with a value in each slot.

Claude wrote the frames (scripts/g2p_label.py, group `frame`). `fill` puts random values in: tool names, file names, web
addresses, packages, versions, amounts and abbreviations. The rules of sentences.py and numbers.py then give the phonemes,
so one frame teaches many values.
"""

import random
import re
from collections import ChainMap

from . import numbers
from .inflect import add_s
from .sentences import clean, label
from .symbols import STRESS, VOWELS
from .words import LETTERS, read_hand, spell

SLOT = re.compile(r"(?:\b(a/an|A/An|A/an) )?\{(\w+)\}")
ENDINGS = ("ts js tsx jsx mjs md html css rs yml txt png svg pdf exe sh csv tsv json jsonl toml yaml py wasm wit mp3 mp4 jpg gif wav zip "
           "lock env d.ts config.ts config.js test.ts log bin").split()
SITES = "com com com org org net dev io ai app co.uk uk eu gov".split()
SMALL = "KB MB GB TB".split()


class Values:
    """Random values for the slots. `names` are common words, for the names of files, sites and packages."""

    def __init__(self, names: list[str], dictionary: dict):
        hand = read_hand()
        self.names, self.dictionary = names, dictionary
        self.tools = [w for w, chosen in hand.items() if chosen[0][1] == "tool"]
        self.letters = [w for w, chosen in hand.items() if chosen[0][1] == "letters" and w.isupper()]

    def name(self, rng: random.Random) -> str:
        return "-".join(rng.choice(self.names) for _ in range(rng.choice((1, 1, 1, 2))))

    def abbreviation(self, rng: random.Random) -> str:
        """A real one, or random letters: the model must read each letter, not remember the list."""
        if rng.random() < 0.4:
            return rng.choice(self.letters)
        while True:
            word = "".join(rng.choice(list(LETTERS)) for _ in range(rng.choice((2, 3, 3, 3, 4))))
            if word not in self.dictionary and word.lower() not in self.dictionary:
                return word

    def amount(self, rng: random.Random) -> str:
        whole = str(rng.choice((rng.randint(1, 9), rng.randint(10, 99), rng.randint(100, 999))))
        return whole if rng.random() < 0.55 or len(whole) > 2 else f"{whole}.{rng.randint(1, 9)}"

    def value(self, slot: str, rng: random.Random) -> str:
        if slot == "tool":
            return rng.choice(self.tools)
        if slot == "file":
            return f"{self.name(rng)}.{rng.choice(ENDINGS)}"
        if slot == "site":
            return rng.choice(("", "", "", "docs.", "blog.", "api.")) + f"{self.name(rng)}.{rng.choice(SITES)}"
        if slot == "package":
            return f"@{rng.choice(self.names)}/{self.name(rng)}" if rng.random() < 0.3 else self.name(rng)
        if slot == "version":
            parts = [str(rng.choice((rng.randint(0, 9), rng.randint(0, 30)))) for _ in range(rng.choice((2, 3, 3)))]
            return ("v" if rng.random() < 0.3 else "") + ".".join(parts)
        if slot == "decimal":
            whole = rng.choice((0, 0, rng.randint(1, 9), rng.randint(1, 99)))
            return f"{whole}.{''.join(str(rng.randint(0, 9)) for _ in range(rng.choice((1, 2, 2, 2, 3, 3, 4))))}"
        if slot in ("size", "rate", "duration"):
            unit = rng.choice({"size": SMALL, "rate": ("Hz", "kHz", "kHz", "MHz", "GHz"), "duration": ("ms",)}[slot])
            return f"{self.amount(rng)} {unit}"
        if slot in ("letters", "plural"):
            return self.abbreviation(rng) + "s" * (slot == "plural")
        raise ValueError(f"no slot {slot!r}")


def fill(frame: str, values: Values, rng: random.Random) -> dict | None:
    """The frame with a value in each slot, and its phonemes, or None when one word of it is not certain."""
    added: dict[str, dict] = {}
    dictionary = ChainMap(added, values.dictionary)

    def put(match: re.Match) -> str:
        value = values.value(match[2], rng)
        if match[2] in ("letters", "plural"):
            bare = value.removesuffix("s") if match[2] == "plural" else value
            sounds = add_s(spell(bare)) if bare != value else spell(bare)
            added[value] = {"readings": [{"ipa": sounds, "pos": [], "gloss": ""}], "sure": True, "derived": False}
        if not match[1]:
            return value
        first = label(_speak(value), dictionary).ipa or ""
        article = "an" if first.lstrip(STRESS)[:1] in tuple(VOWELS) else "a"
        return f"{article.capitalize() if match[1][0] == 'A' else article} {value}"

    text = clean(SLOT.sub(put, frame))
    if "{" in text or "a/an" in text.lower():
        return None
    ipa = label(_speak(text), dictionary).ipa
    return {"text": text, "ipa": ipa, "source": "frame"} if ipa else None


def _speak(text: str) -> str:
    """The sentence with its numbers and the marks of a package ("@aula/core") in words."""
    text = re.sub(r"@([a-z-]+)/([a-z-]+)", r"at \1 slash \2", text)
    return numbers.in_words(text) or text
