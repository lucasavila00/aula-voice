"""Sentences with certain labels: a frame ("Open {file} in the editor.") with a value in each slot.

Claude wrote the frames (scripts/g2p_label.py, group `frame`). `fill` puts random values in: tool names, file names, web
addresses, packages, versions, amounts and abbreviations. aula's step then gives the text of the model (front.py), and the rules of
sentences.py give its phonemes, so one frame teaches many values. The frames of `texts/g2p/readings_en.tsv` also give the pronunciation of one word. Those of
`texts/g2p/frames_en.tsv` have a slot for one letter: "Turn to page {letter}."
"""

import random
import re
from collections import ChainMap

from .front import inputs
from .inflect import add_s
from .sentences import label
from .symbols import STRESS, VOWELS, one_main_stress
from .words import LETTERS, read_hand, spell

SLOT = re.compile(r"(?:\b(a/an|A/An|A/an) )?\{(\w+)\}")
ENDINGS = ("ts js tsx jsx mjs md html css rs yml txt png svg pdf exe sh csv tsv json jsonl toml yaml py wasm wit mp3 mp4 jpg gif wav zip "
           "lock env d.ts config.ts config.js test.ts log bin").split()
SITES = "com com com org org net dev io ai app co.uk uk eu gov".split()
SPELLED = "js ts jsx css html yml txt png svg pdf csv tsv rs md".split()
SMALL = "KB MB GB TB".split()
PLACES = ("lift room gate door zone field tent bus table window camera pump engine pipe line track bay ward flat house ship section class "
          "group team box tank seat bed step level layer card part plan area court pool desk bridge tower truck boat stand block unit road").split()


class Values:
    """Random values for the slots. `names` are common words, for the names of files, sites and packages."""

    def __init__(self, names: list[str], dictionary: dict):
        hand = read_hand()
        self.names, self.dictionary = names, dictionary
        self.tools = [w for w, chosen in hand.items() if chosen[0][1] == "tool"]
        self.letters = [w for w, chosen in hand.items() if chosen[0][1] == "letters" and w.isupper()]

    def name(self, rng: random.Random) -> str:
        return "-".join(rng.choice(self.names) for _ in range(rng.choice((1, 1, 1, 2))))

    def joined(self, rng: random.Random) -> tuple[str, str]:
        """A name of two or three words, as in code ("openFile"), and its phonemes."""
        parts = [rng.choice(self.names) for _ in range(rng.choice((2, 2, 3)))]
        sounds = "".join(self.dictionary[part]["readings"][0]["ipa"] for part in parts)
        first = parts[0] if rng.random() < 0.7 else parts[0].capitalize()
        return first + "".join(part.capitalize() for part in parts[1:]), one_main_stress(sounds)

    def letter_names(self, rng: random.Random) -> str:
        """Small letters that are read by name: one letter ("x"), or some with no vowel ("cmd")."""
        while True:
            word = "".join(rng.choice("bcdfghjklmnpqrstvwxz") for _ in range(rng.choice((1, 1, 1, 2, 3, 3, 4))))
            if word not in self.dictionary and word.upper() not in self.dictionary or len(word) == 1:
                return word

    def abbreviation(self, rng: random.Random) -> str:
        """A real one, or random letters: the model must read each letter, not remember the list."""
        kind = rng.random()
        if kind < 0.35:
            return rng.choice(self.letters)
        if kind < 0.47:
            return rng.choice("BCDEFGHJKLMNOPQRSTUVWXYZ")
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
            unit = rng.choice({"size": SMALL, "rate": ("Hz", "kHz", "kHz", "MHz", "GHz", "fps", "kbps", "Mbps"), "duration": ("ms",)}[slot])
            return f"{self.amount(rng)} {unit}"
        if slot == "place":
            return rng.choice(PLACES)
        if slot == "letter":  # A and I are also words
            return rng.choice("A" * 8 + "I" * 12 + "".join(LETTERS))
        if slot in ("letters", "plural"):
            word = self.abbreviation(rng)
            return word + "s" * (slot == "plural" and len(word) > 1)
        raise ValueError(f"no slot {slot!r}")


def fill(frames: list[tuple[str, str, str]], values: Values, rng: random.Random) -> list[dict]:
    """A row for each (frame, word, reading): the frame with a value in each slot, as aula gives it to the model, and its phonemes. A
    frame with a word that is not certain gives no row. `reading` is the pronunciation of `word` in the frame, or both are empty."""
    drafts = [_draft(frame, values, rng, word, reading) for frame, word, reading in frames]
    # The first sound of the value after "a/an".
    said = inputs((value for _, _, articles in drafts for value in articles), "en")
    first = iter(said)
    texts = []
    for text, added, articles in drafts:
        for _ in articles:
            sounds = label(_speak(" ".join(next(first))), ChainMap(added, values.dictionary)).ipa or ""
            article = "an" if sounds.lstrip(STRESS)[:1] in tuple(VOWELS) else "a"
            text = re.sub("{([aA])}", lambda m: article.capitalize() if m[1] == "A" else article, text, count=1)
        texts.append(text)
    out = []
    for (frame, *_), (_, added, _), found in zip(frames, drafts, inputs(texts, "en"), strict=True):
        if len(found) != 1:
            continue
        new = label(_speak(found[0]), ChainMap(added, values.dictionary))
        if "{letter}" in frame:
            for token in new.tokens:
                if token.text == "I":  # the letter, not the pronoun
                    token.ipa = LETTERS["I"]
        if new.ipa:
            out.append({"text": found[0], "ipa": new.ipa, "source": "frame"})
    return out


def _draft(frame: str, values: Values, rng: random.Random, word: str, reading: str) -> tuple[str, dict[str, dict], list[str]]:
    """The frame with its values, the words that they add to the dictionary, and the value after each "a/an", which is "{a}" in the text."""
    added: dict[str, dict] = {}
    articles: list[str] = []

    def teach(word: str, sounds: str) -> None:
        added[word] = {"readings": [{"ipa": sounds, "pos": [], "gloss": ""}], "sure": True, "derived": False, "hand": True}

    if word:
        teach(word, reading)
        teach(word.capitalize(), reading)

    def put(match: re.Match) -> str:
        value, way = values.value(match[2], rng), rng.random()
        if match[2] == "letters" and way < 0.2 and frame[: match.start()][-1:] in ("", " "):
            value = values.letter_names(rng)
            teach(value, spell(value))
        elif match[2] in ("letters", "plural"):
            bare = value.removesuffix("s") if match[2] == "plural" else value
            teach(value, add_s(spell(bare)) if bare != value else spell(bare))
        elif match[2] in ("package", "tool") and way < 0.2:
            value, sounds = values.joined(rng)
            teach(value, sounds)
        elif match[2] == "file" and way < 0.15:  # "chapter dot c s v"
            ending = rng.choice(SPELLED)
            value = f"{values.name(rng)} dot {' '.join(ending)}"
            for letter in ending:
                teach(letter, spell(letter))
        if not match[1]:
            return value
        articles.append(value)
        return f"{{{match[1][0]}}} {value}"

    text = SLOT.sub(put, frame)
    return text[0].upper() + text[1:] if frame.startswith("{place}") else text, added, articles


def _speak(text: str) -> str:
    """The sentence with the marks of a package ("@aula/core") in words."""
    return re.sub(r"@([a-z-]+)/([a-z-]+)", r"at \1 slash \2", text)
