"""Sentences with certain labels: a frame ("Abra {file} no editor.") with a value in each slot, as frames.py makes for English.

Claude wrote the frames (scripts/g2p_label_romance.py, group `frame`), and `texts/g2p/frames_<language>.tsv` has some for the
numbers that sentences seldom have: "a 2ª etapa", "-5", "1/3", "1.500.000 linhas". A value is written as a person writes it, and the
sentence goes through the step of aula (../front.py). sentences.py gives its phonemes.
"""

import math
import random
import re

from ..front import inputs
from . import lists
from .sentences import Language, label

SLOT = re.compile(r"\{(\w+)\}")
SLOTS = frozenset("tool file site version decimal count size rate duration letters percent money time date year".split())
_ENDINGS = """ts js tsx jsx mjs md css rs yml txt png svg pdf exe sh csv tsv toml yaml py mp3 mp4 jpg gif wav zip html json env example local log lock bin br io ai uk eu ar
mx co us""".split()
_SITES = "com com com org net dev io ai app com.br com.mx com.ar gov".split()
_UNITS = {"size": "KB MB MB GB GB TB".split(), "rate": "Hz kHz MHz GHz fps kbps Mbps".split(), "duration": "ms ms s min h".split()}


def _nouns(names: list[str], language: Language) -> list[tuple[str, str, str]]:
    """(noun, plural, gender) of the common words."""
    def noun(word: str) -> bool:
        entry = language.words.get(word)
        return bool(entry) and len(entry["readings"]) == 1 and set(entry["readings"][0]["pos"]) == {"noun"}

    return [(w, w + "s", language.genders[w]) for w in names if language.genders.get(w) and noun(w) and noun(w + "s") and language.genders.get(w + "s") == language.genders[w]
            and not (language.module.CODE == "es-419" and re.match("h?a", w))]  # "el agua"


class Values:
    """Random values for the slots. `names` are common words with no accent, for the names of files and sites."""

    def __init__(self, names: list[str], language: Language):
        self.names, self.language, self.module = names, language, language.module
        hand = {w: e["group"] for w, e in language.words.items() if e.get("hand")}
        self.tools = [w for w, group in hand.items() if group == "tool"]
        self.nouns = _nouns(names, language)
        self.letters = [w for w, group in hand.items() if group == "letters" and w.isupper()]

    def number(self, rng: random.Random, decimals: float) -> str:
        whole = rng.choice((rng.randint(2, 9), rng.randint(10, 99), rng.randint(10, 99), rng.randint(100, 999)))
        return f"{whole},{rng.randint(1, 9)}" if rng.random() < decimals else str(whole)

    def value(self, slot: str, rng: random.Random) -> tuple[str, str | None]:
        """The text, and its phonemes when no list has them."""
        module, name = self.module, rng.choice(self.names)
        if slot == "tool":
            if rng.random() < 0.8:
                return rng.choice(self.tools), None
            parts = [rng.choice(self.names) for _ in range(rng.choice((2, 2, 3)))]  # "abrirArquivo", as in code
            sounds = [self.language.words[part]["readings"][0]["ipa"] for part in parts]
            for n in range(len(sounds) - 1):
                sounds[n] = module.join(sounds[n], sounds[n + 1])
            return parts[0] + "".join(p.capitalize() for p in parts[1:]), lists.join_parts("".join(sounds))
        if slot == "file":
            return f"{name}{rng.choice(('', '', '-' + rng.choice(self.names)))}.{rng.choice(_ENDINGS)}", None
        if slot == "site":
            return rng.choice(("", "", "docs.", "blog.", "api.")) + f"{name}.{rng.choice(_SITES)}", None
        if slot == "version":
            parts = [str(rng.choice((rng.randint(0, 9), rng.randint(0, 30)))) for _ in range(rng.choice((2, 3, 3)))]
            return ("v" if rng.random() < 0.3 else "") + ".".join(parts), None
        if slot == "decimal":
            digits = "".join(str(rng.randint(0, 9)) for _ in range(rng.choice((1, 2, 2, 3, 3, 4))))
            return f"{rng.choice((0, 0, rng.randint(1, 9), rng.randint(10, 99)))},{digits}", None
        if slot == "count":
            big = rng.choice((rng.randint(2, 99), rng.randint(100, 999), rng.randint(1000, 9999), rng.randint(10, 999) * 1000, rng.randint(1, 9) * 10**6))
            return f"{big:,}".replace(",", ".") if big > 9999 or rng.random() < 0.6 else str(big), None
        if slot in _UNITS:
            return f"{self.number(rng, 0.3)} {rng.choice(_UNITS[slot])}", None
        if slot == "percent":
            return self.number(rng, 0.4) + "%", None
        if slot == "money":
            sign, whole = rng.choice(module.MONEY), rng.choice((rng.randint(2, 99), rng.randint(100, 5000)))
            space = " " if sign == "R$" or rng.random() < 0.3 else ""
            return f"{sign}{space}{whole:,}".replace(",", ".") + (f",{rng.randint(1, 99):02d}" if rng.random() < 0.5 else ""), None
        if slot == "time":
            hour, minute = rng.randint(0, 23), rng.choice((0, 0, 15, 30, 45, rng.randint(1, 59)))
            return rng.choice((f"{hour}:{minute:02d}", f"{hour:02d}:{minute:02d}", f"{hour}h{minute:02d}" if minute else f"{hour}h")), None
        if slot == "date":
            day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1950, 2035)
            return rng.choice((f"{day:02d}/{month:02d}/{year}", f"{day} de {module.MONTHS[month - 1]}", f"{day} de {module.MONTHS[month - 1]} de {year}")), None
        if slot == "year":
            return str(rng.randint(1500, 2060)), None
        if slot == "letters":  # a real one, or random letters: the model must read each letter, not remember the list
            if rng.random() < 0.35:
                return rng.choice(self.letters), None
            word = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.choice((2, 3, 3, 3, 4))))
            found = self.language.words.get(word) or self.language.words.get(word.lower())
            return (rng.choice(self.letters), None) if found or word.lower() in module.WEAK else (word, lists.spell(word, module))
        if slot == "nth":  # with its article: "a 2ª etapa"
            noun, _, gender = rng.choice(self.nouns)
            place = rng.choice((1, 1, 2, 3, rng.randint(4, 10), rng.randint(4, 10), rng.randint(11, 40), rng.randint(11, 99), 100))
            return f"{module.ARTICLES[gender]} {place}{'ª' if gender == 'f' else 'º'} {noun}", None
        if slot == "things":
            one, more, _ = rng.choice(self.nouns)
            return f"1 {one}" if rng.random() < 0.3 else f"{self.round(rng)} {more}", None
        if slot == "small":
            return str(rng.randint(1, 40)), None
        if slot == "code":  # it names a thing, and counts nothing: "el puerto 443"
            return str(rng.choice((rng.randint(2, 9) * 100 + rng.choice((0, 1, 3, 4, rng.randint(0, 99))), rng.randint(20, 99) * 10 + 1, rng.randint(1000, 9999)))), None
        if slot == "round":
            return self.round(rng), None
        if slot == "negative":
            digits = rng.choice((rng.randint(1, 9), rng.randint(1, 60), rng.randint(10, 400)))
            return f"-{digits}" + (f",{rng.randint(1, 99)}" if rng.random() < 0.25 else "") + rng.choice(("", "", "", " °C", " °C", "%", " dB")), None
        if slot == "fraction":
            below = rng.choice((2, 3, 3, 4, 4, 5, 6, 8, 10))
            return rng.choice([f"{n}/{below}" for n in range(1, below) if math.gcd(n, below) == 1]), None
        if slot == "release":  # "3.12"
            return f"{rng.choice((1, 2, 3, 3, rng.randint(0, 30)))}.{rng.randint(10, 19)}" + (f".{rng.randint(0, 19)}" if rng.random() < 0.3 else ""), None
        raise ValueError(f"no slot {slot!r}")

    def round(self, rng: random.Random) -> str:
        """A number that ends in 1, or a large round one."""
        value = rng.choice((rng.randint(2, 9) * 10 + 1, rng.randint(1, 9) * 100 + 1, 101, rng.randint(1, 9) * 100 + rng.randint(2, 9) * 10 + 1,
                            rng.randint(1, 90) * 1000 + rng.choice((0, 0, 1)), rng.randint(1, 9) * 100_000, rng.randint(1, 9) * 10**6,
                            rng.randint(1, 9) * 10**6 + rng.randint(1, 9) * 100_000, rng.randint(1, 9) * 10**6 + 500_000))
        return f"{value:,}".replace(",", ".")


def fill(frames: list[str], values: Values, rng: random.Random) -> list[dict]:
    """A row for each frame with a value in each slot, as aula gives it to the G2P. A frame with a word that is not certain gives no row."""
    drafts = [_draft(frame, values, rng) for frame in frames]
    words, out = values.language.words, []
    for (_, added), found in zip(drafts, inputs((text for text, _ in drafts), values.module.CODE), strict=True):
        kept = {word: words[word] for word in added if word in words}
        words.update(added)
        if len(found) == 1 and (ipa := label(found[0], values.language).ipa):
            out.append({"text": found[0], "ipa": ipa, "source": "frame"})
        for word in added:
            del words[word]
        words.update(kept)
    return out


def _draft(frame: str, values: Values, rng: random.Random) -> tuple[str, dict[str, dict]]:
    """The frame with its values, and the words that they add to the word list."""
    added = {}

    def put(match: re.Match) -> str:
        value, sounds = values.value(match[1], rng)
        if sounds:
            added[value] = {"word": value, "readings": [{"ipa": sounds, "pos": [], "gloss": ""}], "sure": True, "hand": True}
        return value

    return SLOT.sub(put, frame), added
