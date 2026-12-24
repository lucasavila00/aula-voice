"""Sentences with names from code: abbreviations, file names, `snake_case`, `camelCase`, `std::vec`.

`rows` fills the frames of `texts/g2p/frames_code_en.tsv` with random names. The names are written as a person writes them ("EC2",
"main.rs"). Then the text goes through the text step of aula, as each text for the G2P: "EC two", "main dot R S".

How a name is read:

- 2 to 5 capitals are letters, unless the word lists have them as a word (JSON).
- aula writes `_` and `::` as a space, and `/` as "slash" in a path or a space between two abbreviations (TCP/IP). `-` is a space.
- The words of `camelCase` are one word, with one main stress on the last one.
"""

import hashlib
import random
import re
from collections import ChainMap
from pathlib import Path

from .frames import ENDINGS, Values
from .front import inputs
from .inflect import add_s
from .sentences import Label, label
from .symbols import STRESS, VOWELS, one_main_stress
from .words import LETTERS, spell

FRAMES = Path(__file__).parents[3] / "texts" / "g2p" / "frames_code_en.tsv"
SLOT = re.compile(r"(?:\b(a/an|A/An) )?\{(\w+)\}")
# The words that the dictionary does not settle. The small words inside a name have their strong form: "isEmpty", "sort_by".
SMALL = {"is": "ˈɪz", "to": "tˈuː", "by": "bˈaɪ", "on": "ˈɒn", "in": "ˈɪn", "has": "hˈæz", "for": "fˈɔː", "from": "fɹˈɒm", "with": "wˈɪð",
         "of": "ˈɒv", "at": "ˈæt", "can": "kˈæn", "as": "ˈæz", "or": "ˈɔː", "and": "ˈænd", "not": "nˈɒt", "no": "nˈəʊ", "if": "ˈɪf",
         # The words of code with two pronunciations.
         "read": "ɹˈiːd", "update": "ʌpdˈeɪt", "close": "klˈəʊz", "row": "ɹˈəʊ", "use": "jˈuːz", "param": "pˈæɹæm", "params": "pˈæɹæmz",
         "reducer": "ɹɪdjˈuːsə"}
# The words that are common in code, on top of the common words of the sentences.
CODE = """get set add remove delete create update make build run start stop load save read write open close send fetch post push pull sort filter map reduce
find search index count total size length width height max min value key name type kind state status error result item items list array table row column
user users file files path folder node tree root parent child children event click change input output button form page view model data date time
token hash cache queue stack buffer stream reader writer handler client server request response query order number string text line word char
test check valid empty default config option options param params left right top bottom first last next previous current new old temp main core base
use render effect memo ref context store action reducer loop batch layer loss rate step epoch learning train eval score mask image video audio frame""".split()

COMMANDS = "ls rc cp mv rm df du wc ps cd ssh scp npm npx".split()


class Names:
    """Random names from code. Each is (the text, the phonemes)."""

    def __init__(self, values: Values, dictionary: dict, rng: random.Random):
        self.values, self.dictionary, self.rng = values, dictionary, rng
        self.words = {word: SMALL.get(word) or dictionary[word]["readings"][0]["ipa"] for word in [*SMALL, *CODE, *values.names]
                      if word in SMALL or word in dictionary and len(dictionary[word]["readings"]) == 1}
        self.code = [word for word in [*CODE, *SMALL] if word in self.words]
        # aula writes "sort_by" as "sort by": in a name of parts, a word has the sound that it has in a sentence.
        self.plain = [word for word in self.words if label(f"the {word} table", dictionary).ipa == f"ðə {self.words[word]} tˈeɪbəl"]
        self.plain_code = [word for word in self.plain if word in set(CODE)]
        self.endings = [e for e in ENDINGS if not re.search(r"\d", e)]
        said = inputs([f"file.{ending}" for ending in self.endings], "en")
        self.endings = [(ending, self._ending(text.split(" dot ")[1:])) for ending, (text,) in zip(self.endings, said, strict=True)]
        self.digits = self.said([self._digits() for _ in range(20_000)])
        self.hours = self.said([str(n) for n in range(1, 13)])
        self.versions = self.said([self._version() for _ in range(5_000)])

    def said(self, texts: list[str]) -> list[tuple[str, str]]:
        """Each text with the phonemes of what aula makes of it: capitals and one letter by name, and number words."""
        def sounds(word: str) -> str:
            return spell(word) if word.isupper() or len(word) == 1 else self.dictionary[word]["readings"][0]["ipa"]

        return [(text, " ".join(map(sounds, words.split()))) for text, (words,) in zip(texts, inputs(texts, "en"), strict=True)]

    def _ending(self, parts: list[str]) -> str:
        """The phonemes of the end of a file name as aula writes it: "T S" or "json"."""
        return " dˈɒt ".join(spell(part.replace(" ", "")) if part.isupper() else self.dictionary.get("." + part, self.dictionary.get(part))["readings"][0]["ipa"]
                            for part in parts)

    def _digits(self) -> str:
        """1 to 3 letters and a number: "S3", "EC2", "K8s"."""
        rng = self.rng
        while True:
            word = self.letters()[:3] if rng.random() < 0.6 else rng.choice(list(LETTERS))
            if len(word) == 1 or word not in self.dictionary or "hand" in self.dictionary[word]:
                break
        number = rng.choice((rng.randint(1, 9), rng.randint(1, 9), rng.randint(10, 99), rng.randint(100, 999), rng.randint(2010, 2029)))
        return f"{word}{number}" + "s" * (rng.random() < 0.1)

    def _version(self) -> str:
        return ".".join(str(self.rng.randint(0, 40)) for _ in range(self.rng.choice((2, 3))))

    def word(self) -> str:
        return self.rng.choice(self.code if self.rng.random() < 0.6 else self.values.names)

    def letters(self) -> str:
        """2 to 5 letters. A third are real abbreviations."""
        if self.rng.random() < 0.33:
            while len(word := self.rng.choice(self.values.letters)) < 2:
                pass
            return word
        while True:
            word = "".join(self.rng.choice(list(LETTERS)) for _ in range(self.rng.choice((2, 3, 3, 3, 3, 4, 4, 5))))
            if word not in self.dictionary and word.lower() not in self.dictionary:
                return word

    def parts(self, separator: str, counts=(2, 2, 2, 3), spoken: str = " ") -> tuple[str, str]:
        words = [self.rng.choice(self.plain_code if self.rng.random() < 0.6 else self.plain) for _ in range(self.rng.choice(counts))]
        text = separator.join(words)
        return text, spoken.join(self.words[word] for word in words)

    def cased(self, first_capital: bool) -> tuple[str, str]:
        out, sounds = "", ""
        for n in range(self.rng.choice((2, 2, 3, 3, 4) if not first_capital else (2, 2, 3))):
            if n and self.rng.random() < 0.1:
                word = self.letters()
                out, sounds = out + word, sounds + spell(word)
            else:
                word = self.word()
                out, sounds = out + (word.capitalize() if n or first_capital else word), sounds + self.words[word]
        return out, one_main_stress(sounds)

    def make(self, slot: str) -> tuple[str, str]:
        rng = self.rng
        if slot in ("letters", "plural"):
            word = self.letters()
            return (word, spell(word)) if slot == "letters" else (word + "s", add_s(spell(word)))
        if slot == "tool":
            word = rng.choice(self.values.tools)
            return word, self.dictionary[word]["readings"][0]["ipa"]
        if slot in ("digits", "version"):
            return rng.choice(self.digits if slot == "digits" else self.versions)
        if slot == "command":
            word = rng.choice(COMMANDS)
            return word, self.dictionary[word]["readings"][0]["ipa"]
        if slot == "hour":
            text, sounds = rng.choice(self.hours)
            half = rng.choice(("am", "pm"))
            return f"{text}{rng.choice(('', ' '))}{half}", f"{sounds} {spell(half)}"
        if slot == "etc":
            return "etc.", f"ˈɛt {self.dictionary['cetera']['readings'][0]['ipa']}"
        if slot == "versus":
            return rng.choice(("vs.", "vs")), self.dictionary["versus"]["readings"][0]["ipa"]
        if slot == "pair":
            a, b = self.letters(), self.letters()
            return f"{a}/{b}", f"{spell(a)} {spell(b)}"
        if slot == "snake":
            return self.parts("_", (2, 2, 3, 3, 4))
        if slot == "kebab":
            return self.parts("-")
        if slot == "module":
            return self.parts("::")
        if slot in ("camel", "pascal"):
            return self.cased(slot == "pascal")
        if slot == "flag":
            text, sounds = self.parts("-", (1, 1, 2, 2, 3))
            return f"--{text}", f"dˈæʃ dˈæʃ {sounds}"
        if slot == "dotted":
            names = [self.cased(False) if rng.random() < 0.25 else self.parts("_", (1, 1, 1, 2)) for _ in range(rng.choice((2, 2, 3)))]
        elif slot == "file":
            names = [rng.choice((lambda: self.parts("-", (1, 1, 2)), lambda: self.parts("_", (1, 1, 2)), lambda: self.cased(False),
                                 lambda: self.cased(True)))()]
            if rng.random() < 0.3:
                folder = "src" if rng.random() < 0.4 else rng.choice(self.plain)
                names[0] = (f"{folder}/{names[0][0]}", f"{spell('src') if folder == 'src' else self.words[folder]} slˈæʃ {names[0][1]}")
            names.append(rng.choice(self.endings))
        else:
            raise ValueError(f"no slot {slot!r}")
        return ".".join(name[0] for name in names), " dˈɒt ".join(name[1] for name in names)


_CAMEL = re.compile(r"[A-Z]{2,}(?![a-z])|[A-Z]?[a-z]+|[A-Z]")


def _one(word: str, dictionary: dict) -> str | None:
    """The phonemes of one word or abbreviation inside a name, or None when it is not certain."""
    if len(word) == 1:
        return LETTERS.get(word.upper())
    if word in SMALL and word not in dictionary or word.lower() in SMALL and not word.isupper():
        return SMALL[word.lower()]
    entry = dictionary.get(word) or (None if word.isupper() else dictionary.get(word.lower()) or dictionary.get(word.capitalize()))
    return entry["readings"][0]["ipa"] if entry and entry["sure"] and len(entry["readings"]) == 1 else None


def read_name(name: str, dictionary: dict) -> str | None:
    """The phonemes of a name from code in the text of aula ("main dot R S", "std vec", "getHTML", "TCP/IP"), or None when a part
    of it is not certain."""
    if entry := dictionary.get(name):
        return entry["readings"][0]["ipa"] if entry["sure"] and len(entry["readings"]) == 1 else None
    if re.fullmatch("[A-Z]{2,}s", name):
        one = _one(name[:-1], dictionary) or (spell(name[:-1]) if len(name) == 3 or len(name) <= 6 and name[:-1].lower() not in dictionary else None)
        return one and add_s(one)
    if name.startswith("@"):
        rest = read_name(name[1:], dictionary) if "/" in name else None
        return rest and f"ət {rest}"
    for mark in ("::", "/", "-", "_"):
        if mark in name.strip("_"):
            parts = name.split(mark)
            sounds = [part and read_name(part, dictionary) for part in parts]
            if not all(sounds):
                return None
            return (" " if mark != "/" or all(part.isupper() for part in parts) else " slˈæʃ ").join(sounds)
    if re.fullmatch("[a-z]+|[A-Z][a-z]+|[A-Z]+", name):
        return _one(name, dictionary)
    parts = _CAMEL.findall(name)
    if "".join(parts) != name or len(parts) > 6:
        return None
    sounds = [_one(part, dictionary) for part in parts]
    return one_main_stress("".join(sounds)) if all(sounds) else None


def label_code(text: str, dictionary: dict) -> Label:
    """`label` of a text from aula that has names from code. A name with an uncertain part is a reason."""
    added: dict[str, dict] = {}
    names: dict[str, str] = {}

    def put(match: re.Match) -> str:
        name = match[0]
        flag = name.startswith("--")
        if not flag and (name.isalpha() and (name in dictionary or name[1:].islower() or name.islower()) or not re.search("[A-Za-z]", name)):
            return name
        if not flag and re.fullmatch("[A-Za-z]+(-[A-Za-z]+)+", name) and not re.search("[a-z][A-Z]", name):
            return name  # "well-known": the hyphen is a space for `label`
        sounds = read_name(name.removeprefix("--"), dictionary)
        if sounds is None:
            return name
        mark = "Zq" + "".join(chr(97 + int(d)) for d in str(len(added)))
        added[mark] = {"readings": [{"ipa": sounds, "pos": [], "gloss": ""}], "sure": True, "derived": False, "hand": True}
        names[mark] = name.removeprefix("--")
        return "— " * flag + mark

    found = label(re.sub(r"(?<![\w@/:.-])(?:--)?@?[A-Za-z][\w/:@-]*\w|(?<![\w@/:.-])[A-Za-z]", put, text), ChainMap(added, dictionary))
    open_places = {n for _, n, _ in found.reasons}
    for n, token in enumerate(found.tokens):
        if n not in open_places and re.fullmatch("[A-Z]{2,}s", token.text) and token.text not in dictionary:
            found.reasons.append(("word", n, []))  # "BUDs": letters or a word. It is not "buds"
        token.text = names.get(token.text, token.text)
    return found


def held_out(name: str) -> bool:
    """True for one name in eight: a test has it, and no training row."""
    return hashlib.sha256(f"technical {name.lower()}".encode()).digest()[0] % 8 == 0


def read_frames() -> list[tuple[str, dict[str, str]]]:
    out = []
    for line in FRAMES.read_text(encoding="utf-8").splitlines():
        if line and line[0] != "#":
            frame, *fixed = line.split("\t")
            out.append((frame, dict(part.split("=") for part in fixed)))
    return out


def fill(frame: str, fixed: dict[str, str], names: Names) -> dict | None:
    """The frame with a name in each slot, as a person writes it, or None when a word of the frame is not certain."""
    added, texts, slots = {}, {}, []

    def teach(word: str, sounds: str) -> None:
        added[word] = {"readings": [{"ipa": sounds, "pos": [], "gloss": ""}], "sure": True, "derived": False, "hand": True}

    for word, sounds in fixed.items():
        teach(word, sounds)

    def put(match: re.Match) -> str:
        text, sounds = names.make(match[2])
        mark = f"Zq{'abcdefgh'[len(texts)]}"
        texts[mark] = text
        slots.append((match[2], text))
        teach(mark, sounds)
        article = ""
        if match[1]:
            article = ("an " if sounds.lstrip(STRESS)[:1] in tuple(VOWELS) else "a ")
            article = article.capitalize() if match[1][0] == "A" else article
        return article + mark

    sentence = SLOT.sub(put, frame)
    found = label(sentence, ChainMap(added, names.dictionary)).ipa
    if found is None:
        return None
    return {"text": re.sub(r"(Zq[a-h])", lambda m: texts[m[1]], sentence), "ipa": found, "source": "code", "names": slots}


def rows(values: Values, dictionary: dict, count: int, rng: random.Random) -> list[dict]:
    names, frames = Names(values, dictionary, rng), read_frames()
    out = []
    made = [row for _ in range(count) if (row := fill(*rng.choice(frames), names))]
    for row, found in zip(made, inputs([row["text"] for row in made], "en"), strict=True):
        # aula writes some abbreviations as words ("GB"), and some names have another reading in a sentence. Those rows go out.
        if len(found) == 1 and all(name in found[0] for slot, name in row["names"] if slot in ("letters", "plural")):
            if label_code(found[0], dictionary).ipa in (None, row["ipa"]):
                out.append({**row, "text": found[0]})
    return out
