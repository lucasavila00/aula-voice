"""The phonemes of a Portuguese or Spanish sentence, where the dictionary and the rules are certain.

`label(text, language)` gives the phonemes, or the reasons why they are not certain, in the form of the English
`sentences.py`. Its text has no digits: `Language.read` puts the numbers in words first (numbers.py). These depend on the sentence:

- A small word has no stress, or a second stress. Alone, or at the end of a phrase, it has a main stress.
- Letters with spaces ("A P I") are one word, by the rule of the English `are_letters`.
- A final s of Portuguese is /z/ before a vowel or a voiced consonant ("os olhos").
- A word with two pronunciations ("o jogo", "eu jogo") takes the one of its part of speech, where the words before it leave only one.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import sentences as english
from ..sentences import Label, Token, are_letters
from . import dictionary, lists, numbers

PAUSES = set(";:,.!?—…()¿¡")


@dataclass
class Language:
    """The rules, the word list and the two forms of each list that a sentence needs."""

    module: object
    words: dict[str, dict]
    genders: dict[str, str] = field(default_factory=dict)
    pattern: re.Pattern = field(init=False)
    names: re.Pattern = field(init=False)

    def __post_init__(self):
        m = self.module
        small = {w: "" for w in [*m.WEAK, *m.HALF]}
        self.genders = {w.lower(): e["gender"] for w, e in self.words.items() if e.get("gender") and w.islower()}
        self.genders |= {w: "" for w, e in self.words.items() if e["readings"] and all(r["pos"] == ["verb"] for r in e["readings"])} | small
        for word, gender in self.genders.items():  # "visitas" has only its verb in Wiktionary, and "visita" is a noun
            if not gender and word.endswith("s") and word not in small and "noun" in {p for r in self.words.get(word[:-1], {"readings": []})["readings"] for p in r["pos"]}:
                self.genders[word] = self.words[word[:-1]]["gender"]
        names = "|".join(re.escape(w) for w in sorted((w for w in self.words if not w.isalpha()), key=len, reverse=True)) or "(?!)"
        self.names = re.compile(rf"(?<![\w.])(?:{names})(?!\w)")
        self.pattern = re.compile(rf"(?P<name>(?<![\w.])(?:{names})(?!\w))|(?P<spelled>(?<![\w.'])[A-ZÑ](?: [A-ZÑ])+(?![\w']))|(?P<word>[^\W\d_]+)"
                                  r"|(?P<space>\s+)|(?P<hyphen>-)|(?P<mark>[" + re.escape(m.MARKS) + r"])|(?P<other>.)")

    def read(self, text: str) -> str | None:
        """`text` with its numbers in words. The names with a point in the word list ("Node.js") stay."""
        kept: list[str] = []

        def keep(match: re.Match) -> str:
            kept.append(match[0])
            return chr(0xE000 + len(kept) - 1)

        text = self.names.sub(keep, text)
        said = numbers.spoken(text, self.module, self.genders)
        return said and re.sub("[\ue000-\uf8ff]", lambda m: kept[ord(m[0]) - 0xE000], said)

    def _hand(self, word: str) -> bool:
        return bool(self.words.get(word, {}).get("hand"))

    def _name(self, word: str) -> bool:
        return self.words.get(word, {}).get("group") == "name"

    def find(self, word: str, starts: bool, named: bool = False) -> list[dict]:
        """The readings of `word`. The first word of a sentence has a capital for its place, or it starts a name ("Sean Kelly":
        `named` says that the next word has a capital too)."""
        small = word.lower()
        if word.isupper() and len(word) > 1:
            entry = self.words.get(word)
        elif word != small and starts and not (self._name(word) and (named and word not in self.module.IMPERATIVES or self._hand(small))):
            entry = self.words.get(small) or self.words.get(word)
        else:
            entry = self.words.get(word) or self.words.get(small)
        if entry and entry["readings"]:
            return entry["readings"]
        if entry is None and not word.isupper() and self.module.native(small) and self.module.REGULAR.search(small):
            options = self.module.read(small)
            sounds = self.module.usual(small, "", options)
            return [{"ipa": sounds, "pos": [], "gloss": ""}] if sounds else []
        return []


def load(data: Path, code: str) -> Language:
    return Language(dictionary.MODULES[code], dictionary.load(data))


def clean(text: str) -> str:
    """`text` with one way to write each mark, as the model reads it."""
    text = text.replace("«", '"').replace("»", '"').replace("„", '"').replace("−", "-")
    text = re.sub(r"º\.(?= [a-zà-ÿ])", "º", text)  # "1º. de mayo"
    return re.sub(r"(?<=\w)'(?=\w)", "'", english.clean(text))


def _by_context(readings: list[dict], words: list[str], module) -> list[dict]:
    """The readings of a word that the words before it in the phrase allow. `words` ends with the word before it."""
    nouns = [r for r in readings if {"noun", "adjective"} & set(r["pos"])]
    verbs = [r for r in readings if "verb" in r["pos"]]
    before = words[-1] if words else ""
    second = words[-2] if len(words) > 1 else ""
    if before in ("os", "as") and all("s" != r["ipa"][-1] for r in readings) and len(verbs) == 1:  # "e depois os solto"
        return verbs
    if len(nouns) == 1 and before in module.DETERMINERS and not (before in ("o", "a", "os", "as") and module.pronoun(second)) \
            and not (before in ("a", "para", "de", "em", "por", "sem") and any("harvest" in r["gloss"] for r in readings)):
        return nouns
    if len(verbs) == 1 and before in module.BEFORE_VERB:
        return verbs
    return readings


def letter_words(module) -> set[str]:
    """The letters that are also a word."""
    return {letter for letter in module.LETTERS if letter.lower() in module.WEAK}


def label(text: str, language: Language) -> Label:
    """The phonemes of `text` (clean text in words), or why they are not certain."""
    module = language.module
    tokens = [Token(m.group(0), m.lastgroup) for m in language.pattern.finditer(text)]
    words = [n for n, t in enumerate(tokens) if t.kind in ("word", "name", "spelled", "other")]
    pauses = {n for n, t in enumerate(tokens) if t.kind == "mark" and t.text in PAUSES}
    reasons, phrase = [], []
    for place, n in enumerate(words):
        token = tokens[n]
        previous, following = words[place - 1] if place else None, words[place + 1] if place + 1 < len(words) else None
        if previous is None or pauses & set(range(previous + 1, n)):
            phrase = []
        closes = following is None or bool(pauses & set(range(n + 1, following)))
        starts = previous is None or any(tokens[m].text in ".?!…:\"“¿¡—" for m in range(previous + 1, n))
        small = token.text.lower()
        if token.kind == "other":
            reasons.append(("spoken", n, []))
        elif token.kind == "spelled" and not are_letters(token.text, starts, closes, letter_words(module)):
            reasons.append(("letter", n, []))
        elif token.kind == "spelled" or small in module.WEAK and token.text in module.LETTERS and not starts:
            token.ipa = lists.spell(token.text.replace(" ", ""), module)
        elif len(token.text) == 1 and small not in module.WEAK:
            if small.upper() in module.LETTERS and token.text.isascii():
                token.ipa = module.LETTERS[small.upper()]
            else:
                reasons.append(("word", n, []))
        elif (small in module.WEAK or small in module.HALF) and not (token.text.isupper() and len(small) > 1) and not (
                token.text.istitle() and not starts and language.words.get(token.text, {}).get("hand")):
            ends = following is None or any(tokens[m].text in ".?!…;" for m in range(n + 1, following))
            joins = small in module.JOINED and not ends and phrase[-1:] != ["por"]  # "por que," has its stress
            token.ipa = _small(small, closes and not joins and not (n and tokens[n - 1].kind == "hyphen"), language)  # "ajudá-los" has one stress
        else:
            readings = language.find(token.text, starts, following is not None and following == n + 2 and tokens[following].text.istitle() and len(tokens[following].text) > 1)
            if not readings:
                reasons.append(("spoken" if token.text.isupper() else "word", n, []))
            elif len(readings) == 1:
                token.ipa = readings[0]["ipa"]
            else:
                fitting = _by_context(readings, phrase, module)
                if len(fitting) == 1:
                    token.ipa = fitting[0]["ipa"]
                else:
                    reasons.append(("reading", n, [r["ipa"] for r in fitting]))
        phrase.append("-" * (n > 0 and tokens[n - 1].text == "-") + small)  # "torna-se gelo": this "se" says nothing about "gelo"
    _finish(tokens, module)
    return Label(tokens, reasons)


def _small(word: str, closes: bool, language: Language) -> str:
    module = language.module
    if not closes and word in module.WEAK:
        return module.WEAK[word]
    if closes and word in module.STRONG:
        return module.STRONG[word]
    if word in module.WEAK:  # the end of a phrase
        strong = module.WEAK[word].replace("ʊ", "u").replace("ɪ", "i")
        return re.sub(f"([{''.join(v for v in module.VOWELS if len(v) == 1)}])", r"ˈ\1", strong, count=1)
    entry = language.words.get(word)
    sounds = module.STRONG.get(word) or (entry["readings"][0]["ipa"] if entry and entry["readings"] else module.read(word)[0])
    return sounds if closes else sounds.replace("ˈ", "ˌ")


def settle(found: Label, answers: dict[int, str], module) -> Label:
    """The label with the phonemes of `answers` (position to phonemes) for its reasons."""
    for _, n, _ in found.reasons:
        found.tokens[n].ipa = answers[n]
    found.reasons = []
    _finish(found.tokens, module)
    return found


def _finish(tokens: list[Token], module) -> None:
    """The marks and spaces, and the sounds that change before the next word."""
    before = None
    for token in tokens:
        if token.kind in ("space", "hyphen"):
            token.ipa = " "
        elif token.kind == "mark":
            token.ipa = token.text
            before = None
        else:
            if before is not None and before.ipa and token.ipa:
                before.ipa = module.join(before.ipa, token.ipa)
            before = token
