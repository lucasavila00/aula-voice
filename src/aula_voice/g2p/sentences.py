"""The phonemes of an English sentence, where the dictionary and the rules here are certain.

`label(text, dictionary)` gives the phonemes, or the reasons why they are not certain. Each word has the
pronunciation that it has alone, with no change at its borders: `pronounce` and a lexicon can then change one
word. Only these depend on the sentence:

- A function word has no stress, and some have a weak vowel ("of" /əv/). Alone, it is strong: "What?" /wˈɒt/.
- "the" is /ðə/ before a consonant and /ði/ before a vowel. "to" is /tə/ and /tu/.
- A point inside a name is "dot": "Node.js", "example.com". A list has the endings, so a missing space is no name.
- A heteronym takes the reading of its part of speech, where the words next to it leave only one.
- "A" is the article or the letter: `_capital_a`. Letters with spaces ("A P I") are one word: `are_letters`.

A reason is `(kind, position, options)`. scripts/g2p_label.py gives the sentences with one to an LLM.
"""

import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass

from .inflect import add_s
from .symbols import PUNCTUATION, STRESS, VOWELS
from .words import LETTERS, read_hand, spell

# The weak forms are those of the dictionary ("weak form", "unstressed"). A word with no entry here has stress.
WEAK = {
    "a": "ə", "an": "ən", "and": "ənd", "of": "əv", "for": "fə", "from": "fɹəm", "at": "ət", "as": "əz", "than": "ðən",
    "but": "bət", "or": "ɔː", "nor": "nɔː", "if": "ɪf", "in": "ɪn", "on": "ɒn", "by": "baɪ", "with": "wɪð",
    "is": "ɪz", "am": "əm", "are": "ɑː", "was": "wəz", "were": "wə", "be": "bi", "been": "bɪn",
    "can": "kən", "could": "kʊd", "will": "wɪl", "would": "wʊd", "should": "ʃʊd", "must": "məst", "may": "meɪ",
    "might": "maɪt", "shall": "ʃəl", "i": "aɪ", "he": "hi", "she": "ʃi", "we": "wi", "me": "mi", "you": "ju", "it": "ɪt",
    "they": "ðeɪ", "him": "hɪm", "her": "hɜː", "us": "əs", "them": "ðəm", "my": "maɪ", "your": "jɔː", "our": "aʊə",
    "his": "hɪz", "their": "ðɛə", "its": "ɪts", "i'm": "aɪm", "i'll": "aɪl", "i've": "aɪv", "i'd": "aɪd", "he's": "hiz",
    "she's": "ʃiz", "it's": "ɪts", "we're": "wɪə", "they're": "ðɛə", "you're": "jɔː", "we've": "wiv", "you've": "juv",
    "they've": "ðeɪv", "we'll": "wil", "you'll": "jul", "he'll": "hil", "she'll": "ʃil", "they'll": "ðeɪl",
    "it'll": "ɪtəl", "he'd": "hid", "she'd": "ʃid", "we'd": "wid", "you'd": "jud", "they'd": "ðeɪd",
}
# The strong forms, for a word that is the whole phrase. "his" and "a" are heteronyms in the dictionary only on paper.
STRONG = {"a": "ˈeɪ", "the": "ðˈiː", "is": "ˈɪz", "his": "hˈɪz", "be": "bˈiː", "as": "ˈæz", "he": "hˈiː", "with": "wˈɪð",
          "do": "dˈuː", "does": "dˈʌz", "has": "hˈæz", "we": "wˈiː", "she": "ʃˈiː", "doing": "dˈuːɪŋ", "mr": "mˈɪstə",
          "mrs": "mˈɪsɪz", "ms": "mˈɪz", "i": "ˈaɪ", "am": "ˈæm", "to": "tˈuː"}
PRONOUNS = {"i", "you", "he", "she", "it", "we", "they"}
OBJECTS = {"me", "you", "him", "her", "it", "us", "them"}
MODALS = {"will", "can", "could", "would", "should", "must", "may", "might", "shall", "cannot", "can't", "don't", "didn't",
          "doesn't", "won't", "wouldn't", "couldn't", "shouldn't", "let's", "i'll", "you'll", "he'll", "she'll", "we'll",
          "they'll", "it'll"}
DETERMINERS = {"the", "a", "an", "my", "your", "his", "her", "our", "their", "its", "every", "each", "another"}
BE = {"is", "are", "was", "were", "be", "been", "being", "am", "i'm", "it's", "he's", "she's", "we're", "they're", "you're"}
PREPOSITIONS = {"in", "on", "at", "by", "for", "from", "with", "to", "of", "into", "without", "about"}
WH = {"what", "when", "where", "who", "whom", "whose", "which", "why", "how"}
# Forms that make "have" an auxiliary: they do not start a noun phrase.
PARTICIPLES = {"been", "become", "gone", "done", "got", "seen", "taken", "given", "begun", "come", "had", "told", "heard",
               "kept", "read", "put", "made", "not", "never", "already", "ever", "always", "just"}
# After "have" these start a noun phrase, so it is the main verb. After "do" they are its object.
QUANTITIES = {"no", "some", "any", "many", "more", "few", "several", "enough", "plenty", "little", "only", "all", "both",
              "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "to", "this", "these"}
THINGS = {"it", "this", "that", "so", "something", "anything", "nothing", "everything"}
LETTER_WORDS = {"A", "I"}  # the letters that are also a word
# After "A" these show that it is the letter ("A is true", "A to Z").
_AFTER_A = {"is", "was", "are", "has", "and", "or", "to", "of"}
# After these, "A" can start a quotation with no marks.
_QUOTING = {"read", "reads", "say", "says", "said", "saying", "sayings", "write", "writes", "wrote", "written", "called"}
# The word before the noun "update", and before the verb. All other neighbours leave it open.
_THE_UPDATE = set("""software firmware security driver browser system programme content market status traffic state key safety allergy radar bios windows
latest new newest recent last final next future minor major single slight quick tiny small large big biggest regular daily weekly monthly periodic constant automatic
manual remote dynamic faulty fake urgent third second rolling fuller written patch critical essential important complete multiple more any some no this that these
those unsigned unlimited background encryption wireless atomic cascading check checks install installing download downloads downloading since after before during
includes needs need receive receives scheduled schedule review""".split()) | (PREPOSITIONS - {"to"})
_TO_UPDATE = set("please never not always also automatically then now just and or really must who users people members nobody everyone".split()) | PRONOUNS
_AUXILIARY = {"have": "həv", "has": "həz", "had": "həd", "do": "du", "does": "dəz", "did": "dɪd"}

_HAND = sorted((w for w in read_hand() if not w.isalpha()), key=len, reverse=True)
_NAMES = "|".join(re.escape(w) for w in _HAND if w[0] != ".")
# These stand only before another ending ("index.d.ts").
_MIDDLE = (".d", ".test", ".config")
_ENDINGS = "|".join(re.escape(w) + (r"(?=\.\w)" if w in _MIDDLE else "") for w in _HAND if w[0] == ".")
TOKEN = re.compile(rf"(?P<name>(?<![\w.])(?:{_NAMES})(?!\w))|(?P<ending>(?<=\w)(?:{_ENDINGS})(?!\w))"
                   # The other points of the same name: "demo.example.dev".
                   rf"|(?P<dot>(?<=\w)\.(?=[a-z][a-z0-9-]*(?:{_ENDINGS})(?!\w)))"
                   r"|(?P<spelled>(?<![\w.'])[A-Z](?: [A-Z])+(?![\w']| [A-Z]s\b))"  # "C P U" is one word
                   r"|(?P<word>[^\W\d_]+(?:'[^\W\d_]+)*)|(?P<number>[£$€]?\d+(?:[.,:/]\d+)*(?:%|[a-z]+)?)|(?P<space>\s+)"
                   r"|(?P<hyphen>-)|(?P<mark>[" + re.escape(PUNCTUATION) + r"])|(?P<other>.)")
_TITLES = re.compile(r"\b(Mr|Mrs|Ms)\.(?=\s)")
WORDS = ("word", "number", "other", "name", "ending", "spelled")


@dataclass
class Token:
    text: str
    kind: str
    ipa: str | None = None


@dataclass
class Label:
    tokens: list[Token]
    reasons: list[tuple[str, int, list[str]]]

    @property
    def text(self) -> str:
        return "".join(t.text for t in self.tokens)

    @property
    def ipa(self) -> str | None:
        """The phonemes, or None when a word is not certain. A space stands between two words, also at a hyphen."""
        if self.reasons:
            return None
        return re.sub(" +", " ", "".join(t.ipa or "" for t in self.tokens)).strip()

    def settle(self, answers: dict[int, str]) -> "Label":
        """The label with the phonemes of `answers` (position to phonemes) for its reasons."""
        for _, n, _ in self.reasons:
            self.tokens[n].ipa = answers[n]
        self.reasons = []
        _join(self.tokens)
        return self


def clean(text: str) -> str:
    """`text` with one way to write each mark, as the model reads it."""
    text = unicodedata.normalize("NFC", text)
    for old, new in (("’", "'"), ("‘", "'"), ("´", "'"), ("`", "'"), ("...", "…"), ("\u00ad", ""), ("\u200b", "")):
        text = text.replace(old, new)
    text = re.sub(r"(?<!\w)'(?=\w)([^\"]*?[\w.,!?…])'(?!\w)", r'"\1"', text)  # 'quoted' words, not the end of "boys'"
    text = re.sub(r"\s+[-–—]+\s+|–|—|--", "—", text)
    text = re.sub(r"\s*—\s*", " — ", text)
    return _TITLES.sub(r"\1", " ".join(text.split()))


def _lookup(word: str, first: bool, dictionary: dict) -> list[dict] | None:
    """The readings of `word`, or None. The first word of a sentence has a capital for its place."""
    small = word.lower()
    if small in STRONG:
        return [{"ipa": STRONG[small], "pos": [], "gloss": ""}]
    exact, lower = dictionary.get(word), dictionary.get(small)
    if word.isupper() and len(word) > 1:
        entry = exact  # "US" is not "us"
    elif word != small and first and word[1:] == small[1:]:
        entry = exact if exact and exact.get("hand") else lower or exact
    else:
        entry = exact or lower
    if entry is None and "'" not in word and not word.isupper():
        entry = dictionary.get(word.capitalize())
    if entry:
        return entry["readings"] if entry["sure"] else [*entry["readings"], {"ipa": None, "pos": [], "gloss": ""}]
    if word.endswith("'s"):
        readings = _lookup(word[:-2], first, dictionary)
        if readings and all(r["ipa"] for r in readings):
            return [{**r, "ipa": add_s(r["ipa"])} for r in readings]
    return _lookup(word[:-1], first, dictionary) if word.endswith("s'") else None


def readings(word: str, dictionary: dict) -> list[str]:
    """Each sound that `word` can have in a sentence: its dictionary readings, and its weak and strong forms."""
    small = word.lower()
    entries = [entry for found in (True, False) for entry in _lookup(word, found, dictionary) or []]
    known = [e["ipa"] for e in entries if e["ipa"]] + [t[small] for t in (WEAK, STRONG, _AUXILIARY) if small in t]
    if small in {"the", "to", "that", "there"} | WH:
        known += ["ðə", "ði", "tə", "tu", "ðət", *(w.replace("ˈ", "") for w in known)]
    return known


def _update(word: str, before: str, after: str, opens: bool) -> str:
    """The part of speech of "update" and "updates", or "" when the words next to it leave it open."""
    object_follows = after in DETERMINERS - {"every", "each"} | OBJECTS | {"this", "these", "both", "itself"} and not (word == "updates" and after in ("a", "an"))
    if before in DETERMINERS or before.endswith("'s"):
        return "noun"
    if before == "to":
        return "verb" if word == "update" else "noun"
    if before in MODALS or object_follows and before not in PREPOSITIONS | {"this"}:
        return "verb"
    if before in _THE_UPDATE:
        return "" if after == "automatically" else "noun"
    if before in _TO_UPDATE:
        return "verb" if after not in ("", "of", "are") and (word == "update" or before not in ("and", "or")) else ""
    return "verb" if opens and word == "update" and after and after not in PREPOSITIONS | {"after", "before", "is", "was"} else ""


def _by_context(readings: list[dict], before: str, after: str) -> list[dict]:
    """The readings that the words next to a heteronym allow."""
    if any(r["ipa"] is None for r in readings):
        return readings
    past = [r for r in readings if "past" in r["gloss"]]
    plain = [r for r in readings if "verb" in r["pos"] and r not in past]
    phrase = DETERMINERS | OBJECTS | PREPOSITIONS | {"", "this", "that", "these", "those"}
    if before in MODALS or (before == "to" and after in phrase):
        return plain or readings
    if before in DETERMINERS:
        return [r for r in readings if r["pos"] != ["verb"]] or readings
    if past and before in BE | {"have", "has", "had", "i've", "we've", "you've", "they've"}:
        return past
    if before in {"i", "you", "we", "they"} and after in DETERMINERS | OBJECTS and not past:
        return plain or readings
    return readings


def _function_word(word: str, before: str, after: str, question: bool, opens: bool,
                   participle: bool) -> str | list[str] | None:
    """The sounds of a function word that has a word after it, the options when they are not certain, or None when
    `word` is not a function word. `opens` is true for the first word of a phrase. `participle` is true when the
    word after it can only be a verb in the past ("walked", not "tired")."""
    if word in WEAK:
        return WEAK[word]
    if word == "that":
        if opens and (after in BE | MODALS | {"has", "had", "does"}) or after in {"one", "way"}:
            return "ðˈæt"
        if not opens and after in PRONOUNS - {"it"} | {"the", "there", "i'm", "he's", "she's", "they're", "we're", "his"}:
            return "ðət"
        return ["ðət", "ðˈæt"]
    if word == "there":
        return "ðɛə" if after in {"is", "are", "was", "were", "will", "has", "have", "must", "may", "might"} else "ðˈɛə"
    if word in ("there's", "there're"):
        return "ðɛəz" if word == "there's" else "ðɛəɹə"
    if word in ("have", "has", "had"):
        full = {"have": "hˈæv", "has": "hˈæz", "had": "hˈæd"}[word]
        if after in PARTICIPLES or participle:
            return _AUXILIARY[word]
        if not opens and (after in DETERMINERS | QUANTITIES or after[:1].isdigit()):
            return full
        return _AUXILIARY[word] if opens and after in PRONOUNS else [_AUXILIARY[word], full]
    if word in ("do", "does", "did"):
        full = {"do": "dˈuː", "does": "dˈʌz", "did": "dˈɪd"}[word]
        if after == "not" or (opens or before in WH) and after in PRONOUNS:
            return _AUXILIARY[word]
        if before in MODALS | {"to"} or not question and not opens and after in THINGS | DETERMINERS:
            return full
        return [_AUXILIARY[word], full]
    if word in {"who", "which", "when", "where", "whose"}:
        full = {"who": "hˈuː", "which": "wˈɪʧ", "when": "wˈɛn", "where": "wˈɛə", "whose": "hˈuːz"}[word]
        relative = "hu" if word == "who" else full.replace("ˈ", "")
        if question:
            return full if opens else [relative, full]
        return relative
    return None


def are_letters(group: str, starts: bool, closes: bool, words: Collection[str]) -> bool:
    """True when `group` ("A P I") is certain to be letters. At the start of a sentence with words after it, a first letter
    that is one of `words` can be a word: "A C P U fan"."""
    return closes or not starts or group[0] not in words


def _capital_a(tokens: list[Token], n: int, starts: bool, before: str, after: str) -> str | None:
    """The sound of the token "A" at `n`: the letter, the article, or None when it is not certain. `before` and `after` are the
    words next to it in its phrase."""
    joined, following = (tokens[k].text if 0 <= k < len(tokens) else "" for k in (n - 1, n + 1))
    if joined == following == "-" and len(before) > 1:  # "Rock-A-Bye"
        return None
    if before.lower() in _QUOTING and len(after) > 1 and after.lower() not in _AFTER_A:  # "The note reads A good start"
        return None
    if not after or following in ("-", '"', "”") or after.lower() in _AFTER_A:
        return LETTERS["A"]
    if starts:
        return WEAK["a"]
    return LETTERS["A"] if before and not (len(after) > 1 and after[0].isupper()) else None  # a title: "He read A Good Life"


def _only_past(word: str, dictionary: dict) -> bool:
    entry = dictionary.get(word)
    return entry is not None and all(r["pos"] == ["verb"] and "past participle" in r["gloss"] for r in entry["readings"])


def _starts_with_vowel(ipa: str) -> bool:
    return ipa.lstrip(STRESS)[:1] in tuple(VOWELS)


def _join(tokens: list[Token]) -> None:
    """The vowel of each "the" and "to", from the word after it."""
    words = [t for t in tokens if t.kind in WORDS]
    for token, following in zip(words, words[1:], strict=False):
        if token.ipa in ("ð", "t") and following.ipa:  # with no phonemes, the next word is a reason
            vowel = _starts_with_vowel(following.ipa)
            token.ipa += ("i" if vowel else "ə") if token.ipa == "ð" else ("u" if vowel else "ə")


def label(text: str, dictionary: dict) -> Label:
    """The phonemes of `text` (`clean` text), or why they are not certain."""
    tokens = [Token(m.group(0), m.lastgroup) for m in TOKEN.finditer(text)]
    words = [n for n, t in enumerate(tokens) if t.kind in WORDS]
    marks = {n for n, t in enumerate(tokens) if t.kind == "mark" and t.text not in '"“”'}  # a quote is no pause
    reasons = []
    question = text.rstrip("\"”)").endswith("?")
    for place, n in enumerate(words):
        token = tokens[n]
        if token.kind in ("name", "ending"):
            sounds = dictionary[token.text]["readings"][0]["ipa"]
            token.ipa = sounds if token.kind == "name" else f" dˈɒt {sounds}"
            continue
        if token.kind not in ("word", "spelled"):
            reasons.append(("spoken", n, []))
            continue
        word = token.text.lower()
        previous, following = words[place - 1] if place else None, words[place + 1] if place + 1 < len(words) else None
        opens = previous is None or any(m in marks for m in range(previous + 1, n))
        closes = following is None or any(m in marks for m in range(n + 1, following))
        starts = previous is None or any(tokens[m].text in ".?!…:\"“" for m in range(previous + 1, n))
        if token.kind == "spelled":
            if are_letters(token.text, starts, closes, LETTER_WORDS):
                token.ipa = spell(token.text.replace(" ", ""))
            else:
                reasons.append(("letter", n, []))
            continue
        before = "" if opens else tokens[previous].text.lower()
        after = "" if closes else tokens[following].text.lower()
        if token.text.isupper() and (len(word) > 1 or word not in "ai") and token.text not in dictionary:
            reasons.append(("spoken", n, []))
            continue
        if token.text == "A":
            token.ipa = _capital_a(tokens, n, starts, before and tokens[previous].text, after and tokens[following].text)
            if token.ipa is None:
                reasons.append(("letter", n, []))
            continue
        readings = _lookup(token.text, starts, dictionary)
        function = word in WEAK or word in _AUXILIARY or word in WH or word in ("the", "to", "that", "there", "there's")
        if token.text.isupper() and word == "us":
            function = False
        if function and opens and closes:  # the whole phrase
            if readings and len(readings) == 1:
                token.ipa = readings[0]["ipa"]
            else:
                reasons.append(("word", n, []))
        elif word in ("the", "to") and not closes:
            token.ipa = {"the": "ð", "to": "t"}[word]  # its vowel follows from the next word
        elif function and closes:
            if word in OBJECTS | PRONOUNS | {"i'm"} or word in ("that", "there", "why", "how", "what"):
                strong = readings[0]["ipa"] if readings else None
                token.ipa = WEAK.get(word, strong).replace("ə", "ʌ" if word == "us" else "ɛ" if word == "them" else "ə")
            else:
                strong = readings[0]["ipa"] if readings else ""
                reasons.append(("stress", n, [strong.replace("ˈ", ""), strong]))  # never a weak vowel at the end
        elif function and (sounds := _function_word(word, before, after, question, opens,
                                                    _only_past(after, dictionary))):
            if isinstance(sounds, str):
                token.ipa = sounds
            else:
                reasons.append(("stress", n, sounds))
        elif not readings or readings[0]["ipa"] is None:
            reasons.append(("word", n, []))
        else:
            fitting = _by_context(readings, before, after)
            if word in ("update", "updates"):
                fitting = [r for r in readings if _update(word, before, after, opens) in r["pos"]] or readings
            if word == "used" and after == "to":
                reasons.append(("reading", n, ["jˈuːzd", "jˈuːst"]))
            elif len(fitting) == 1:
                token.ipa = fitting[0]["ipa"]
            else:
                reasons.append(("reading", n, [r["ipa"] for r in fitting if r["ipa"]]))
    _join(tokens)
    for token in tokens:
        if token.kind in ("space", "hyphen"):
            token.ipa = " "
        elif token.kind == "mark":
            token.ipa = token.text
        elif token.kind == "dot":
            token.ipa = " dˈɒt "
    return Label(tokens, reasons)
