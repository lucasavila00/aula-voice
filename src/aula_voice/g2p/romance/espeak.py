"""The phonemes of eSpeak NG that the teacher Kokoro read, in the symbols of the G2P, and back.

`convert` gives the label of a recording: the sound that the teacher said, also where eSpeak NG had the wrong one. It never asks
the G2P. `TABLES` has one table for each language: a pattern of Kokoro's letters in one word, and our symbols. The first match
wins, from left to right. Kokoro writes a diphthong with one letter: A /ej/, I /aj/, W /aw/, Y /ɔj/.

`teacher` is the other way: the text that Kokoro must read to say phonemes of the G2P. `convert` of it gives the same
phonemes (tests/test_espeak_labels.py), so a new recording has a true label.

Three things need more than the table:

- **The rhythm.** eSpeak NG puts a second stress on the first syllables of almost each long word ("kˌolokˈadæ"). The G2P does not
  write it, and the voice makes it from the place in the word. So `ˌ` goes away in a word that has a main stress after it. A word with
  only `ˌ` keeps it ("nˌɐ̃ʊ̃"). Where a word has two main stresses ("noɾmˈalmˈente"), the first is `ˌ`, as the G2P writes it.
- **Two symbols for one sound.** eSpeak NG has one sequence where we have two, and the teacher says them alike: "filho" and "família",
  "viu" and "tio", "un" and "um" before a b. There the spelling of the word (`word`) decides.
- **A sound that we have no symbol for** (`θ` in "Python", `h` in "hardware"): `convert` gives None, and the clip is left out.
"""

import re
import unicodedata
from dataclasses import dataclass

NASAL = "\u0303"
_V = "aeiouɐæɛɔAIWYyʊɪ" + NASAL
_STRESS = "ˈˌ"
MARKS = ';:,.!?—…"()“”'
WORD = re.compile("[^ " + re.escape(MARKS) + "]+")
_SPELLED = object()  # the spelling decides: `_spelling`

_PT = [
    # nasal vowels. "uɪŋ" is only in `teacher`: eSpeak NG reads "muito" as "mwˈiŋtʊ"
    ("uɪŋ", f"u{NASAL}j{NASAL}"),
    (f"A(?:ŋ|m(?=[{_STRESS}]?[pb]))(?=[sz]?$)", f"e{NASAL}j{NASAL}"), (f"A(?:ŋ|m(?=[{_STRESS}]?[pb]))", f"e{NASAL}"),
    (f"(?<=[{NASAL}])(?:ŋ|m(?=[{_STRESS}]?[pb]))", ""),
    *((f"{old}(?:ŋ|m(?=[{_STRESS}]?[pb]))", new + NASAL) for old, new in zip("æeiouɪ", "ɐeioui", strict=True)),
    ("ŋ", "n"), (f"(?<={NASAL})[jyɪ]ŋ?", "j" + NASAL), (f"ʊ(?={NASAL})", "w"),
    # the sounds of r
    ("ɾə(?=.)", "r"), ("ɾ$|ɾə$", "r"), (f"(?<=[{_V}])r(?=[{_STRESS}]?[{_V}])", "ɾ"), (f"(?<=[^{_V}{_STRESS}])r", "ɾ"),
    # l, glides and weak vowels
    ("lj$", "lɪ"), ("lj", _SPELLED), (f"(?<=[{_V}])[ʊw](?=[sz]?$)", _SPELLED), (f"(?<=[{_STRESS}])ʊ", "u"), (f"(?<=[{_STRESS}])[ɪy]", "i"),
    (f"(?<![{_STRESS}{_V}])u(?=[sz]?$)", "ʊ"), (f"(?<=[^{_STRESS}{_V}])i(?=[sz]?$)", "ɪ"), (f"(?<=[{_V}])ʊ", "w"),
    (f"(?<=[{_V}])ɪ", "j"), (f"(?<=[^{_V}{_STRESS}])w$", "ʊ"), (f"(?<=[^{_V}{_STRESS}])j$", "ɪ"), ("y", "ɪ"), ("æ", "ɐ"), ("jj", "j"),
    ("A", "ej"), ("I", "aj"), ("W", "aw"), ("Y", "ɔj"),
    ("mm", "m"), ("nn", "n"), ("ʦ", "ts"), ("ː", ""), ("ə", "ɐ"),
]
_ES = [
    ("pː", "p"), ("jj|ʎ(?=.)|ʤ", "ʝ"), ("ʎ$", "l"), ("β", "b"), ("ð", "d"), ("ɣ", "ɡ"), ("ɛ", "e"), ("ɔ", "o"), ("ŋ", "n"),
    (f"m(?=[{_STRESS}]?[pbβm]|$)", _SPELLED), ("mm", "m"), ("A", "ej"), ("I", "aj"), ("W", "aw"), ("Y", "oj"), ("ʦ", "ts"), ("ə", "e"),
    ("(?<=[aeouɛɔ])ɪ", "j"), ("(?<=[aeioɛɔ])ʊ", "w"), ("ɪ", "i"), ("ʊ", "u"),
    (f"(?<=[aeo])i(?=[^{_V}{_STRESS}]|$)", "j"), (f"(?<=[aeo])u(?=[^{_V}{_STRESS}]|$)", "w"),
    (f"(?<![{_STRESS}])i(?=[{_STRESS}]?[aeouɛɔAWY])", "j"), (f"(?<![{_STRESS}])u(?=[{_STRESS}]?[aeiɛɔoAI])", "w"),
]
TABLES = {code: [(re.compile(pattern), new) for pattern, new in table] for code, table in (("pt-BR", _PT), ("es-419", _ES))}
_KEPT = {"pt-BR": set("aɛeiɔouɐɪʊbdfjklmnpstvwxzɡɲɾrʃʎʒʤʧˈˌ" + NASAL), "es-419": set("aeioubdfjklmnpstwxɡɲɾrʃʝʧˈˌ")}


def _spelling(code: str, found: str, rest: str, before: str, word: str) -> str:
    """The symbol where two of ours have the sound of `found`: the spelling `word` says which one."""
    if found == "lj":  # "filho", "milhões", and "família", "Itália"
        return "lj" if word and "lh" not in word else "ʎ"
    if found in "ʊw":  # "tio", "meio", "núcleo" and "viu", "mil", "seu"
        return "ʊ" if before[-1:] in set("iueAI") and re.search("[iueíú]os?$", word) else "w"
    # Spanish: an n sounds as m before p, b, v and m ("un banco", "enviar")
    if not rest:
        return "n" if word.endswith("n") else "m"
    return "n" if re.search("n[vpbm]", word) else "m" if rest.lstrip(_STRESS)[:1] != "m" else ""


def _joined(code: str, word: str) -> str:
    """eSpeak NG joins the words of a Portuguese number ("kwaɾˈAŋtæisˈiŋkʊ"): with the spaces of the text ("quarenta e cinco")."""
    if code != "pt-BR" or len(re.findall("ˈ", word)) + word.endswith("ˌi") < 2:
        return word
    word = re.sub("(?<=[æy])i(?=[^aeiouɐæɛɔAIWYyʊɪˈˌ]{0,2}w?[ˈˌ])", " i ", word)
    return re.sub("(?<=[ʊæ][sz])ˌi$", " ˌi", word)


@dataclass(frozen=True)
class Step:
    """Some letters of Kokoro and our symbols for them. `lead`: the letters before them that went away (a stress)."""

    lead: int
    count: int
    new: str


def convert_word(word: str, code: str, spelled: str = "") -> list[Step] | None:
    """The steps of one word of the teacher. None: a sound with no symbol."""
    spelled = unicodedata.normalize("NFC", spelled.lower())
    out: list[Step] = []
    for n, part in enumerate(_joined(code, word).split(" ")):
        if n:
            out.append(Step(0, 0, " "))
        at, lead, main = 0, 0, part.rfind("ˈ")
        while at < len(part):
            count, new = 1, part[at]
            if new in _STRESS:
                new = "" if part == "ˌi" else "ˈ" if at == main else "ˌ" if new == "ˈ" or main < 0 else ""
            else:
                for pattern, sound in TABLES[code]:
                    if match := pattern.match(part, at):
                        count = match.end() - at
                        new = _spelling(code, match[0], part[match.end() :], part[:at], spelled) if sound is _SPELLED else sound
                        break
            at += count
            if new:
                out.append(Step(lead, count, new))
                lead = 0
            elif part[at - count] in _STRESS or not out:
                lead += count
            else:
                out[-1] = Step(out[-1].lead, out[-1].count + count, out[-1].new)
        if lead:
            return None
    return None if set(text(out)) - _KEPT[code] - {" "} else out


def convert(phonemes: str, code: str, words: list[str] | None = None) -> list[Step] | None:
    """The steps for all of `phonemes`, with its spaces and marks. `words`: the spelling of each word."""
    out, at = [], 0
    for n, match in enumerate(WORD.finditer(phonemes)):
        out += [Step(0, 1, c) for c in phonemes[at : match.start()]]
        found = convert_word(match[0], code, words[n] if words else "")
        if found is None:
            return None
        out += found
        at = match.end()
    return out + [Step(0, 1, c) for c in phonemes[at:]]


def text(steps: list[Step]) -> str:
    return "".join(step.new for step in steps)


def spread(steps: list[Step], frames: list[int]) -> list[int] | None:
    """The frames of each new symbol from the `frames` of each letter of Kokoro. The sum stays, and each symbol has one frame or
    more. A letter that went away gives its frames to its neighbour. A letter with two symbols gives half to each. None: not
    enough frames."""
    out, at = [], 0
    for step in steps:
        lead = sum(frames[at : at + step.lead])
        here = list(frames[at + step.lead : at + step.lead + step.count]) or [0]
        at += step.lead + step.count
        size = len(step.new)
        if len(here) >= size:
            share = here[: size - 1] + [sum(here[size - 1 :])]
        else:
            share, left = [], size
            for n, value in enumerate(here):
                parts = left // (len(here) - n)
                left -= parts
                share += [value // parts + (k < value % parts) for k in range(parts)]
        share[0] += lead
        out += share
    for n in range(len(out)):  # one frame at least, from the longer neighbour
        if out[n] < 1:
            sides = [k for k in (n - 1, n + 1) if 0 <= k < len(out) and out[k] > 1]
            if not sides:
                return None
            longest = max(sides, key=lambda k: out[k])
            out[longest] -= 1
            out[n] = 1
    return out


# --- from the G2P to the teacher --------------------------------------------------------------------------

_N = NASAL
_VOWEL = "aɛeiɔouɐɪʊ"
_BACK = {
    "pt-BR": [
        ("ɪ", "y"), (f"e{_N}j{_N}", "Aŋ"), (f"ɐ{_N}w{_N}", f"ɐ{_N}ʊ{_N}"), (f"ɐ{_N}j{_N}", f"ɐ{_N}y"), (f"o{_N}j{_N}", f"o{_N}j"), (f"u{_N}j{_N}", "uɪŋ"),
        (f"([ɐu]{_N})(?=[pb])", r"\1m"), (f"(u{_N})(?=[^mnɲ{_VOWEL}]|$)|(ɐ{_N})(?=[^mnɲyʊ{_VOWEL}])", r"\1\2ŋ"), (f"e{_N}(?=[pb])", "Am"), (f"e{_N}", "Aŋ"),
        (f"([io]){_N}(?=[pb])", r"\1m"), (f"o{_N}(?=j)", f"o{_N}"), (f"([io]){_N}(?!j)", r"\1ŋ"),
        ("ʎ", "lj"), (f"r(?=[^{_VOWEL}])", "ɾə"), ("(?<=[ptkbdɡfv])ɾ", "r"),
        ("ej", "A"), ("aj", "I"), ("aw", "W"), ("ɔj", "Y"), ("(?<=[oɛu])j", "ɪ"), ("(?<=[eiɛɔ])w(?!ˈ?[aeiouɛɔɐ])", "ʊ"),
        ("ɐ(?!\u0303)", "æ"),
    ],
    "es-419": [("ej", "A"), ("aj", "I"), ("aw", "W"), ("(?<=o)j", "ɪ"), ("(?<=e)w", "ʊ"), ("n(?=ˈ?[pb])", "m"), ("n(?=ˈ?[xɡ])", "ŋ"), ("(?<!m)ˈe(?=n[tdsk])", "ˈɛ"),
               ("(?<=[aeioujw])b(?!$)|(?<=[ɾsl])b", "β"), ("(?<=[aeioujwɾs])d(?!$)", "ð"), ("(?<=[aeioujwɾsl])ɡ(?!$)", "ɣ"), ("ʝ(?!ˈ?o$)(?<=[aeiou].)", "jj")],
}
_BACK = {code: [(re.compile(pattern), new) for pattern, new in table] for code, table in _BACK.items()}
_WHOLE = {"ky", "kˌomʊ", "dʊ", "nʊ", "ˌely"}  # words that do not change before a vowel
_SOFT = {"b": "β", "d": "ð", "ɡ": "ɣ"}


def _teacher_word(word: str, code: str, before: str, after: str) -> str:
    """`before`, `after`: the last and first sound of the next words, or empty at a pause."""
    main = word.find("ˈ") >= 0
    marks = word.count("ˌ")
    for pattern, new in _BACK[code]:
        word = pattern.sub(new, word)
    if main and marks:  # eSpeak NG gives a main stress to both parts of "normalmente"
        word = word.replace("ˌ", "ˈ")
    elif main:  # the rhythm: a second stress on the first syllable of a long word
        head, tail = word.split("ˈ", 1)
        early = [m.start() for m in re.finditer("[aeiouɐæɛɔAIWYy]", head)]
        end = len(re.findall("[aeiouɐæɛɔAIWYyʊ]", tail)) > 1
        if len(early) > 1 or early and end and code == "pt-BR":
            word = head[: early[0]] + "ˌ" + head[early[0] :] + "ˈ" + tail
    if code == "pt-BR" and after and after in _VOWEL:  # with no pause, before a vowel
        if word in _WHOLE:
            return word
        word = "u" if word == "ʊ" else re.sub("(?<=[^aeiouɐæɛɔAIWYyʊɪˈˌ])ʊ$", "w", re.sub("(?<=[^aeiouɐæɛɔAIWYyʊɪˈˌ])y$", "j", re.sub("r$", "ɾ", word)))
    if code == "es-419":
        if before and before != "n" and not (before == "l" and word[0] == "d"):
            word = _SOFT.get(word[0], word[0]) + word[1:]
        if word == "ˈun" and after:
            word = "ˈum" if after in "pb" else "ˈuŋ" if after in "ɡx" else word
    return word


def teacher(phonemes: str, code: str) -> str:
    """The text that Kokoro reads for `phonemes` of the G2P, as eSpeak NG writes it."""
    words = [*WORD.finditer(phonemes)]
    out, at = [], 0
    for n, match in enumerate(words):
        out.append(phonemes[at : match.start()])
        near = lambda k: k in range(len(words)) and phonemes[min(match.end(), words[k].end()) : max(match.start(), words[k].start())] == " "  # noqa: E731
        before = words[n - 1][0].replace(NASAL, "")[-1:] if near(n - 1) else ""
        after = words[n + 1][0].lstrip(_STRESS)[:1] if near(n + 1) else ""
        out.append(_teacher_word(match[0], code, before, after))
        at = match.end()
    return "".join(out) + phonemes[at:]
