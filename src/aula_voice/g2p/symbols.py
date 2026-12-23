"""The symbols of the English (en-GB) G2P, and the way of a dictionary's IPA to them.

A phoneme string has one Unicode character for a consonant and one or two for a vowel. A nasal vowel is the
vowel and U+0303. `ˈ` and `ˌ` stand directly before the vowel of their syllable, as in aula's text code today,
because the sources do not agree on where a syllable starts. Spaces and punctuation are symbols too: each has a
duration in the voice.

The model does not read this file: its symbols are in its configuration, from the manifest of its data.
"""

import re
import unicodedata

NASAL = "\u0303"
VOWELS = "aæɑɒɔəɛɜeiɪuʊʌ"
CONSONANTS = "bdfhjklmnpstvwxzðŋɡɹʃʒθʤʧ"
STRESS = "ˈˌ"
PUNCTUATION = ";:,.!?—…\"()“”"
SOUNDS = STRESS + "ː" + NASAL + VOWELS + CONSONANTS

_COMMON = [("g", "ɡ"), ("ʦ", "ts"), ("ʣ", "dz"), ("ɫ", "l"), ("ˑ", ""), ("'", "ˈ"), ("ʼ", "")]
# Marks of narrow transcription that do not tell English words apart.
_MARKS = re.compile("[\u032a\u031d\u031e\u031f\u0320\u0324\u0325\u0329\u032f\u0306\u0308\u033a\u033b\u02b0\u02b7\u02b2]")
_SYLLABIC = [("l\u0329", "əl"), ("n\u0329", "ən"), ("m\u0329", "əm"), ("ɹ\u0329", "əɹ"), ("r\u0329", "əɹ")]
_ENGLISH = [
    ("r", "ɹ"), ("ʍ", "w"), ("hw", "w"), ("ɚː", "ɜːɹ"), ("ɚ", "əɹ"), ("ɝː", "ɜːɹ"), ("ɝ", "ɜːɹ"), ("əː", "ɜː"),
    ("ᵻ", "ɪ"), ("ɨ", "ɪ"), ("ʉ", "u"), ("ɐ", "ʌ"), ("ᵊ", "ə"), ("æː", "æ"), ("aː", "ɑː"),
    ("ɑɪ", "aɪ"), ("ʌɪ", "aɪ"), ("ai", "aɪ"), ("aj", "aɪ"), ("ɑj", "aɪ"), ("ej", "eɪ"), ("æʊ", "aʊ"), ("au", "aʊ"), ("ɔi", "ɔɪ"), ("ei", "eɪ"), ("ɛɪ", "eɪ"),
    ("eə", "ɛə"), ("ɛː", "ɛə"), ("eː", "ɛə"), ("oʊ", "əʊ"), ("oː", "ɔː"), ("ɪː", "ɪə"), ("ʊː", "ʊə"),
]


_VOWEL = f"(?:eɪ|aɪ|aʊ|ɔɪ|əʊ|ɪə|ɛə|ʊə|[iuɑɔɜ]ː|[æɒəɛɪiʊuʌ]|[{VOWELS}]{NASAL}ː?)"
_SHAPE = re.compile(f"(?:[{CONSONANTS}]*[{STRESS}]?{_VOWEL})+[{CONSONANTS}]*")


def well_formed(word: str) -> bool:
    """Consonants and whole vowels, each stress mark before a vowel, and one main stress at most."""
    return bool(_SHAPE.fullmatch(word)) and word.count("ˈ") < 2


def right_shape(ipa: str) -> bool:
    """Each word of `ipa` is well formed, and there is one or more."""
    words = re.findall(f"[{SOUNDS}]+", ipa)
    return bool(words) and all(map(well_formed, words))


def one_main_stress(ipa: str) -> str:
    """A word with one main stress, the last one: /ˌɪntjˈuːˈɪtɪv/ is /ˌɪntjˌuːˈɪtɪv/. Each word of `ipa` is on its own."""
    return re.sub(f"ˈ(?=[{SOUNDS}]*ˈ)", "ˌ", ipa)


# What a slot of the model can give: a space, a mark, a consonant, or a whole vowel with its stress. If a vowel was two
# symbols, two slots could disagree and give a half of two vowels ("ɜə").
_WHOLE = "eɪ aɪ aʊ ɔɪ əʊ ɪə ɛə ʊə iː uː ɑː ɔː ɜː æ ɒ ə ɛ ɪ i ʊ u ʌ".split() + [f"{v}{NASAL}{length}" for v in "æɑɒɔɛ" for length in ("", "ː")]
SYMBOLS = [*" ", *PUNCTUATION, *CONSONANTS, *(stress + vowel for stress in ("", *STRESS) for vowel in _WHOLE)]


def syllables(ipa: str) -> int:
    """The number of vowel groups that count as one syllable each (a diphthong and a long vowel are one)."""
    return len(re.findall("eɪ|aɪ|ɔɪ|aʊ|əʊ|ɪə|ɛə|ʊə|[" + VOWELS + "]", ipa))


def _english(ipa: str, british: bool) -> str | None:
    if not british and re.search("eː|[eɛ]ə(?=[mnŋ])|e[ɪi]ŋ", ipa):
        return None  # Another accent: "sale" with eː, or the raised American TRAP of "camp"
    for old, new in _ENGLISH:
        ipa = ipa.replace(old, new)
    ipa = re.sub("ɜ(?!ː)", "ɜː", ipa)
    coda = "(?!ɹ(?![" + VOWELS + "ˈˌ]))"
    if not british and re.search(f"ɑ(?![ː\u0303]){coda}|ɔ(?![ːɪ\u0303]){coda}", ipa):
        # LOT, CLOTH, THOUGHT and PALM are one or two American vowels: the British one is not known.
        return None
    # An r that no vowel follows is silent, and it makes the vowel before it long.
    silent = "ɹ(?!ː?[ˈˌ]?[" + VOWELS + "])"
    for vowel, new in (("[ɔo]ː?", "ɔː"), ("ɑː?", "ɑː"), ("ɜː", "ɜː"), ("(?:ɪə?|iː?)", "ɪə"), ("ɛə?", "ɛə"),
                       ("(?:ʊə?|uː?)", "ʊə")):
        ipa = re.sub(vowel + silent, new, ipa)
    ipa = re.sub(silent, "", ipa)
    ipa = re.sub("ɑ(?![ː\u0303])", "ɑː", ipa)
    ipa = re.sub("ɔ(?![ːɪ\u0303])", "ɔː", ipa)
    ipa = re.sub("a(?![ɪʊ])", "æ", ipa)
    ipa = re.sub("e(?!ɪ)", "ɛ", ipa)
    ipa = re.sub("(ˈ[^" + VOWELS + "]*)([iu])(?!ː)", r"\1\2ː", ipa)
    return None if "o" in ipa else ipa


def place_stress(ipa: str) -> str:
    """Each stress mark directly before the next vowel."""
    return re.sub("([ˈˌ])([^" + VOWELS + "ˈˌ]+)", r"\2\1", ipa)


def _weak(ipa: str) -> str:
    """One way to write each weak syllable. Dictionary editors use two or more."""
    # Two ways to write the same weak vowel: the end of "city", and the end of "area".
    if syllables(ipa) > 1:
        ipa = re.sub("(?<![aeɔˈˌ])ɪ$", "i", ipa)
    ipa = re.sub("(?<![ˈˌaeɔ])ɪə(?=[^ɹ]|$)", "iə", ipa)
    ipa = re.sub("(?<![ˈˌaə])(?:ʊə|uːə)(?=[^ɹ]|$)", "uə", ipa)
    ipa = re.sub("(?<![ˈˌ])uː(?=[ɪeæ])", "u", ipa)
    # The unstressed end of "teacher", the "tu" of "actual" and the "tr" of "trouble" have one spelling here.
    ipa = re.sub("(?<![ˈˌ])ɜː$", "ə", ipa) if syllables(ipa) > 1 else ipa
    ipa = re.sub("tj(?=[uʊ])", "ʧ", re.sub("dj(?=[uʊ])", "ʤ", ipa))
    ipa = ipa.replace("ʧɹ", "tɹ").replace("ʤɹ", "dɹ").replace("nʒ", "nʤ").replace("əən", "ən").replace("əəl", "əl")
    return ipa


def normalize_ipa(ipa: str, british: bool = True) -> str | None:
    """A transcription (`/…/`, or a narrow `[…]`) of one English word in the symbols of the G2P, or None: an
    affix, more than one word, a sound that is not in the British set, or no stress mark on a word of two or
    more syllables. `british` is False for an entry with no accent label."""
    if not (len(ipa) > 2 and ipa[0] + ipa[-1] in ("//", "[]")):
        return None
    ipa = unicodedata.normalize("NFD", ipa[1:-1].strip())
    if re.search(r"[\s~,/|…-]", ipa):
        return None
    # The stop that some speakers add in "sin(t)ce", and the vowel that some add in "rai(ə)l".
    ipa = re.sub(r"(?<=n)\(t\)(?=s)|(?<=m)\(p\)(?=[θsf])|(?<=ŋ)\(k\)(?=θ)|(?<=[ɪʊː])\(ə\)(?=[lɫ])", "", ipa)
    ipa = re.sub("[()\u200d\u2060]", "", ipa)  # Another optional sound is kept: the narrator reads with care.
    ipa = re.sub("t[\u0361\u035c]?ʃ", "ʧ", ipa)
    ipa = re.sub("d[\u0361\u035c]?ʒ", "ʤ", ipa)
    ipa = ipa.replace("iə", "ɪə")  # NEAR; the `i.ə` of "area" is two syllables and stays
    ipa = re.sub("[\u0361\u035c.‿]", "", ipa)
    for old, new in _COMMON + _SYLLABIC:
        ipa = ipa.replace(old, new)
    ipa = _english(_MARKS.sub("", ipa), british)
    if not ipa or not set(ipa) <= set(SOUNDS):
        return None
    count = syllables(ipa)
    if "ˈ" not in ipa:
        # ə and a short i never have the stress, so in a word of two syllables it is on the other one.
        if not set(ipa) & set(VOWELS) - {"ə"}:
            return None
        if count == 2 and re.fullmatch("[^" + VOWELS + "]*ə[^ə]*", ipa):
            ipa = re.sub("(?<=ə)", "ˈ", ipa, count=1)
        elif count > 2 or count == 2 and not re.fullmatch(".*(?:ə|i(?!ː))[^" + VOWELS + "ː]*", ipa):
            return None
        else:
            ipa = "ˈ" + ipa
        ipa = ipa.replace("ˌ", "")
    ipa = _weak(place_stress(ipa))
    return ipa if count and ipa[-1] not in STRESS else None
