"""What the teacher reads for a text: the words that the voice says, and not the written text.

aula gives numbers and signs as words to a voice ("30 %" is "treinta por ciento"), so the teacher gets these words too, and the
phonemes and the recording always have the same words.

In Spanish, the letters "z", "ce" and "ci" are written with "s" for the teacher. Our G2P has the accent of Latin America, where they are one
sound with "s". Ming says some of them as in Spain, by chance, and the voice would then learn a mix. In 75 test sentences, 25% of
these sounds had 4 dB less hiss, or more, than the median "s". It is 6% for the letter "s", and 8% for the same sentences written with "s".
"""

import re

from ..g2p.front import inputs

_OPEN = re.compile(r"([¿¡])\s+")
_ENDS = re.compile(r"[.!?…:][\"”)]*$")
_LETTERS = re.compile(r"[A-ZÁÉÍÓÚÑ]{2}")  # a word of capitals ("CI") is letters


def clean(text: str) -> str:
    """The text with no space after an opening mark: some corpora have "¿ no?"."""
    return _OPEN.sub(r"\1", text)


def _last_stress(word: str) -> str:
    """A word in "z" has its stress on the last vowel, and a word in "s" on the one before it: "feliz" is "felís"."""
    if not re.search(r"[zZ]$", word) or re.search(r"[áéíóú]", word) or len(re.findall(r"[aeiou]+", word, re.IGNORECASE)) < 2:
        return word
    at = [m.start() for m in re.finditer(r"[aeiou]", word)][-1]
    return word[:at] + word[at].translate(str.maketrans("aeiou", "áéíóú")) + word[at + 1 :]


def with_s(text: str) -> str:
    """Spanish `text` with the letters of its sounds in Latin America: "cerveza" is "servesa", and "escena" is "esena"."""

    def word(match: re.Match) -> str:
        w = match.group(0)
        if _LETTERS.search(w):
            return w
        w = re.sub(r"s?c(?=[eiéí])", "s", _last_stress(w))
        w = re.sub(r"C(?=[eiéí])", "S", w)
        return re.sub(r"(?<!z)z(?!z)", "s", re.sub(r"Z(?=\w)", "S", w))

    return re.sub(r"\w+", word, text)


def words(texts: list[str], language: str) -> list[str]:
    """Each text as aula gives it to the G2P, in one line."""
    return [" ".join(found) for found in inputs(texts, language)]


def said(texts: list[str], language: str) -> list[str]:
    """What the teacher reads. A text with no mark at its end gets a full stop: Ming does it for English only."""
    out = [text if _ENDS.search(text) else text + "." for text in words(texts, language)]
    return [with_s(text) for text in out] if language == "es" else out
