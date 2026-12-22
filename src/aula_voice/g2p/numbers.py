"""Numbers in digits with certain labels.

"She has twenty-three books" is "She has 23 books" with the same sounds. `find` gives the spans of the tokens of a
sentence that can be in digits. `in_words` is the other way: it spells out the numbers of a sentence, only when the
words around them give one British reading ("in 1984", "365 days", "5%"). `other` puts a different number of the
same kind in a sentence, because people mostly write small numbers.
"""

import random
import re

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
          "seventeen eighteen nineteen").split()
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10), strict=True))
_ORDINALS = {word: n for n, word in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth "
    "sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)} | {f"{tens[:-1]}ieth": n for tens, n in _TENS.items() if n > 20}
# "a second", "one", and "first" next to a noun are words more than numbers.
_NOT_ALONE = {"one", "zero", "first", "second", "third"}
UNITS = {"pounds": "£{}", "dollars": "${}", "euros": "€{}", "percent": "{}%"}


def _below_hundred() -> dict[tuple[str, ...], int]:
    out = {(word,): n for n, word in enumerate(_UNITS)}
    for tens, value in _TENS.items():
        out[(tens,)] = value
        out.update({(tens, "-", _UNITS[n]): value + n for n in range(1, 10)})
        out.update({(tens, _UNITS[n]): value + n for n in range(1, 10)})
    return out


def _table() -> dict[tuple[str, ...], str]:
    small = _below_hundred()
    out = {words: str(n) for words, n in small.items()}
    hundreds = {}
    for n in range(1, 10):
        hundreds[(_UNITS[n], "hundred")] = n * 100
        for words, rest in small.items():
            if rest:
                hundreds[(_UNITS[n], "hundred", "and", *words)] = n * 100 + rest
    out.update({words: str(n) for words, n in hundreds.items()})
    for words, n in {**small, **hundreds}.items():
        if n:
            out[(*words, "thousand")] = f"{n},000"
    # One spelling for the long ones: "twelve thousand three hundred and forty-five", "one thousand and five".
    def one_way(numbers: dict) -> dict:
        return {n: words for words, n in reversed(numbers.items()) if n}

    for n, words in one_way(small).items():
        out.update({(*words, "thousand", *rest): f"{n},{m}" for m, rest in one_way(hundreds).items()})
        out.update({(*words, "thousand", "and", *rest): f"{n},{m:03}" for m, rest in one_way(small).items()})
    # Decimals: the digits after the point are read one by one.
    for words, n in small.items():
        for a in range(10):
            out[(*words, "point", _UNITS[a])] = f"{n}.{a}"
            out.update({(*words, "point", _UNITS[a], _UNITS[b]): f"{n}.{a}{b}" for b in range(10)})
    # Years: "nineteen eighty-four", "nineteen hundred", "twenty nineteen", "two thousand and five".
    for century in (*range(11, 20), 20):
        first = (_UNITS[century],) if century < 20 else ("twenty",)
        for words, rest in small.items():
            if rest >= 10:
                out[(*first, *words)] = f"{century}{rest}"
        if century < 20:
            out[(*first, "hundred")] = f"{century}00"
            out.update({(*first, "oh", _UNITS[n]): f"{century}0{n}" for n in range(1, 10)})
    for words, rest in small.items():
        if 0 < rest < 100:
            out[("two", "thousand", "and", *words)] = f"20{rest:02}"
    for word, n in _ORDINALS.items():
        ending = {1: "st", 2: "nd", 3: "rd"}.get(n % 10 if n not in (11, 12, 13) else 0, "th")
        out[(word,)] = f"{n}{ending}"
        for tens, value in _TENS.items():
            if n < 10:
                out[(tens, "-", word)] = f"{value + n}{ending}"
    return out


TABLE = _table()
# The first way to write each one: "twenty-one" before "twenty one".
SPELLED: dict[str, str] = {}
for _words, _digits in TABLE.items():
    SPELLED.setdefault(_digits, " ".join(_words).replace(" - ", "-"))
SPELLED.update({f"20{n}": f"twenty {SPELLED[str(n)]}" for n in range(10, 100)})
_LONGEST = max(map(len, TABLE))
_STARTS = {words[0] for words in TABLE}
_MORE = re.compile("hundred|thousand|million|billion|trillion|half|quarter|point|and")


def find(words: list[str]) -> list[tuple[int, int, str]]:
    """(start, end, digits) for each number in `words` (lower case, "-" and marks are items too), the longest first.
    A number next to another number word that does not fit in it is left out."""
    out, at = [], 0
    while at < len(words):
        if words[at] in _STARTS:
            for size in range(min(_LONGEST, len(words) - at), 0, -1):
                digits = TABLE.get(tuple(words[at : at + size]))
                if digits is None:
                    continue
                end = at + size
                before, after = words[at - 1] if at else "", words[end] if end < len(words) else ""
                fits = after not in _STARTS and before not in _STARTS and before != "-" and after != "-"
                if after in ("point", "half", "quarter", "hundred", "thousand") or before in ("point", "hundred"):
                    fits = False
                if after == "and" and end + 1 < len(words) and words[end + 1] in _STARTS | {"a"}:
                    fits = False
                if fits and not (size == 1 and words[at] in _NOT_ALONE):
                    unit = UNITS.get(after) if not digits[-1].isalpha() else None
                    out.append((at, end + 1, unit.format(digits)) if unit else (at, end, digits))
                at = end - 1
                break
        at += 1
    return out


NUMBER = re.compile(r"(?<![\w.,:/£$€-])([£$€]?)(\d[\d,]*(?:\.\d+)?)(st|nd|rd|th|%)?(?![\w/:-]|[.,]\d)")
_CURRENCY = {"£": "pounds", "$": "dollars", "€": "euros"}
_YEAR = re.compile(r"1[1-9]\d\d|20[1-9]\d")
_YEAR_BEFORE = {"in", "since", "until", "before", "after", "by", "from", "during"}
# After a year or an amount, these start something else: the number is not a part of a longer name ("a $20 note").
_NEXT = {"", "and", "the", "he", "she", "it", "a", "an", "to", "when", "with", "by", "at", "as", "they", "i", "we", "was",
         "but", "after", "for", "that", "is", "in", "on", "from", "or", "were", "his", "her", "of", "if", "you"}
_OWNERS = {"the", "his", "her", "its", "my", "our", "your", "their"}
_NOT_PLURAL = {"is", "was", "has", "as", "this", "its", "us", "his", "plus", "times", "yes", "thus", "does", "minus", "less"}


def _spelled(text: str, match: re.Match) -> str | None:
    unit, digits, ending = match.groups()
    before = re.search(r"([^\W\d_]*) ?$", text[: match.start()]).group(1).lower()
    after = re.match(r" ?([^\W\d_]*)", text[match.end() :]).group(1).lower()
    if text[match.end() :][:2].strip().isdigit():
        return None
    if ending and ending != "%":
        return SPELLED.get(digits + ending) if before in _OWNERS else None
    words = SPELLED.get(digits)
    if words is None:
        return None
    if ending or unit:
        if digits in ("1", "0") or unit and ("." in digits or after not in _NEXT):
            return None
        return f"{words} {'percent' if ending else _CURRENCY[unit]}"
    if re.fullmatch(r"\d{4}", digits):
        return words if _YEAR.fullmatch(digits) and before in _YEAR_BEFORE and after in _NEXT else None
    plural = after.endswith("s") and len(after) > 3 and not after.endswith("ss") and after not in _NOT_PLURAL
    return words if plural and digits not in ("0", "1") else None


def in_words(text: str) -> str | None:
    """The sentence with its numbers in words, or None when one of them can be read in two ways."""
    out, at = "", 0
    for match in NUMBER.finditer(text):
        words = _spelled(text, match)
        if words is None:
            return None
        out += text[at : match.start()] + (words if text[: match.start()].strip('"“( ') else words.capitalize())
        at = match.end()
    out += text[at:]
    return None if re.search(r"\d", out) else out


def other(text: str, rng: random.Random) -> str | None:
    """The sentence, which has one number in digits, with another number of the same kind."""
    found = list(NUMBER.finditer(text))
    if len(found) != 1 or _spelled(text, found[0]) is None:
        return None
    unit, digits, ending = found[0].groups()
    if ending and ending != "%":
        n = rng.randint(1, 99)
        new = next(f"{n}{end}" for end in ("st", "nd", "rd", "th") if f"{n}{end}" in SPELLED)
    elif re.fullmatch(r"\d{4}", digits):
        new = str(rng.choice((rng.randint(1100, 1999), rng.randint(1900, 1999), rng.randint(2010, 2099))))
    else:
        kinds = [str(rng.randint(2, 99)), str(rng.randint(100, 999)), f"{rng.randint(1000, 99_999):,}"]
        if not unit:
            kinds.append(f"{rng.randint(0, 99)}.{rng.choice((rng.randint(0, 9), f'{rng.randint(0, 99):02}'))}")
        new = rng.choice(kinds) + (ending or "")
    return text[: found[0].start()] + unit + new + text[found[0].end() :]
