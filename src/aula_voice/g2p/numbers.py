"""Numbers in digits with certain labels.

"She has twenty-three books" is "She has 23 books" with the same sounds. `find` gives the spans of the tokens of a
sentence that can be in digits. `in_words` is the other way: it spells out the numbers of a sentence, only when the
words around them give one British reading ("in 1984", "365 days", "5%"). `other` puts a different number of the
same kind in a sentence, because people mostly write small numbers.

A number with a point has one rule: the digits after the point are read one by one ("3.14", "Python 3.12"). A version
is different: each part is a whole number. It has two points or more ("0.48.0"), a "v" ("v1.12"), or the word
"version" or "release" before it. A time ("7.15 pm") and an amount of money are not certain.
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


# (one, more than one) for the units that stand after a number.
AFTER = {
    "KB": ("kilobyte", "kilobytes"), "kB": ("kilobyte", "kilobytes"), "MB": ("megabyte", "megabytes"),
    "GB": ("gigabyte", "gigabytes"), "TB": ("terabyte", "terabytes"), "Hz": ("hertz", "hertz"),
    "kHz": ("kilohertz", "kilohertz"), "MHz": ("megahertz", "megahertz"), "GHz": ("gigahertz", "gigahertz"),
    "ms": ("millisecond", "milliseconds"), "px": ("pixel", "pixels"), "dB": ("decibel", "decibels"),
    "V": ("volt", "volts"), "W": ("watt", "watts"), "mA": ("milliamp", "milliamps"), "mV": ("millivolt", "millivolts"),
    **{unit: (unit, unit) for unit in ("fps", "kbps", "Mbps", "Gbps", "dBFS", "LUFS")},  # read letter by letter
    "kg": ("kilogram", "kilograms"), "km": ("kilometre", "kilometres"), "cm": ("centimetre", "centimetres"),
    "mm": ("millimetre", "millimetres"), "ml": ("millilitre", "millilitres"), "kW": ("kilowatt", "kilowatts"),
}
_AFTER = re.compile(r"(?<![\w.,:/-])(\d[\d,]*(?:\.\d+)?) ?(" + "|".join(AFTER) + r")(?!\w)")
_VERSION = re.compile(r"(?<![\w.,:/£$€-])(v?)(\d{1,3}(?:\.\d{1,3}){0,2})(?![\w/:%-]|[.,]\d)")
_VERSION_WORDS = {"version", "versions", "release", "releases"}


def one_by_one(digits: str) -> str | None:
    """A number with a point in words: "3.14" is "three point one four"."""
    whole, _, rest = digits.partition(".")
    first = SPELLED.get(whole)
    return f"{first} point {' '.join(_UNITS[int(d)] for d in rest)}" if first and rest else None


def version(digits: str) -> str:
    """"0.48.0" is "zero point forty-eight point zero"."""
    return " point ".join("zero " * (len(part) > 1 and part[0] == "0") + SPELLED[str(int(part))] for part in digits.split("."))


def _versions(text: str) -> str:
    """The sentence with its versions in words."""
    def words(match: re.Match) -> str:
        before = _before(text, match.start())
        if match[1]:
            return "version " * (before not in _VERSION_WORDS) + version(match[2])
        return version(match[2]) if match[2].count(".") > 1 or before in _VERSION_WORDS else match[0]

    return _VERSION.sub(words, text)


def points(text: str) -> list[str]:
    """The words of each number with a point in `text` whose reading is certain: a label must have them."""
    versions = [version(m[2]) for m in _VERSION.finditer(text) if m[1] and "." in m[2] or m[2].count(".") > 1
                or "." in m[2] and _before(text, m.start()) in _VERSION_WORDS]
    decimals = [one_by_one(m[2]) for m in NUMBER.finditer(text) if "." in m[2] and not m[1] and _spelled(text, m)
                and _before(text, m.start()) not in _VERSION_WORDS]
    return versions + [words for words in decimals if words]


def _before(text: str, at: int) -> str:
    return re.search(r"([^\W\d_]*) ?$", text[:at]).group(1).lower()


def _units(text: str) -> str | None:
    """The sentence with the numbers that have a unit in words, or None when a number has no words here."""
    known = True

    def words(match: re.Match) -> str:
        nonlocal known
        number = one_by_one(match[1]) or SPELLED.get(match[1])
        known = known and number is not None
        one = match[1] == "1" or re.search(r"\b[Aa]n? $", text[: match.start()])  # "a 5 MB file"
        return f"{number} {AFTER[match[2]][0 if one else 1]}"

    out = _AFTER.sub(words, text)
    return out if known else None


def _spelled(text: str, match: re.Match) -> str | None:
    unit, digits, ending = match.groups()
    before = _before(text, match.start())
    after = re.match(r" ?([^\W\d_]*)", text[match.end() :]).group(1).lower()
    if text[match.end() :][:2].strip().isdigit():
        return None
    if ending and ending != "%":
        return SPELLED.get(digits + ending) if before in _OWNERS else None
    words = SPELLED.get(digits) or one_by_one(digits)
    if words is None:
        return None
    if ending or unit:
        if digits in ("1", "0") or unit and ("." in digits or after not in _NEXT):
            return None
        return f"{words} {'percent' if ending else _CURRENCY[unit]}"
    if re.fullmatch(r"\d{4}", digits):
        return words if _YEAR.fullmatch(digits) and before in _YEAR_BEFORE and after in _NEXT else None
    if "." in digits:
        rest = digits.partition(".")[2]
        clock = after in ("am", "pm", "a", "p") or before in ("at", "by", "until", "till", "from", "before", "after") and len(rest) == 2
        return None if clock else words
    plural = after.endswith("s") and len(after) > 3 and not after.endswith("ss") and after not in _NOT_PLURAL
    return words if plural and digits not in ("0", "1") else None


def in_words(text: str) -> str | None:
    """The sentence with its numbers in words, or None when one of them can be read in two ways."""
    text = _units(_versions(text))
    if text is None:
        return None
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
