"""A Portuguese or Spanish sentence with its numbers, units, signs and abbreviations in words.

`spoken(text, module, genders)` gives the words, or None when the text does not say how to read a part of it. The rules are
those of aula's text code for the two languages: a point is for thousands ("1.024") or is read ("Python 3.12"), a comma is
for decimals, a date starts with the day. The tables of words are in portuguese.py and spanish.py.
"""

import math
import random
import re

_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
_LETTERS = {"CI", "CC", "CV", "LC", "XL"}  # more often an abbreviation than a number
_NUMBER = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\d.])|\d+(?:[.,]\d+)*"


def _pattern(module) -> re.Pattern:
    units = "|".join(map(re.escape, sorted(module.UNITS, key=len, reverse=True)))
    money = "|".join(map(re.escape, sorted(module.MONEY, key=len, reverse=True)))
    short = "|".join(re.escape(s).replace(r"\ ", r"\s?") + (r"(?!\w)" if s[-1].isalpha() else "") for s in sorted(module.SHORT, key=len, reverse=True))
    scales = "|".join(["mil", *(w for pair in module.SCALES for w in pair.split())])
    months = "|".join(module.MONTHS)
    return re.compile(rf"""
        (?P<address>(?<![\w@.])(?:https?://)?[\w.+-]*\w(?:@[\w-]+)?(?:\.[a-z][\w-]*)+(?:/[\w./-]*\w|/)?(?!\w))
      | (?P<short>(?<!\w)(?:{short}){"|" + module.NUMBER_SIGN if module.NUMBER_SIGN else ""})
      | (?P<date>(?<![\d/])(?:\d{{1,2}}/\d{{1,2}}/\d{{4}}|\d{{4}}-\d\d-\d\d)(?![\d/]))
      | (?P<day>(?<![\d.,])1(?=\ {module.TERMS['of']}\ (?:{months})\b))
      | (?P<time>(?<![\d:])(?:[01]?\d|2[0-4]):[0-5]\d(?![\d:])(?:\ ?(?:h|hs)\b)?|(?<![\d.,])(?:[01]?\d|2[0-4])\ ?h(?:[0-5]\d)?(?!\w))
      | (?P<money>(?P<sign>{money})\ ?(?P<sum>{_NUMBER})(?:\ (?P<scale>{scales})\b)?)
      | (?P<fraction>(?<![\d/.,])(?:1/2|[12]/3|[13]/4|[1-4]/5|[15]/6|[1357]/8|[1379]/10)(?![\d/]))
      | (?P<ordinal>(?<![\w.,])(?P<place>\d{{1,3}})(?P<gender>\.?(?:[ºª°](?!C|F){"|er(?!" + chr(92) + "w)" if module.CODE == "es-419" else ""})))
      | (?P<phone>(?<![\w-])(?:\d{{4,5}}-\d{{4}}|\d{{3}}-\d{{4}})(?![\w-]))
      | (?P<version>(?<!\w)v\ ?\d+(?:\.\d+)*(?!\w)|(?<![\w.,])(?!\d{{1,3}}(?:\.\d{{3}})+(?![\d.]))\d+(?:\.\d+){{2,}}(?!\w))
      | (?P<range>(?<![\w.,-])\d+(?:,\d+)?[-–]\d+(?:,\d+)?(?=\ ?%)?(?![\w-]))
      | (?P<amount>(?<![\w.,])(?P<minus>[-−](?=\d))?(?P<value>{_NUMBER})\ ?(?P<unit>{units})(?![\w/]))
      | (?P<plain>(?<![\w.,])[-−]?(?:{_NUMBER})(?:p\b|(?!\w)|(?=x\d)))
      | (?P<mixed>(?<![\w.])(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z\d]{{2,7}}(?!\w)|(?<![\w.])[a-z]{{1,4}}\d+(?!\w))
      | (?P<roman>(?<=\w\ )[IVXLC]+(?![\w'.]))
      | (?P<power>[²³])
      | (?P<sign2>->|[+=×÷&<>≤≥≠→]|(?<=\d)x(?=\d)|(?<=\d\ )x(?=\ \d))
      | (?P<bad>[\d#$€£%@*/\\_|~^°ºª§{{}}\[\]])""", re.VERBOSE)


_PATTERNS: dict[str, re.Pattern] = {}


def number(text: str, module, gender: str) -> str:
    """The words of a number with points and commas."""
    out = []
    if text[0] in "-−":
        out.append(module.TERMS["minus"])
        text = text[1:]
    if text.count(",") > 1:  # a list with no spaces
        return " ".join([*out, f" {module.TERMS['comma']} ".join(number(part, module, "") for part in text.split(","))])
    whole, comma, rest = text.partition(",")
    masculine = "" if comma and gender == "m" and module.CODE.startswith("es") else gender

    def one(digits: str, gender: str) -> str:
        if len(digits) > 1 and digits[0] == "0" or len(digits) > 15:
            return " ".join(module.cardinal(int(d)) for d in digits)
        return module.cardinal(int(digits), gender) if gender else module.cardinal(int(digits))

    if re.fullmatch(r"\d{1,3}(\.\d{3})+", whole):
        whole = whole.replace(".", "")
    out.append(f" {module.TERMS['point']} ".join(one(part, masculine if "." not in whole else "") for part in whole.split(".")))
    if comma:
        zeros = len(rest) - len(rest.lstrip("0"))
        out.append(module.TERMS["comma"])
        if len(rest) > 3 or zeros == len(rest):
            out += [module.cardinal(int(d)) for d in rest]
        else:
            out += [module.cardinal(0)] * zeros + [module.cardinal(int(rest))]
    return " ".join(out)


def needs_gender(text: str, module) -> bool:
    """The words of the number are not the same before a masculine and a feminine noun."""
    return number(text, module, "m") != number(text, module, "f")


def ordinal(n: int, feminine: bool, module) -> str | None:
    if n >= 100:
        return module.HUNDREDTH[:-1] + "a" * feminine + "o" * (not feminine) if n == 100 else None
    words = [module.ORDINALS[1][n // 10]] * (n >= 10) + [module.ORDINALS[0][n % 10]] * (n % 10 > 0)
    return " ".join(w[:-1] + "a" if feminine else w for w in words)


def ordinals_in_digits(text: str, module, rng: random.Random) -> str:
    """`text` with an ordinal, a fraction or a "one" in digits ("a 2ª etapa", "1/3 do total", "1 mesa"), as `in_digits`: the
    caller must check that `spoken` reads it back."""
    table = _ORDINALS.get(module.CODE) or _ORDINALS.setdefault(module.CODE, _places(module))
    words = "|".join(sorted(table, key=len, reverse=True))
    text = re.sub(rf"\b(?:{words})\b(?= [^\W\d_]|[.,?!])", lambda m: table[m[0]], text, count=1)
    ones = "|".join({module.cardinal(1, "m"), module.cardinal(1, "f")})
    return re.sub(rf"(?<!-)\b(?:{ones})\b(?= [^\W\d_])", "1", text, count=1) if rng.random() < 0.03 else text


_ORDINALS: dict[str, dict[str, str]] = {}


def _places(module) -> dict[str, str]:
    out = {}
    for n in range(1, 101):
        for feminine in (False, True):
            words = ordinal(n, feminine, module)
            out[words] = f"{n}{'ª' if feminine else 'º'}"
            if module.CODE == "es-419" and words.endswith(("primero", "tercero")):
                out[words[:-1]] = f"{n}º"
    for below, name in module.PARTS.items():
        for above in (n for n in range(1, below) if math.gcd(n, below) == 1):
            out[f"{module.cardinal(above, 'm')} {name}{'s' * (above > 1)}"] = f"{above}/{below}"
    return out


def roman(text: str) -> int | None:
    values = [_ROMAN[c] for c in text]
    total = sum(-v if n + 1 < len(values) and v < values[n + 1] else v for n, v in enumerate(values))
    digits, rest = "", total
    for value, letters in ((100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while rest >= value:
            digits, rest = digits + letters, rest - value
    return total if digits == text else None


def _scales(module) -> set[str]:
    return {"mil", *(word for pair in module.SCALES for word in pair.split())}


def _gender(text: str, start: int, end: int, genders: dict[str, str], module) -> str | None:
    """The gender of the noun that a number at `text[start:end]` counts, "" with no noun, or None when it is not sure."""
    after = re.match(r" ([^\W\d_]+)(?: ([^\W\d_]+))?", text[end:])
    if after is None:
        return ""
    many = re.fullmatch(r"[-−]?\d[\d.,–-]*", text[start:end]) and not re.fullmatch("[01](,.*)?", text[start:end])
    for word in filter(None, after.groups()):
        small = word.lower()
        if small in module.NOT_COUNTED or many and small[-1] != "s" and small not in _scales(module):  # "443 es", "2021 no": the noun is a plural
            return ""
        if (gender := genders.get(small)) is not None:
            return gender
    return None


def spoken(text: str, module, genders: dict[str, str]) -> str | None:
    """`genders` has "m" or "f" for each noun, and "" for the words that start no noun phrase ("de", "é")."""
    terms, out, at = module.TERMS, [], 0
    pattern = _PATTERNS.setdefault(module.CODE, _pattern(module))
    for match in pattern.finditer(text):
        kind = next(name for name in ("address", "short", "date", "day", "time", "money", "fraction", "ordinal", "phone", "version", "range", "amount", "plain",
                                      "mixed", "roman", "power", "sign2", "bad") if match[name] is not None)
        raw, start, end = match[0], match.start(), match.end()
        said: str | None
        gender = _gender(text, start, end, genders, module)
        if kind == "address":
            said = address(raw, module)
        elif kind == "short":
            key = next((k for k in module.SHORT if k.replace(" ", "") == re.sub(r"\s", "", raw)), raw)
            said = module.SHORT.get(key) or module.TERMS["number"]
            if raw[-1] == "." and not text[end:].strip(" \"”)"):  # the point ends the sentence too
                said += "."
            elif raw == "etc" and text[end : end + 1] == "." and text[end + 1 :].strip():
                end += 0 if re.match(r"\. +[A-ZÁÉÍÓÚÂÊÔ¿¡]", text[end:]) else 1
        elif kind == "date":
            parts = raw.split("/") if "/" in raw else raw.split("-")[::-1]
            day, month, year = map(int, parts)
            said = None if not (1 <= day <= 31 and 1 <= month <= 12) else (
                f"{terms['first'] if day == 1 else module.cardinal(day)} {terms['of']} {module.MONTHS[month - 1]} {terms['of']} {module.cardinal(year)}")
        elif kind == "day":
            said = terms["first"]
        elif kind == "time":
            hour, minute = (re.findall(r"\d+", raw) + ["0"])[:2]
            named = re.match(rf" (?:{terms['hour']}|{terms['hours']})\b", text[end:])
            said = module.cardinal(int(hour), "f")
            if int(minute):
                said += f" {terms['and']} {module.cardinal(int(minute))}"
            elif not named and not re.match(r" ?(?:[ap]\. ?m\.|[ap]m\b)", text[end:]):
                said += " " + terms["hour" if int(hour) == 1 else "hours"]
        elif kind == "money":
            one, more, cent, cents = module.MONEY[match["sign"]]
            value = match["sum"]
            whole, comma, rest = value.partition(",")
            noun = "f" if more in module.FEMININE else "m"
            if match["scale"]:
                said = f"{number(value, module, 'm')} {match['scale']} {terms['of'] + ' ' if match['scale'] != 'mil' else ''}{more}"
            elif comma and len(rest) == 2:
                small = int(rest)
                said = f"{number(whole, module, noun)} {one if whole == '1' else more}"
                if small:
                    coins = f"{module.cardinal(small, 'm')} {cent if small == 1 else cents}"
                    said = coins if whole == "0" else f"{said} {terms['cents']} {coins}"
            else:
                of = terms["of"] + " " if re.search("(ão|ões|ón|ones)$", number(value, module, noun)) else ""
                said = f"{number(value, module, noun)} {of}{one if value == '1' else more}"
        elif kind == "fraction":
            above, below = map(int, raw.split("/"))
            said = module.HALF_WORD if raw == "1/2" else f"{module.cardinal(above, 'm')} {module.PARTS[below]}{'s' if above > 1 else ''}"
            if raw == "1/2" and re.match(r" [^\W\d_]", text[end:]) and gender != "":  # "meia xícara", "meio litro"
                said = gender and said.split()[-1][:-1] + ("a" if gender == "f" else "o")
        elif kind == "ordinal":
            n = int(match["place"])
            said = ordinal(n, "ª" in match["gender"], module) if n else None
            if said and match["gender"] == ".°":
                said = None
            elif said and module.CODE == "es-419" and said.endswith(("primero", "tercero")) and (gender != "" or "er" in match["gender"]):
                said = said[:-1] if gender == "m" or "er" in match["gender"] else None  # "el primer piso"
        elif kind == "phone":
            left, right = raw.split("-")
            years = all(len(p) == 4 and 1000 <= int(p) < 2100 for p in (left, right))
            said = f"{module.cardinal(int(left))} {terms['to']} {module.cardinal(int(right))}" if years else \
                " ".join(module.cardinal(int(d)) for d in left + right)
        elif kind == "version":
            digits = raw.lstrip("v ")
            said = ("V " if raw[0] == "v" else "") + f" {terms['point']} ".join(number(p, module, "") for p in digits.split("."))
        elif kind == "range":
            left, right = re.split("[-–]", raw)
            said = None if gender is None and needs_gender(right, module) else \
                f"{number(left, module, gender or '')} {terms['to']} {number(right, module, gender or '')}"
        elif kind == "amount":
            one, more = module.UNITS[match["unit"]].split("|")
            value = (match["minus"] or "") + match["value"]
            noun = "f" if more in module.FEMININE else "" if match["unit"] == "%" else "m"
            if match["unit"] in ("s", "m", "g", "l", "h", "V", "W", "x", "L") and "\n" in raw:
                said = None
            else:
                said = f"{number(value, module, noun)} {one if match['value'] == '1' or match['value'].startswith('0,') else more}"
        elif kind == "plain":
            raw, letter = raw.removesuffix("p"), " P" * raw.endswith("p")  # "1080p"
            said = None if gender is None and needs_gender(raw, module) else number(raw, module, gender or "") + letter
            if said and gender and re.search("(ão|ões|ón|ones)$", said):  # "dois milhões de linhas"
                said += " " + terms["of"]
        elif kind == "mixed":
            parts = re.findall(r"[A-Za-z]+|\d+", raw)
            said = None if re.search("[aeiou]", raw) else " ".join(" ".join(p.upper()) if p.isalpha() else number(p, module, "") for p in parts)
        elif kind == "roman":
            before = re.search(r"([^\W\d_]+) $", text[:start])
            value = roman(raw)
            word = before[1] if before else ""
            if raw in _LETTERS or len(word) == 2 and word.lower() != terms["century"]:  # "O CI"
                continue
            if len(raw) == 1 and (re.search(r"(?<!\w)[A-ZÑ] $", text[:start]) or re.match(r" [A-ZÑ](?!\w)", text[end:])):  # "W A V E"
                continue
            if word.lower().rstrip("s") == terms["century"] and value:
                said = ordinal(value, False, module) if value <= 10 else module.cardinal(value)
            elif value and word.istitle() and (len(raw) > 1 or raw in "VX") and start:
                said = ordinal(value, False, module) if value <= 10 else module.cardinal(value)
            elif value and len(raw) > 1:  # "capítulo IV"
                said = module.cardinal(value)
            elif len(raw) == 1:
                continue
            else:
                said = None
        elif kind == "power":
            said = " " + module.POWERS[raw]
        elif kind == "sign2":
            said = module.SYMBOLS.get(raw) or f" {module.SYMBOLS['×']} "
        else:
            return None
        if said is None:
            return None
        out += [text[at:start], said]
        at = end
    return re.sub("  +", " ", "".join([*out, text[at:]]))


ENDINGS = """ts js tsx jsx mjs md css rs yml txt png svg pdf exe sh csv tsv toml yaml py mp3 mp4 jpg gif wav zip html json env example local log lock bin br io ai uk eu ar mx co us""".split()
SPELLED = set("ts js tsx jsx mjs md css rs yml txt png svg pdf csv tsv py mp3 mp4 jpg wav html br io ai uk eu ar mx us sh www".split())


def address(text: str, module) -> str | None:
    """A file name, a web address or a library with a point in its name ("Node.js"), in words."""
    text = re.sub("^https?://", "", text)
    if "." not in text or re.search(r"\.\.|\d\.\d", text):
        return None
    last = re.split(r"[./]", text.split("/")[0])[-1]
    if last not in {*ENDINGS, "com", "org", "net", "dev", "app", "gov", "edu", "www"}:
        return None
    said = []
    for part in re.findall(r"[^\W\d_]+|\d+|[.@/+_-]", text):
        if part == ".":
            said.append(module.TERMS["point"])
        elif part == "@":
            said.append(module.TERMS["at"])
        elif part == "/":
            said.append(module.TERMS["slash"])
        elif part.isdigit():
            said.append(module.cardinal(int(part)))
        elif part.isalpha():
            said.append(" ".join(part.upper()) if part.lower() in SPELLED else part)
    return " ".join(said)


def _inverse(module) -> dict[str, str]:
    """The digits of each number in words, up to 9999, and of round thousands."""
    out: dict[str, str] = {}
    for n in [*range(10_000), *range(10_000, 1_000_000, 1000)]:
        for gender in ("m", "f", ""):
            out.setdefault(module.cardinal(n, gender), str(n))
    return out


_INVERSE: dict[str, dict[str, str]] = {}


def in_digits(text: str, module, rng: random.Random) -> str:
    """`text` with its numbers in digits, and some of its units and titles in their short form ("5 km", "Dr."). The caller must
    check that `spoken` reads it back: "uma" can be a number or an article."""
    inverse = _INVERSE.get(module.CODE) or _INVERSE.setdefault(module.CODE, _inverse(module))
    parts = re.split(r"([^\W\d_]+)", text)  # the words are at the odd places
    out, at = [parts[0]], 1
    while at < len(parts):
        for size in range(min(9, (len(parts) - at) // 2), 0, -1):
            said = "".join(parts[at : at + 2 * size - 1]).lower()
            value = inverse.get(said)
            if value is not None and int(value) > (12 if rng.random() < 0.1 else 1):
                out.append(f"{int(value):,}".replace(",", ".") if len(value) > 4 or len(value) == 4 and value[0] not in "12" and rng.random() < 0.5 else value)
                break
        else:
            size = 1
            out.append(parts[at])
        out.append(parts[at + 2 * size - 1])
        at += 2 * size
    text = "".join(out)
    for unit, names in module.UNITS.items():
        if rng.random() < 0.7:
            text = re.sub(rf"(?<=\d) {names.split('|')[1]}\b", ("" if unit in "%°" else " ") + unit, text)
    for sign, (_, more, *_) in module.MONEY.items():
        if rng.random() < 0.7:
            text = re.sub(rf"(?<![\d.,])([\d.]+) (?:de )?{more}\b", rf"{sign} \1" if sign == "R$" else rf"{sign}\1", text)
    for short, full in module.SHORT.items():
        if short[0].isupper() == (full != full.lower()) or short[0].islower() or rng.random() < 0.5:
            text = re.sub(rf"\b{full}\b(?= {'[A-Z]' if short[0].isupper() else ''})", short, text, count=1)
    return text


def other(text: str, rng: random.Random) -> str:
    """`text` with other values in its numbers, of the same length and form. 1 stays: the noun after it is singular."""
    def change(match: re.Match) -> str:
        digits = match[0]
        if digits in ("0", "1") or digits[0] == "0":
            return digits
        if len(digits) == 1:
            return str(rng.randint(2, 9))
        if len(digits) == 4 and digits[:2] in ("18", "19", "20"):
            return str(rng.randint(1700, 2060))
        return str(rng.randint(10 ** (len(digits) - 1), 10 ** len(digits) - 1))

    return re.sub(r"\d+", change, text)
