"""The rules of Latin American Spanish (es-419): its symbols, and the sounds of a word from its spelling.

The spelling gives all sounds of a Spanish word. Only an x has more than one sound ("examen", "México"). dictionary.py
takes the one that Wiktionary has.

c before e and i, and z, are /s/. ll and y are /ʝ/. b and v, d and g have one symbol each: that they are soft between
vowels follows from the sounds next to them, so the voice does it. The same is true for the n of "tengo".
"""

import functools
import itertools
import re
import unicodedata

CODE = "es-419"
VOWELS = [*"aeiou"]
MARKS = ";:,.!?—…\"()“”¿¡"
CONSONANTS = [*"bdfjklmnpstwxɡɲɾrʃʝʧ"]
_LETTER_VOWELS = "aeiouáéíóú"
_ACUTE = dict(zip("áéíóú", "aeiou", strict=True))

_FRONT = "(?=[eiéíy])"
_ANY = "(?=[aeiouáéíóú])"
# Letters to sounds, the first match wins. I and U are an i or a u that has no accent; the diphthongs come later.
_UNITS = [
    ("ch", "ʧ"), ("(?<=^de)sh", "s"), ("sh", "ʃ"), ("ll" + _ANY, "ʝ"), ("ll", "l"), ("rr", "r"), ("qu" + _FRONT, "k"), ("qu", "kw"), ("gu" + _FRONT, "ɡ"), ("gü", "ɡw"),
    ("[gj]" + _FRONT, "x"), ("j", "x"), ("cc" + _FRONT, "ks"), ("xc" + _FRONT, "ks"), ("sc" + _FRONT, "s"), ("c" + _FRONT, "s"), ("cc?|ck|k|q", "k"), ("gg?", "ɡ"),
    ("(?:^|(?<=[aeiouáéíóú]))hi(?=[eé])", "ʝ"), ("(?:^|(?<=[aeiouáéíóú]))hu" + _ANY, "w"), ("h", ""), ("ph|ff?", "f"), ("zz", "ts"), ("ss?|z", "s"), ("ñ", "ɲ"),
    ("v|bb?", "b"), ("w", "w"), ("^x", "s|x"), ("x", "ks|x|ʃ|s"), ("y" + _ANY, "ʝ"), ("y", "I"), ("^r|(?<=[nls])r", "r"), ("r", "ɾ"),
    ("^p(?=[st])", ""), ("pp?", "p"), ("tt?", "t"), ("dd?", "d"), ("ll?", "l"), ("mm?", "m"), ("nn?", "n"), ("i", "I"), ("u", "U"),
]
_UNIT = re.compile("|".join(f"({pattern})" for pattern, _ in _UNITS) + f"|([{_LETTER_VOWELS}])")


def _letters(word: str) -> list[list[str]]:
    """The units of a word, for each way to read its x."""
    parts, at = [], 0
    while at < len(word):
        match = _UNIT.match(word, at)
        if match is None:
            return []
        parts.append([list(sound) for sound in _UNITS[match.lastindex - 1][1].split("|")] if match.lastindex <= len(_UNITS) else [[match[0]]])
        at = match.end()
    return [[unit for part in choice for unit in part] for choice in itertools.product(*parts)]


def _sound(word: str, units: list[str]) -> str | None:
    units = list(units)
    strong = set("aeoáéíóú")
    for n, unit in enumerate(units):  # a weak vowel next to another vowel is a glide
        if unit not in ("I", "U"):
            continue
        glide = "j" if unit == "I" else "w"
        after = units[n + 1] if n + 1 < len(units) else ""
        before = units[n - 1] if n else ""
        if after in strong or after in ("I", "U") and after != unit and not (after == "I" and n + 2 == len(units) and word[-1] == "y"):
            units[n] = glide
        elif before in strong or before in ("i", "u") and n + 1 == len(units) and word[-1] == "y":
            units[n] = glide
        else:
            units[n] = unit.lower()
    nuclei = [n for n, unit in enumerate(units) if unit in _LETTER_VOWELS]
    if not nuclei:
        return None
    accents = [n for n in nuclei if units[n] in _ACUTE]
    stress = accents[0] if accents else nuclei[-2] if len(nuclei) > 1 and word[-1] in "aeiouns" else nuclei[-1]
    return "".join("ˈ" * (n == stress) + _ACUTE.get(unit, unit) for n, unit in enumerate(units))


@functools.lru_cache(maxsize=1_000_000)
def read(word: str) -> list[str]:
    """The possible pronunciations of a word from its spelling, the most usual first, or none for a spelling that is not
    Spanish."""
    word = unicodedata.normalize("NFC", word.lower())
    return list(dict.fromkeys(sounds for units in _letters(word) if (sounds := _sound(word, units))))


def normalize_ipa(ipa: str) -> str | None:
    """A transcription (`/…/`) of Wiktionary in the symbols of the G2P, or None: also for the accent of Spain (/θ/, /ʎ/) and
    of the River Plate (/ʒ/)."""
    if len(ipa) < 3 or ipa[0] + ipa[-1] != "//":
        return None
    ipa = unicodedata.normalize("NFD", ipa[1:-1])
    if re.search(r"[\s~,/|…θʎʒ-]", ipa.strip()):
        return None
    for old, new in (("t\u0361ʃ", "ʧ"), ("(", ""), (")", ""), ("g", "ɡ"), ("'", "ˈ"), ("\u032f", ""), ("\u031d", ""), ("ŋ", "n"), ("v", "b"), ("h", "x"),
                     (".", ""), ("ˌ", ""), ("ɡs", "ks"), ("i\u032f", "j")):
        ipa = ipa.replace(old, new)
    ipa = re.sub("ˈ([^aeiou]+)", r"\1ˈ", ipa)
    ipa = re.sub("(?<=[aeo])i(?!ˈ)", "j", re.sub("(?<=[aeo])u(?!ˈ)", "w", ipa))
    if "ˈ" not in ipa:
        if len(re.findall("[aeiou]", ipa)) != 1:
            return None
        ipa = re.sub("([aeiou])", r"ˈ\1", ipa)
    return ipa if set(ipa) <= {*VOWELS, *CONSONANTS, "ˈ"} else None


def inflect(word: str, lemma: str, sounds: str, pos: str, tags: set[str]) -> str | None:
    """The pronunciation of a form of `lemma`, which has the pronunciation `sounds`."""
    options = read(word)
    return next((o for o in options if ("x" in sounds) == ("x" in o) or "x" not in word), options[0] if options else None)


def key(ipa: str) -> str:
    """`ipa` with one letter for the sounds that editors write in two ways: /aɡtwal/ and /aktwal/, /inbjeɾno/ and /imbjeɾno/."""
    ipa = re.sub("nm|mm", "m", re.sub("m(?=ˈ?[jw]?[bpf])", "n", ipa.replace("j", "i").replace("w", "u")))
    return re.sub("ɡ(?=[ˈptksfʧ])", "k", re.sub("b(?=[ptksfʧ])", "p", re.sub("d(?=[bmnlkpfs])", "t", ipa)))


loose_key = key


def mend(word: str, ipa: str) -> str:
    return ipa

_FOREIGN = re.compile("[kwñ]?w|k(?!il[oó])|[bcfghjkpqtv]$|sh|th|ph|([bdfgkmptvzs])\\1|oo|ee(?![rns])|^s[bcdfglmnpqtv]|[^aeiouáéíóúnls]s$|ç|[àèìòùâêôãõ]")
_SUFFIXES = {"mente": "mˈente"}


# A word that the dictionary does not have is certain when its ending is one of these, or when it has an accent.
REGULAR = re.compile("[áéíóúñ]|(dad|dades|mente|istas?|ismos?|ad[oa]s?|id[oa]s?|[ae]ndo|antes?|entes?|[aei]r|aba[ns]?|aron|ieron|ari[ao]s?|iv[oa]s?|ic[oa]s?|it[oa]s?|"
                     "al|ales|os[oa]s?|uras?|ncias?|ría[ns]?|mos|ciones|ez|eza|dor|dora|dores|doras|mientos?|ajes?|bles?|iza[nr]?|ifica[nr]?|ori[oa]s?)$")


def usual(word: str, pos: str, options: list[str]) -> str | None:
    """The pronunciation with the usual sound of an x."""
    return options[0] if options else None


def native(word: str) -> bool:
    """The spelling is Spanish, so `read` is right with no dictionary."""
    return not _FOREIGN.search(word.lower())


def suffixed(word: str) -> tuple[str, str] | None:
    """The base word, and the sounds of the ending."""
    return (word[:-5], _SUFFIXES["mente"]) if word.endswith("mente") and len(word) > 7 else None


# --- the small words --------------------------------------------------------------------------------------

# With no stress before another word: articles, prepositions, pronouns next to a verb, conjunctions.
WEAK = dict(pair.split("=") for pair in """de=de la=la en=en el=el y=i a=a se=se que=ke los=los su=su del=del por=poɾ las=las con=kon al=al sus=sus lo=lo me=me
le=le o=o u=u sin=sin mi=mi te=te si=si e=e tu=tu tras=tɾas nos=nos les=les mis=mis tus=tus ni=ni os=os""".split())
# With a second stress before another word.
HALF = set("""para como pero entre sobre desde cuando hasta donde bajo aunque hacia mientras porque nuestra nuestro nuestras nuestros ante contra según quien
quienes sino cual""".split())
STRONG = {"y": "ˈi", "o": "ˈo"}
JOINED: frozenset[str] = frozenset()
OPEN_PLURAL: frozenset[str] = frozenset()
# In capitals these are another word, or can be one ("IA", "PE").
OTHER_IN_CAPITALS = frozenset({"ok", "ia", "ex", "si", "ti", "uu", "ee", "ai", "ir", "es", "mi", "os", "tu", "su"})
LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", ("ˈa bˈe sˈe dˈe ˈe ˈefe xˈe ˈaʧe ˈi xˈota kˈa ˈele ˈeme ˈene ˈo pˈe kˈu ˈere ˈese tˈe ˈu bˈe dˌoblebˈe "
                                                    "ˈekis ʝˈe sˈeta").split(), strict=True))
LETTERS["Ñ"] = "ˈeɲe"
ARTICLES = {"m": "el", "f": "la"}
DETERMINERS: set[str] = set()
BEFORE_VERB: frozenset[str] = frozenset()
# At the start of a sentence this is the verb: "Lee GitHub Actions".
IMPERATIVES = frozenset({"Lee"})


def join(sounds: str, following: str) -> str:
    """The sounds of a word before the next one: they do not change."""
    return sounds


# --- the numbers ------------------------------------------------------------------------------------------

_LOW = """cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno
veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve""".split()
_TENS = "- - veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa".split()
_HUNDREDS = "- ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos".split()
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
ORDINALS = ("- primero segundo tercero cuarto quinto sexto séptimo octavo noveno".split(),
            "- décimo vigésimo trigésimo cuadragésimo quincuagésimo sexagésimo septuagésimo octogésimo nonagésimo".split())
TERMS = {"comma": "coma", "point": "punto", "minus": "menos", "and": "y", "to": "a", "of": "de", "first": "primero", "cents": "con", "v": "V", "hour": "hora",
         "hours": "horas", "slash": "barra", "at": "arroba", "number": "número", "times": "veces", "century": "siglo"}
MONEY = {"US$": ("dólar", "dólares", "centavo", "centavos"), "$": ("peso", "pesos", "centavo", "centavos"), "€": ("euro", "euros", "céntimo", "céntimos"),
         "£": ("libra", "libras", "penique", "peniques")}
SCALES = ("millón millones", "billón billones", "trillón trillones")
UNITS = {"%": "por ciento|por ciento", "°C": "grado Celsius|grados Celsius", "ºC": "grado Celsius|grados Celsius", "°F": "grado Fahrenheit|grados Fahrenheit",
         "°": "grado|grados", "KB": "kilobyte|kilobytes", "MB": "megabyte|megabytes", "GB": "gigabyte|gigabytes", "TB": "terabyte|terabytes",
         "Hz": "hercio|hercios", "kHz": "kilohercio|kilohercios", "MHz": "megahercio|megahercios", "GHz": "gigahercio|gigahercios",
         "kbps": "kilobit por segundo|kilobits por segundo", "Mbps": "megabit por segundo|megabits por segundo", "Gbps": "gigabit por segundo|gigabits por segundo",
         "dB": "decibel|decibeles", "mm": "milímetro|milímetros", "cm": "centímetro|centímetros", "m": "metro|metros", "km": "kilómetro|kilómetros",
         "m²": "metro cuadrado|metros cuadrados", "km²": "kilómetro cuadrado|kilómetros cuadrados", "m³": "metro cúbico|metros cúbicos",
         "km/h": "kilómetro por hora|kilómetros por hora", "m/s": "metro por segundo|metros por segundo", "mg": "miligramo|miligramos",
         "g": "gramo|gramos", "kg": "kilogramo|kilogramos", "ml": "mililitro|mililitros", "mL": "mililitro|mililitros", "L": "litro|litros", "l": "litro|litros",
         "ms": "milisegundo|milisegundos", "µs": "microsegundo|microsegundos", "ns": "nanosegundo|nanosegundos", "s": "segundo|segundos",
         "min": "minuto|minutos", "h": "hora|horas", "px": "píxel|píxeles", "fps": "cuadro por segundo|cuadros por segundo", "W": "vatio|vatios",
         "kW": "kilovatio|kilovatios", "kWh": "kilovatio hora|kilovatios hora", "V": "voltio|voltios", "x": "vez|veces"}
FEMININE = {"hora", "horas", "vez", "veces", "libra", "libras"}
POWERS = {"²": "al cuadrado", "³": "al cubo"}
HALF_WORD = "un medio"
PARTS = {3: "tercio", 4: "cuarto", 5: "quinto", 6: "sexto", 8: "octavo", 10: "décimo"}
HUNDREDTH = "centésimo"
SYMBOLS = {"+": "más", "=": "igual a", "×": "por", "÷": "dividido por", "&": "y", "<": "menor que", ">": "mayor que", "≤": "menor o igual a",
           "≥": "mayor o igual a", "≠": "distinto de", "->": "flecha", "→": "flecha"}
SHORT = {"Sr.": "señor", "Sra.": "señora", "Sres.": "señores", "Srta.": "señorita", "Dr.": "doctor", "Dra.": "doctora", "Prof.": "profesor", "Profa.": "profesora",
         "Ud.": "usted", "Uds.": "ustedes", "EE. UU.": "Estados Unidos", "EE.UU.": "Estados Unidos", "EE.UU": "Estados Unidos", "EEUU": "Estados Unidos",
         "p. ej.": "por ejemplo", "pág.": "página", "págs.": "páginas",
         "núm.": "número", "n.º": "número", "nº": "número", "Nº": "número", "N.º": "número", "Av.": "avenida", "av.": "avenida", "a. C.": "antes de Cristo",
         "d. C.": "después de Cristo", "a.C.": "antes de Cristo", "d.C.": "después de Cristo", "tel.": "teléfono", "Lic.": "licenciado", "Ing.": "ingeniero",
         "Gral.": "general", "min.": "minutos", "vs.": "versus", "Jr.": "yúnior", "St.": "san", "etc": "etcétera", "Sto.": "santo", "Sta.": "santa",
         "a. m.": "A M", "p. m.": "P M", "a.m.": "A M", "p.m.": "P M", "art.": "artículo", "fig.": "figura", "cap.": "capítulo", "Fco.": "Francisco", "Mons.": "monseñor",
         "Mª": "María", "Dto.": "departamento"}

# "Decreto No. 5", also where the number is cut off ("Decreto No."). The answer "No." after a mark stays.
NUMBER_SIGN = r"(?<!\w)No\.(?=\ ?\d)|(?<=[\w,\"”]\ )No\."
# These end in s as a plural does, but no number counts them.
NOT_COUNTED = frozenset("es más menos después antes entonces además tres seis esas esos estas estos nos les".split())


def cardinal(value: int, gender: str = "", noun: bool = True) -> str:
    """The words of a whole number. `gender` is that of the noun after it, or empty with no noun ("uno")."""
    def small(n: int, gender: str) -> str:
        if n == 100:
            return "cien"
        hundreds, rest = divmod(n, 100)
        parts = [_HUNDREDS[hundreds][:-2] + "as" if gender == "f" and hundreds > 1 else _HUNDREDS[hundreds]] if hundreds else []
        one = {"": "uno", "m": "un", "f": "una"}[gender]
        if rest == 21:
            parts.append({"": "veintiuno", "m": "veintiún", "f": "veintiuna"}[gender])
        elif rest == 1:
            parts.append(one)
        elif 0 < rest < 30:
            parts.append(_LOW[rest])
        elif rest:
            parts.append(_TENS[rest // 10] + (f" y {one if rest % 10 == 1 else _LOW[rest % 10]}" if rest % 10 else ""))
        return " ".join(parts)

    def below_million(n: int, gender: str) -> str:
        thousands, rest = divmod(n, 1000)
        parts = [] if not thousands else ["mil"] if thousands == 1 else [small(thousands, gender or "m"), "mil"]
        return " ".join(parts + [small(rest, gender)] * bool(rest))

    if value == 0:
        return "cero"
    parts, n = [], 0
    while value:
        value, group = divmod(value, 10**6)
        if group:
            words = below_million(group, gender if n == 0 else "m")
            parts.insert(0, words + (" " + SCALES[n - 1].split()[group > 1] if n else ""))
        n += 1
    return " ".join(parts)
