"""The rules of Latin American Spanish (es-419), with the "sh" of Buenos Aires: its symbols, and the sounds of a word from its spelling.

The spelling gives all sounds of a Spanish word. Only an x has more than one sound ("examen", "México"). dictionary.py
takes the one that Wiktionary has.

c before e and i, and z, are /s/. ll and y are /ʝ/ in the word list, and `local` makes them /ʃ/. b and v, d and g have one symbol each: that they are soft between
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


_YE = re.compile(r"(?P<sh>ll(?=[aeiouáéíóú])|y(?=[aeiouáéíóú]))|(?:\b|(?<=[aeiouáéíóú]))hi(?=[eé])")


def local(word: str, sounds: str) -> str:
    """The sounds of `word` in Buenos Aires: the /ʝ/ that the letters ll or y give is /ʃ/ ("calle", "yo"). That of "hie" stays ("hielo"), and
    that of a foreign j or g ("Java"). The word list has /ʝ/ for all of them."""
    small = unicodedata.normalize("NFC", word.lower())
    if "ʝ" not in sounds or "y" not in small and "ll" not in small:
        return sounds
    kinds = [match["sh"] is not None for match in _YE.finditer(small)]
    if len(kinds) != sounds.count("ʝ"):  # the rules of Spanish do not read the word so: "yml" and "J Y" letter by letter, "Jenny"
        letters = word.isupper() and small.count("y") == sounds.count("ʝ") and "x" in sounds  # the "j" and "g" of letters are /x/
        kinds = [letters or not re.search("[gj]|hi[eé]", small)] * sounds.count("ʝ")
    kind = iter(kinds)
    return re.sub("ʝ", lambda _: "ʃ" if next(kind) else "ʝ", sounds)


def listed(sounds: str) -> str:
    """One form for the two sounds of ll and y, to compare an old label with a new one."""
    return sounds.replace("ʝ", "ʃ")


# --- what aula leaves for the G2P ----------------------------------------------------------------------------

# The step of aula (front.py) says the numbers, the units and the money. These words stay as they are written.
# The short forms that aula leaves as they are. It writes "Sr.", "Dr.", "n.º" and others as words.
SHORT = {"Sres.": "señores", "Srta.": "señorita", "Ud.": "usted", "Uds.": "ustedes", "EEUU": "Estados Unidos", "pág.": "página", "págs.": "páginas",
         "núm.": "número", "a.C.": "antes de Cristo", "d.C.": "después de Cristo", "tel.": "teléfono", "Lic.": "licenciado", "Ing.": "ingeniero",
         "Gral.": "general", "min.": "minutos", "Jr.": "yúnior", "St.": "san", "etc": "etcétera", "Sto.": "santo", "Sta.": "santa",
         "a. m.": "A M", "p. m.": "P M", "a.m.": "A M", "p.m.": "P M", "art.": "artículo", "fig.": "figura", "cap.": "capítulo", "Fco.": "Francisco",
         "Mons.": "monseñor", "Mª": "María", "Dto.": "departamento"}
DOT = "punto"  # before the end of a file name
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
MONEY = ["US$", "$", "€", "£"]  # the signs that a frame can have
