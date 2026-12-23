"""The rules of Brazilian Portuguese (pt-BR): its symbols, and the sounds of a word from its spelling.

The spelling gives all sounds of a word but these: a stressed e or o with no accent is open or closed ("jogo"), an x
between two vowels has four sounds, and the u of "qu" and "gu" can be silent. `read` gives each possible pronunciation,
the most usual first. dictionary.py takes the one that Wiktionary has.

The accent is that of the voice of today (docs/g2p.md has the table): "ti" and "di" are /ʧi/ and /ʤi/, an l at the end
of a syllable is /w/, an r there has its own symbol, and the vowels before the stress keep the sound of their letter.
"""

import functools
import itertools
import re
import unicodedata

CODE = "pt-BR"
NASAL = "\u0303"
VOWELS = ["a", "ɛ", "e", "i", "ɔ", "o", "u", "ɐ", "ɪ", "ʊ", *(v + NASAL for v in "ɐeiou")]
MARKS = ";:,.!?—…\"()“”"
CONSONANTS = [*"bdfjklmnpstvwxzɡɲɾrʃʎʒʤʧ", "j" + NASAL, "w" + NASAL]
_VOICED = set("bdvzmnlɡɲɾxʎʒʤ")
_LETTER_VOWELS = "aeiouáéíóúâêôãõàü"
_BASE = dict(zip("áéíóúâêôãõàüy", "aeiouaeoaoaui", strict=True))


def _nfd(text: str) -> str:
    """`text` with the nasal mark of a vowel as a character of its own, as the symbols have it."""
    return unicodedata.normalize("NFD", text)


# Letters to sounds, the first match wins. The choices of a rule are in order. S, Z, R, L, T and D depend on what is around them.
_FRONT = "(?=[eiyéíê])"
_UNITS = [
    ("ʧ|tch", "ʧ"), ("ʤ", "ʤ"), ("ch", "ʃ"), ("lh", "ʎ"), ("nh", "ɲ"), ("rr", "x"), ("ss|sç|ç", "s"), ("(?<=.)sc" + _FRONT, "s"), ("xc" + _FRONT, "s"),
    ("qü", "kw"), ("gü", "ɡw"), ("qu" + _FRONT, "k|kw"), ("qu", "kw"), ("gu" + _FRONT, "ɡ|ɡw"), ("gu(?=[aoáãâó])", "ɡw"),
    ("g" + _FRONT, "ʒ"), ("gg?", "ɡ"), ("j", "ʒ"), ("cc?" + _FRONT, "s"), ("cc?|ck|k|q", "k"), ("ph|ff?", "f"), ("^x", "ʃ"),
    ("(?<=^e)x(?=[aeiouáéíóúâêô])", "z"), ("(?<=^ine)x(?=[aeiouáéíóúâêô])", "z"), ("x(?=[cpstqf])", "s"), ("(?<=[aeo][iu])x|(?<=[eê]n)x", "ʃ"),
    ("(?<=^mé)x(?=ic)|(?<=^me)x(?=ic)", "ʃ"), ("(?<=pro)x(?=im)|(?<=pró)x(?=im)", "s"),
    ("x$", "ks"), ("x", "ʃ|ks|s|z"), ("z(?=z)", ""), ("(?<=^tran)s(?=[aeiouáéíóúâêô])", "z"), ("bb?", "b"), ("pp?", "p"), ("v", "v"), ("w", "w|v"),
    ("tt?h?", "T"), ("dd?", "D"), ("ll?", "L"), ("r", "R"), ("s", "S"), ("z", "Z"), ("mm?", "M"), ("nn?", "N"), ("h", ""),
]
_UNIT = re.compile("|".join(f"({pattern})" for pattern, _ in _UNITS) + f"|([{_LETTER_VOWELS}y])")


def _letters(word: str) -> list[list[tuple[str, bool]]]:
    """The units of a word, (sound or letter, is a vowel letter), for each way to read its x, "qu" and "gu"."""
    parts, at = [], 0
    while at < len(word):
        match = _UNIT.match(word, at)
        if match is None:
            return []
        if match.lastindex > len(_UNITS):
            parts.append([[(match[0], True)]])
        else:
            parts.append([[(sound, False)] if sound and sound not in ("kw", "ɡw", "ks") else [(c, False) for c in sound]
                          for sound in _UNITS[match.lastindex - 1][1].split("|")])
        at = match.end()
    return [[unit for part in choice for unit in part] for choice in itertools.product(*parts)]


def _glides(units: list[tuple[str, bool]]) -> set[int]:
    """The places of the i and u that end a diphthong ("pai", "outro", "fui"), and of the o and e of "ão", "ãe" and "õe"."""
    out: set[int] = set()
    for n in range(1, len(units)):
        (before, vowel), (letter, is_vowel) = units[n - 1], units[n]
        if not (vowel and is_vowel) or n - 1 in out:
            continue
        rest = units[n + 1 :]
        if letter == "i" and rest and rest[0][0] == "u" and word_end(units, n + 1):  # "saiu": the i starts "iu"
            continue
        if before in "ãõ" and letter in "oe" or before == "ã" and letter == "i" or word_end(units, n) and before in "aà" and letter == "o":
            out.add(n)
        elif letter in "iuy" and _BASE.get(before, before) != letter:
            closed = rest and rest[0][0] in ("L", "R", "N", "M", "Z") and (len(rest) == 1 or not rest[1][1])
            if closed or rest and rest[0][0] == "ɲ":  # "sair", "ainda", "ruim", "rainha"
                continue
            if before in "iu" and letter == "u" and [u for u in rest if u[0] != "S"]:  # "viu", but "ciumento"
                continue
            out.add(n)
    return out


def word_end(units: list[tuple[str, bool]], n: int) -> bool:
    """True when only an s follows the unit `n`."""
    return all(sound == "S" for sound, _ in units[n + 1 :])


def _stressed(word: str, units: list[tuple[str, bool]], nuclei: list[int]) -> int:
    accents = [n for n in nuclei if units[n][0] in "áéíóúâêô"]
    if accents:
        return accents[0]
    if units[nuclei[-1]][0] in "ãõ" or len(nuclei) == 1:
        return nuclei[-1]
    end = "".join(letter for letter, _ in units[nuclei[-1] :])
    return nuclei[-2] if re.fullmatch("[aeo]S?|[ae]M|eNS", end) else nuclei[-1]


def _sound(word: str, units: list[tuple[str, bool]]) -> list[str]:
    """The pronunciations of one way to read the letters: two when the stressed e or o can be open."""
    glides = _glides(units)
    nuclei = [n for n, (_, vowel) in enumerate(units) if vowel and n not in glides]
    if not nuclei:
        return []
    stress, last = _stressed(word, units, nuclei), nuclei[-1]
    out: list[str] = []
    choices = [""]
    nasal_coda = {n for n, (sound, _) in enumerate(units) if sound in ("M", "N") and n and units[n - 1][1]
                  and not (n + 1 < len(units) and units[n + 1][1])}
    for n, (letter, vowel) in enumerate(units):
        after = units[n + 1][0] if n + 1 < len(units) else ""
        after_vowel = n + 1 < len(units) and units[n + 1][1]
        if n in nasal_coda:
            continue
        if vowel:
            base = _BASE.get(letter, letter)
            mark = "ˈ" if n == stress else ""
            if n in glides:
                nasal = units[n - 1][0] in "ãõ"
                out.append(("j" if base in "ie" else "w") + NASAL * nasal)
                continue
            if n < last and n > stress and n + 1 == last and after_vowel and base in "iueo":  # "história", "água", "óleo"
                out.append("j" if base in "ie" else "w")
                continue
            coda = n + 1 in nasal_coda
            end = units[n + 1 :]
            if letter in "ãõ" or coda:
                sound = ("ɐ" if base == "a" else base) + NASAL
                final = coda and [u[0] for u in end] in (["M"], ["N"], ["N", "S"])
                if final and base == "e":
                    sound += "j" + NASAL
                elif final and base == "a" and units[n + 1][0] == "M" and n > stress:
                    sound += "w" + NASAL
                out.append(mark + sound)
            elif base == "a" and after in ("M", "N", "ɲ"):
                out.append(mark + ("ɐ" + NASAL if mark or after == "ɲ" else "ɐ"))
            elif n == stress and base in "eo":
                open_, closed = ("ɛ", "e") if base == "e" else ("ɔ", "o")
                if letter in "éó":
                    out.append(mark + open_)
                elif letter in "êô" or after in ("M", "N", "ɲ") or n + 1 in glides and not (units[n + 1][0] == "i" and n + 2 == last and units[last][0] == "a"):
                    out.append(mark + closed)
                else:
                    out.append(mark + "?" + base)
            elif n == last and n > stress and all(u[0] == "S" for u in end):
                out.append({"a": "ɐ", "e": "ɪ", "i": "ɪ", "o": "ʊ", "u": "ʊ"}[base])
            elif base == "a" and n == last and n > stress and after == "R":  # "dólar"
                out.append("ɐ")
            else:
                out.append(mark + base)
        elif letter == "S":
            voiced = (n and units[n - 1][1] and after_vowel) or after and not after_vowel and _voiced(after)
            out.append("z" if voiced else "s")
        elif letter == "Z":
            out.append("z" if after else "s")
        elif letter == "L":
            out.append("l" if after_vowel else "w")
        elif letter == "R":
            start = not n or n - 1 in nasal_coda or units[n - 1][0] in ("L", "S")
            out.append("x" if start else "ɾ" if after_vowel else "r")
        elif letter in ("M", "N"):
            out.append(letter.lower())
        elif letter in ("T", "D"):
            out.append(letter.lower())
        else:
            out.append(letter)
    sounds = "".join(out)
    sounds = re.sub(r"([TtDd])$", lambda m: {"t": "ʧɪ", "d": "ʤɪ"}[m[1].lower()], sounds)
    sounds = re.sub("(?<=[bkpɡf])$", "ɪ", sounds)
    for old, new in (("t", "ʧ"), ("d", "ʤ")):
        sounds = re.sub(f"{old}(?=ˈ?(?:i|ɪ|j(?!{NASAL}))|[bdfkmnpvɡʒ])", new, sounds)
    for n, options in enumerate({"?e": "eɛ", "?o": "oɔ"}.items()):
        mark, letters = options
        if mark in sounds:
            choices = [sounds.replace(mark, letter) for letter in letters]
    return choices if choices != [""] else [sounds]


def _voiced(unit: str) -> bool:
    return unit in _VOICED or unit in ("L", "M", "N", "D", "R", "Z")


@functools.lru_cache(maxsize=1_000_000)
def read(word: str) -> list[str]:
    """The possible pronunciations of a word from its spelling, the most usual first, or none for a spelling that is not
    Portuguese."""
    word = unicodedata.normalize("NFC", word.lower())
    return list(dict.fromkeys(sounds for units in _letters(word) for sounds in _sound(word, units)))


def normalize_ipa(ipa: str) -> str | None:
    """A Brazilian transcription (`/…/`) of Wiktionary in the symbols of the G2P, or None."""
    if len(ipa) < 3 or ipa[0] + ipa[-1] != "//":
        return None
    ipa = unicodedata.normalize("NFD", ipa[1:-1])
    if re.search(r"[\s~,/|…-]", ipa.strip()):
        return None
    for old, new in (("t\u0361ʃ", "ʧ"), ("d\u0361ʒ", "ʤ"), ("(", ""), (")", ""), ("g", "ɡ"), ("'", "ˈ"), ("ʁ", "R"), ("h", "R"), ("ɻ", "R"),
                     ("χ", "R"), ("\u032f", ""), ("ː", "")):
        ipa = ipa.replace(old, new)
    ipa = ipa.replace("j" + NASAL, "J").replace("w" + NASAL, "W").replace("ẽj\u0303", "ẽJ")
    any_vowel = "[aɐɛeiɔou]"
    parts = re.split(r"[.\u203f]|(?=[ˈˌ])", ipa)
    ipa = "".join(re.sub(f"({any_vowel}{NASAL}?[jw]?)[Rɾ](?=$|s$)", r"\1r", part) for part in parts)
    ipa = re.sub("ɾ(?=[^aɐɛeiɔouˈˌjw]|$)", "r", ipa).replace("R", "x")
    ipa = re.sub("([ˈˌ])([^aɐɛeiɔouˈˌ]+)", r"\2\1", ipa)
    if "ˈ" not in ipa:
        if len(re.findall(any_vowel, ipa)) != 1:
            return None
        ipa = re.sub(f"({any_vowel})", r"ˈ\1", ipa)
    ipa = re.sub(f"ˈ[aɐ]{NASAL}?(?=[mnɲ])", "ˈɐ" + NASAL, ipa)
    ipa = re.sub(f"(?<!ˈ)[aɐ]{NASAL}?(?=[mn])", "ɐ", ipa)
    ipa = re.sub(f"(?<!ˈ)[aɐ]{NASAL}?(?=ɲ)", "ɐ" + NASAL, ipa)
    ipa = re.sub(f"([ɛeiɔou]){NASAL}(?=[mnɲ])", r"\1", ipa)
    ipa = re.sub("ow(?=[ɐʊɪ])", "o", re.sub("(ˈ[aɛeiɔou])js$", r"\1s", ipa))
    ipa = re.sub("ˈɛ(?=[mnɲ])", "ˈe", re.sub("ˈɔ(?=[mnɲ])", "ˈo", ipa))
    ipa = re.sub("(?<!ˈ)i(?=s?$)", "ɪ", re.sub("(?<!ˈ)u(?=s?$)", "ʊ", ipa))
    ipa = re.sub("ˈ?iW", _nfd("iˈũ"), re.sub("ˈ?ujr", "uˈir", re.sub("(?<!m)ˈuJ", _nfd("uˈĩ"), ipa)))  # "triunfo", "incluir", "ruim" in two syllables
    ipa = ipa.replace("J", "j" + NASAL).replace("W", "w" + NASAL)
    return ipa if not set(ipa) - set("".join(VOWELS + CONSONANTS)) - set("ˈˌ") else None


# --- the forms of a word ----------------------------------------------------------------------------------

# The words with a closed o whose plural and feminine have an open one: "jogo, jogos", "novo, nova, novos".
OPEN_PLURAL = set("""
abrolho antolho caroço choco composto contraposto corcovo coro corno corpo corvo decomposto deposto despojo destroço disposto
entreposto escolho esforço estorvo exposto fogo forno foro fosso grosso imposto indisposto interposto jogo justaposto miolo
morno morto novo olho oposto osso ovo poço porco porto posto povo predisposto pressuposto proposto recomposto reforço renovo
reposto rogo sobreposto sobrolho socorro suposto tijolo toco tordo torno torto transposto troco troço
""".split())
# Verbs whose past stem has an open e: "fizesse", "tivemos", "puder".
_STRONG = {"fazer", "ter", "estar", "haver", "querer", "saber", "poder", "pôr", "trazer", "dizer", "vir", "caber", "dar",
           "conter", "manter", "obter", "deter", "reter", "suster", "entreter", "ater", "abster", "convir", "intervir", "provir"}
_CLOSED_E = "[ʎɲʃʒ]"  # "aconselho", "fecho", "desejo": closed before these


def _plain(ipa: str) -> str:
    """`ipa` with no stress, no weak vowels and no open vowels, to compare the consonants of two forms."""
    return ipa.translate(str.maketrans({"ˈ": None, "ˌ": None, "ɛ": "e", "ɔ": "o", "ɪ": "i", "ʊ": "u", "ɐ": "a", "ʧ": "t", "ʤ": "d", NASAL: None}))


def _shared(a: str, b: str) -> int:
    return next((n for n, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def inflect(word: str, lemma: str, sounds: str, pos: str, tags: set[str]) -> str | None:
    """The pronunciation of a form of `lemma`, which has the pronunciation `sounds`, or None when the rules do not give it."""
    options = read(word)
    if not options or tags & {"comparative", "superlative"}:
        return None
    best = max(_shared(_plain(o), _plain(sounds)) for o in options)
    options = [o for o in options if _shared(_plain(o), _plain(sounds)) == best]
    plain = list(dict.fromkeys(_plain(o) for o in options))
    options = [o for o in options if _plain(o) == plain[0]]
    if len(options) == 1:
        return options[0]
    vowel = _open_verb(lemma, options, tags) if pos == "verb" and lemma[-2:] in ("ar", "er", "ir", "or", "ôr") else _open_noun(word, lemma, sounds)
    return None if vowel is None else next((o for o in options if bool(re.search("ˈ[ɛɔ]", o)) == vowel), None)


def _open_noun(word: str, lemma: str, sounds: str) -> bool | None:
    stressed = re.search("ˈ(.)", sounds)
    found = re.search("ˈ(.)", read(word)[0])
    if stressed is None or found is None or len(read(lemma)[0].split("ˈ")[0]) != len(read(word)[0].split("ˈ")[0]):
        return False if re.search("or(es|as?)$|es(es|as?)$", word) else None
    if stressed[1] in "ɛɔ":
        return True
    if stressed[1] == "o" and re.search("(os|as?)$", word):
        return lemma in OPEN_PLURAL or lemma.endswith("oso")
    return False if stressed[1] in "eo" else None


def _open_verb(lemma: str, options: list[str], tags: set[str]) -> bool | None:
    vowel, after = (tail := options[0].split("ˈ")[1])[0], tail[1:]
    stem = re.sub("(?<=[qg])u(?=$|[ei])", "", lemma[:-2])
    in_stem = _place(options[0]) < len(re.sub("[^aeiouáéíóúâêôãõ]", "", stem))
    if "participle" in tags:
        return None
    if lemma in ("ser", "ir", "ver"):
        return False  # "fosse", "fora", "seja", "veja"
    if in_stem and {"preterite", "singular"} <= tags and "subjunctive" not in tags:  # "manteve"
        return False
    if in_stem and lemma in ("querer", "poder"):
        return True
    if in_stem and not tags & {"preterite", "pluperfect"} and not (tags & {"imperfect", "future"} and "subjunctive" in tags):
        if lemma.endswith("ar"):
            if after[:1] == "j":  # "passeia", "odeia"
                return False
            if vowel == "e" and re.match(_CLOSED_E, after) or lemma in ("chegar", "achegar", "aconchegar") or lemma.endswith("oar"):
                return False
            return True
        if lemma.endswith("er"):
            closed = "first-person" in tags or "subjunctive" in tags or "imperative" in tags and "third-person" in tags
            return not closed
        if lemma.endswith("ir"):
            return True
        return None
    if tags & {"preterite", "pluperfect"} or tags & {"imperfect", "future"} and "subjunctive" in tags:
        return lemma in _STRONG or lemma.endswith(("fazer", "dizer", "por"))
    if "infinitive" in tags or "imperfect" in tags or "indicative" in tags or "imperative" in tags:
        return False
    return None


def _place(ipa: str) -> int:
    """The number of vowels before the stressed one."""
    return len(re.findall("[aɐɛeiɪɔouʊ]", ipa.split("ˈ")[0]))


def key(ipa: str) -> str:
    """`ipa` with one letter for the sounds that editors write in two ways: "menino" with e or i, "nacional" with i or j."""
    ipa = re.sub("js$", "s", ipa)  # "dois" and "três" with or without the glide
    return re.sub("j(?!\u0303)", "i", re.sub("w(?!\u0303)", "u", _KEY.sub(lambda m: _KEYS[m[0]], ipa)))


# (spelling, sound, right sound): where Wiktionary has the sound that few people of Brazil use, or a mistake.
_MENDS = [("pr[oó]xim", "ks", "s"), ("m[eé]xic", "ks", "ʃ"), ("teve$", "ˈɛ", "ˈe"), ("[^mp]eç[oa][sm]?$", "ˈɛ", "ˈe"), ("ui[mn]s?$", "ˈujns?$", _nfd("uˈĩs"))]


def mend(word: str, ipa: str) -> str:
    for spelling, old, new in _MENDS:
        if re.search(spelling, word):
            ipa = re.sub(old, new, ipa)
    return ipa


def loose_key(ipa: str) -> str:
    """`key`, also for the i that some speakers do not say ("espécie") and a vowel before the stress that they raise ("poeira")."""
    head, stress, tail = key(ipa).partition("ˈ")
    return head.replace("ˈ", "") + stress + re.sub("(?<=.)ii?(?=s?$)", "i", tail)


_KEYS = {"ˌ": "", "e": "i", "ɪ": "i", "o": "u", "ʊ": "u", "ʧ": "t", "ʤ": "d", "ɐ": "a", "ˈe": "ˈe", "ˈo": "ˈo", "ˈɐ": "ˈa", "ˈi": "ˈi", "ˈu": "ˈu"}
_KEY = re.compile("|".join(sorted(_KEYS, key=len, reverse=True)))
# Endings whose stressed e or o is always closed, or always open, where the spelling does not say it.
_CLOSED_END = re.compile("[aeiou][^aeiou]+e(s|z|zas?|sas?|zes|ses)$|[dtsç]or(es|as?)?$|os[o]$|eir[oa]s?$|et[oe]s?$|ess[oe]s?$")
_OPEN_END = re.compile("(os[ao]s|osa|ól|ela|elas|elos?|éu|ic?ot[ea]s?|ola|olas|ore|ete[rn]o)$")
_FOREIGN = re.compile("[kwyüñ]|[bcdfgjkpqtvx]$|sh|th|ph|([bdfgklmnptvz])\\1|oo|ee(?![mn])|^s[bcdfglmnpqtv]|[^aeiouáéíóúâêôãõm]n?s$")
# Endings with a stress of their own. The word before them keeps a second stress and its open vowel ("somente", "cafezinho").
_SUFFIXES = {"mente": "mˈe" + NASAL + "ʧɪ", "zinho": "zˈiɲʊ", "zinha": "zˈiɲɐ", "zinhos": "zˈiɲʊs", "zinhas": "zˈiɲɐs"}


# A word that the dictionary does not have is certain when its ending is one of these, or when it has an accent.
REGULAR = re.compile("[áéíóúâêôãõç]|(dades?|mente|istas?|ismos?|ad[oa]s?|id[oa]s?|[aei]ndo|antes?|entes?|ar|ir|av[ae]m?|aram|iram|ari[ao]s?|iv[oa]s?|ic[oa]s?|inh[oa]s|"
                     "nal|nais|oso|ura|uras|ncias?|ram|vam|ria|riam|sse|ssem|mos|ção|dor|dora|dores|doras|mentos?|agem|agens|izar?|izam|ficar?|ável|ível|óri[oa]s?|cionais|cional|[cs]ões)$")


def usual(word: str, pos: str, options: list[str]) -> str | None:
    """The pronunciation that the ending of a base word gives, when the spelling leaves an open or a closed vowel."""
    if options and len({_plain(o) for o in options}) > 1 and re.search("[qg]u", word) and "x" not in word:
        options = [o for o in options if _plain(o) == _plain(options[0])]  # "que" and "gui" with a silent u
    if len({_plain(o) for o in options[:2]}) > 1 or len(options) < 2:
        return options[0] if len(options) == 1 else None
    if pos == "verb" and word.endswith("er") or _CLOSED_END.search(word):
        return next((o for o in options if not re.search("ˈ[ɛɔ]", o)), None)
    return next((o for o in options if re.search("ˈ[ɛɔ]", o)), None) if _OPEN_END.search(word) else None


def native(word: str) -> bool:
    """The spelling is Portuguese, so `read` can be right with no dictionary."""
    return not _FOREIGN.search(word.lower())


def suffixed(word: str) -> tuple[str, str] | None:
    """The base word with no accents, and the sounds of the ending."""
    for ending, sounds in _SUFFIXES.items():
        if word.endswith(ending) and len(word) > len(ending) + 2:
            return word[: -len(ending)], sounds
    return None


# --- the small words --------------------------------------------------------------------------------------

# With no stress before another word: articles, prepositions, pronouns next to a verb, conjunctions, short forms of "ser" and "ir".
WEAK = dict((pair.split("=")[0], _nfd(pair.split("=")[1])) for pair in """
o=ʊ a=a os=ʊs as=as um=ũ uns=ũs de=ʤɪ do=dʊ da=da dos=dʊs das=das em=ẽj̃ no=nʊ na=na nos=nʊs nas=nas num=nũ por=por pelo=pelʊ pela=pelɐ
pelos=pelʊs pelas=pelɐs ao=aw à=a aos=aws às=as com=kõ sem=sẽj̃ e=i ou=ow mas=mas que=kɪ se=sɪ me=mɪ te=ʧɪ lhe=ʎɪ lhes=ʎɪs lo=lʊ la=la los=lʊs las=las
meu=mew seu=sew meus=mews seus=sews teu=tew teus=tews é=ɛ foi=foj são=sɐ̃w̃ ser=ser há=a tem=tẽj̃ têm=tẽj̃ vai=vaj vou=vow sou=sow eu=ew pra=pɾa pras=pɾas pro=pɾʊ pros=pɾʊs
""".split())
# With a second stress before another word.
HALF = set("""para uma umas não você vocês ele ela eles elas está estou estão estava estavam estar estamos como sua suas minha minhas tua tuas nosso nossa
nossos nossas esse essa esses essas este esta estes estas desse dessa deste desta nesse nessa neste nesta dele dela deles delas nele nela era eram onde quando
quem até foram desde entre sobre porque numa será seria""".split())
# Alone or at the end of a phrase.
STRONG = dict(pair.split("=") for pair in "o=ˈo a=ˈa os=ˈos as=ˈas e=ˈi é=ˈɛ de=dˈe do=dˈo no=nˈo nos=nˈos que=kˈe se=sˈi me=mˈi te=tˈe eu=ˈew para=pˈaɾɐ".split())
# These keep their sound between two words before a comma, a colon, a dash or a bracket: "significa que, na prática,".
JOINED = frozenset("que porque se de".split())
NUMBER_SIGN = ""
# These end in s as a plural does, but no number counts them.
NOT_COUNTED = frozenset("mais menos depois antes três seis dois nós vós eles elas esses essas estes estas".split())
IMPERATIVES: frozenset[str] = frozenset()
# In capitals these are another word, or can be one ("IA", "PE").
OTHER_IN_CAPITALS = frozenset({"us", "ou", "ok", "ex", "ai", "ia", "eu", "um", "ce", "si", "ei", "pe", "sp", "rs", "ti", "ir", "pt", "es", "ar", "uai"})
LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", ("ˈa bˈe sˈe dˈe ˈe ˈɛfɪ ʒˈe aɡˈa ˈi ʒˈɔtɐ kˈa ˈɛlɪ ˈemɪ ˈenɪ ˈɔ pˈe kˈe ˈɛxɪ ˈɛsɪ tˈe ˈu vˈe dˈabljʊ "
                                                    "ʃˈis ˈipsilo" + NASAL + " zˈe").split(), strict=True))
ARTICLES = {"m": "o", "f": "a"}
# A word after one of these is a verb, not a noun: "ela se case".
BEFORE_VERB = frozenset("eu ele ela você me te se".split())
DETERMINERS = set("""o os um uns do dos no nos ao aos num pelo pelos meu meus teu seu seus nosso nossos este esse aquele deste desse daquele neste nesse
naquele estes esses aqueles cada outro outros algum alguns nenhum todo muito muitos pouco poucos tanto primeiro último próximo novo grande bom mau
a as uma da das na nas à às pela pelas minha tua sua suas nossa esta essa aquela desta dessa nesta nessa outra alguma nenhuma muita pouca primeira última
de em com sem por para entre""".split())
SUBJECTS = {"first": {"eu"}, "other": set("ele ela você quem ninguém alguém isso isto aquilo tudo".split())}
CLITICS = set("não me te se nos lhe já também nunca só sempre".split())


def pronoun(before: str) -> bool:
    """`before` says that an "o" or "a" after it can be a pronoun, so it does not start a noun phrase."""
    return before in SUBJECTS["first"] | SUBJECTS["other"] | CLITICS | {"que", "quando", "onde", "como"}


def join(sounds: str, following: str) -> str:
    """The sounds of a word before the next one, with no pause between them: a final s is /z/ before a vowel or a voiced consonant."""
    first = following.lstrip("ˈˌ")[:1]
    if sounds.endswith("ks"):  # "Linux"
        return sounds
    return sounds[:-1] + "z" if sounds.endswith("s") and first and first not in "pbtkfsʃʧ" or sounds.endswith("s") and first == "b" else sounds


# --- the numbers ------------------------------------------------------------------------------------------

_LOW = "zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis dezessete dezoito dezenove".split()
_TENS = "- - vinte trinta quarenta cinquenta sessenta setenta oitenta noventa".split()
_HUNDREDS = "- cento duzentos trezentos quatrocentos quinhentos seiscentos setecentos oitocentos novecentos".split()
MONTHS = "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split()
ORDINALS = ("- primeiro segundo terceiro quarto quinto sexto sétimo oitavo nono".split(),
            "- décimo vigésimo trigésimo quadragésimo quinquagésimo sexagésimo septuagésimo octogésimo nonagésimo".split())
TERMS = {"comma": "vírgula", "point": "ponto", "minus": "menos", "and": "e", "to": "a", "of": "de", "first": "primeiro", "cents": "e", "v": "V",
         "hour": "hora", "hours": "horas", "slash": "barra", "at": "arroba", "number": "número", "times": "vezes", "century": "século"}
SCALES = ("milhão milhões", "bilhão bilhões", "trilhão trilhões")
MONEY = {"R$": ("real", "reais", "centavo", "centavos"), "US$": ("dólar", "dólares", "centavo", "centavos"),
         "$": ("dólar", "dólares", "centavo", "centavos"), "€": ("euro", "euros", "centavo", "centavos"), "£": ("libra", "libras", "centavo", "centavos")}
UNITS = {"%": "por cento|por cento", "°C": "grau Celsius|graus Celsius", "ºC": "grau Celsius|graus Celsius", "°F": "grau Fahrenheit|graus Fahrenheit", "°": "grau|graus",
         "KB": "quilobyte|quilobytes", "MB": "megabyte|megabytes", "GB": "gigabyte|gigabytes", "TB": "terabyte|terabytes", "Hz": "hertz|hertz",
         "kHz": "quilohertz|quilohertz", "MHz": "megahertz|megahertz", "GHz": "gigahertz|gigahertz", "kbps": "quilobit por segundo|quilobits por segundo",
         "Mbps": "megabit por segundo|megabits por segundo", "Gbps": "gigabit por segundo|gigabits por segundo",
         "dB": "decibel|decibéis", "mm": "milímetro|milímetros", "cm": "centímetro|centímetros", "m": "metro|metros", "km": "quilômetro|quilômetros",
         "m²": "metro quadrado|metros quadrados", "km²": "quilômetro quadrado|quilômetros quadrados", "m³": "metro cúbico|metros cúbicos",
         "km/h": "quilômetro por hora|quilômetros por hora", "m/s": "metro por segundo|metros por segundo", "mg": "miligrama|miligramas",
         "g": "grama|gramas", "kg": "quilo|quilos", "ml": "mililitro|mililitros", "mL": "mililitro|mililitros", "L": "litro|litros", "l": "litro|litros",
         "ms": "milissegundo|milissegundos", "µs": "microssegundo|microssegundos", "ns": "nanossegundo|nanossegundos", "s": "segundo|segundos",
         "min": "minuto|minutos", "h": "hora|horas", "px": "pixel|pixels", "fps": "quadro por segundo|quadros por segundo", "W": "watt|watts",
         "kW": "quilowatt|quilowatts", "kWh": "quilowatt-hora|quilowatts-hora", "V": "volt|volts", "x": "vez|vezes"}
FEMININE = {"hora", "horas", "vez", "vezes", "libra", "libras"}
POWERS = {"²": "ao quadrado", "³": "ao cubo"}
HALF_WORD = "meio"
PARTS = {3: "terço", 4: "quarto", 5: "quinto", 6: "sexto", 8: "oitavo", 10: "décimo"}
HUNDREDTH = "centésimo"
SYMBOLS = {"+": "mais", "=": "igual a", "×": "vezes", "÷": "dividido por", "&": "e", "<": "menor que", ">": "maior que", "≤": "menor ou igual a",
           "≥": "maior ou igual a", "≠": "diferente de", "->": "seta", "→": "seta"}
# With the point: a short form is a word of the text only when it has one.
SHORT = {"Sr.": "senhor", "Sra.": "senhora", "Srs.": "senhores", "Srta.": "senhorita", "Dr.": "doutor", "Dra.": "doutora", "Prof.": "professor",
         "Profa.": "professora", "p. ex.": "por exemplo", "pág.": "página", "págs.": "páginas", "nº": "número", "n.º": "número", "Nº": "número", "av.": "avenida",
         "Av.": "avenida", "a.C.": "antes de Cristo", "d.C.": "depois de Cristo", "tel.": "telefone", "séc.": "século", "min.": "minutos", "vs.": "versus",
         "Ltda.": "limitada", "Jr.": "júnior", "St.": "são", "etc": "etcétera", "Sto.": "santo", "Sta.": "santa", "art.": "artigo", "fig.": "figura", "cap.": "capítulo"}


def cardinal(value: int, gender: str = "m", noun: bool = True) -> str:
    """The words of a whole number. `gender` is that of the noun that it counts."""
    def small(n: int, gender: str) -> str:
        if n == 100:
            return "cem"
        hundreds, rest = divmod(n, 100)
        parts = [_HUNDREDS[hundreds][:-2] + "as" if gender == "f" and hundreds > 1 else _HUNDREDS[hundreds]] if hundreds else []
        if rest >= 20:
            parts.append(_TENS[rest // 10])
            rest %= 10
        if rest:
            parts.append({1: "uma", 2: "duas"}.get(rest, _LOW[rest]) if gender == "f" else _LOW[rest])
        return " e ".join(parts)

    if value == 0:
        return "zero"
    parts, groups = [], []
    while value:
        value, group = divmod(value, 1000)
        groups.append(group)
    for n in range(len(groups) - 1, -1, -1):
        if not groups[n]:
            continue
        if n == 0:
            words = small(groups[0], gender)
        elif n == 1:
            words = "mil" if groups[1] == 1 else small(groups[1], gender) + " mil"
        else:
            words = small(groups[n], "m") + " " + SCALES[n - 2].split()[groups[n] > 1]
        last = not any(groups[:n])
        if parts:
            parts.append("e" if last and (groups[n] < 100 or groups[n] % 100 == 0) else "")
        parts.append(words)
    return " ".join(part for part in parts if part)
