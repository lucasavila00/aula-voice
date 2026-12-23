"""The pronunciation of a regular English inflection, by rule.

Wiktionary often gives no IPA for a plural or a verb form, and running text is full of them. The endings
-s, -ed, -ing, -er and -est are regular when the spelling is, and so are -ly, -ness, -less and -ship. `python -m aula_voice.g2p.words` prints how
often these rules agree with the dictionary on the forms that it does have.
"""

import re

_SIBILANT, _DULL = "szʃʒʧʤ", "ptkfθ"


def _ending(base: str, form: str, endings: tuple[str, ...]) -> bool:
    """`form` is `base` and one of `endings`, with the regular changes of spelling."""
    stems = {base, base + base[-1]}
    if base.endswith("e"):
        stems.add(base[:-1])
    if re.search("[^aeiou]y$", base):
        stems.add(base[:-1] + "i")
    if base.endswith("ie"):
        stems.add(base[:-2] + "y")
    return any(form == stem + ending for stem in stems for ending in endings)


def regular_forms(base: str) -> dict[str, tuple[str, ...]]:
    """The regular spellings of `base` with -s, -ed and -ing: {"s": ("samples",), "ed": ("sampled",), "ing": ("sampling",)}."""
    if re.search("[^aeiou]y$", base):
        return {"s": (base[:-1] + "ies",), "ed": (base[:-1] + "ied",), "ing": (base + "ing",)}
    short = base[:-1] if re.search("[^eoy]e$", base) else base
    return {"s": (base + ("es" if re.search("(?:s|x|z|ch|sh)$", base) else "s"), *([base + "es"] if base.endswith("o") else [])),
            "ed": (short + "ed", base + base[-1] + "ed"), "ing": (short + "ing", base + base[-1] + "ing")}


def add_s(sounds: str) -> str:
    """The plural, the third person or the possessive of `sounds`."""
    return sounds + ("ɪz" if sounds[-1] in _SIBILANT else "s" if sounds[-1] in _DULL else "z")


def inflect(base: str, sounds: str, form: str, tags: set[str]) -> str | None:
    """The sounds of `form`, a regular inflection of `base`, or None when it is irregular."""
    link = "ɹ" if re.search("re?$", base) and not sounds.endswith("ɹ") else ""
    if "gerund" in tags or ("present" in tags and "participle" in tags):
        return sounds + link + "ɪŋ" if _ending(base, form, ("ing",)) else None
    if "past" in tags:
        if not _ending(base, form, ("ed", "d")):
            return None
        return sounds + ("ɪd" if sounds[-1] in "td" else "t" if sounds[-1] in _DULL + "sʃʧ" else "d")
    if "plural" in tags or "third-person" in tags or ("present" in tags and "singular" in tags):
        if not _ending(base, form, ("s", "es")) or ("plural" in tags and sounds[-1] == "θ") or base.endswith("house"):
            return None
        return add_s(sounds)
    if ("comparative" in tags or "superlative" in tags) and sounds[-1] != "ŋ":
        if _ending(base, form, ("er", "r")):
            return sounds + link + "ə"
        if _ending(base, form, ("est", "st")):
            return sounds + link + "ɪst"
    return None


_SUFFIXES = (("ly", "adj", "li"), ("ness", "adj", "nəs"), ("less", "noun", "ləs"), ("ship", "noun", "ʃɪp"))


def derive(own: dict[tuple[str, str], list[list[str]]]):
    """(word, sounds) for each regular derivation of a word with one pronunciation. The spelling must be the base
    and the suffix. `own` has the pronunciations of each (word, part of speech)."""
    for (base, pos), entries in list(own.items()):
        sounds = {variants[0] for variants in entries if variants}
        if len(sounds) != 1 or not base.isalpha() or not base.islower() or len(base) < 3:
            continue
        ipa = sounds.pop()
        for suffix, kind, ending in _SUFFIXES:
            if kind != pos or base.endswith(("y", "ly", "ic", "ll")):
                continue
            if suffix == "ly" and base.endswith("le"):
                if ipa.endswith("əl"):
                    yield base[:-1] + "y", ipa[:-2] + "li"
            else:
                yield base + suffix, ipa + ("i" if suffix == "ly" and ipa.endswith("l") else ending)
