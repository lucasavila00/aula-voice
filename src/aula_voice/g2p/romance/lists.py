"""The word lists that a person can change: `texts/g2p/words_<language>.tsv` and `readings_<language>.tsv`.

A line of the first is a word, how it sounds, and its group. The sound is a spelling of the same language: "browser" is
"bráuzer" in Portuguese. An e or an o with the stress needs its accent (é is open, ê is closed). A space parts two sounds of
one word: the last part has the main stress. `*` says that the letters are read by name ("API"). Phonemes with a ˈ are used as they are.

`readings_<language>.tsv` has the words with two pronunciations: word, sound, part of speech, meaning.
"""

import re
import unicodedata
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[4] / "texts" / "g2p"


def spell(letters: str, module) -> str:
    """The names of the letters as one word."""
    small = letters[-1:] == "s" and len(letters) > 1
    names = "".join(module.LETTERS[c] for c in (letters[:-1] if small else letters).upper()) + "s" * small
    return join_parts(names)


def join_parts(sounds: str) -> str:
    """One main stress, the last one."""
    return re.sub("ˈ(?=.*ˈ)", "ˌ", sounds)


def respell(sound: str, module) -> str:
    out = ""
    for part in sound.split():
        if "ˈ" in part:
            out += unicodedata.normalize("NFD", part)
            continue
        part = part.replace("tch", "ʧ").replace("dj", "ʤ")
        options = module.read(part)
        if not options or len(options) > 1 and not re.search("[xw]|[gq]u|nh|^y", part) and module.CODE == "pt-BR":
            raise ValueError(f"{sound!r} has no one way to read it: {options}")
        out += options[0]
    return join_parts(out)


def rows(name: str, module) -> list[list[str]]:
    lines = (FOLDER / f"{name}_{module.CODE}.tsv").read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines if line and line[0] != "#"]


def words(module) -> dict[str, dict]:
    """The entry of each word of the two lists."""
    out = {}
    for word, sound, group in rows("words", module):
        ipa = spell(word, module) if sound == "*" else respell(sound, module)
        out[word] = {"word": word, "readings": [{"ipa": ipa, "pos": ["name"] if group == "name" else [], "gloss": ""}], "sure": True, "hand": True, "group": group}
    for word, sound, pos, gloss in rows("readings", module):
        entry = out.setdefault(word, {"word": word, "readings": [], "sure": True, "hand": True, "group": "reading"})
        entry["readings"].append({"ipa": respell(sound, module), "pos": pos.split(", "), "gloss": gloss})
    return out


def plurals(chosen: dict[str, dict], module) -> dict[str, dict]:
    """The plural of each word of the lists that takes an s ("cache", "caches"), with the sounds of the singular."""
    groups = ("tool", "word") if module.CODE == "pt-BR" else ("tool",)  # a Spanish word can take -es: "marine", "marines"
    return {word + "s": {**entry, "word": word + "s", "group": "plural", "readings": [{**r, "ipa": r["ipa"] + "s"} for r in entry["readings"]]}
            for word, entry in chosen.items() if word.islower() and len(word) > 2 and word[-1] not in "sxz" and entry["group"] in groups
            and word not in module.OPEN_PLURAL and all(r["ipa"][-1] not in "sz" for r in entry["readings"])}
