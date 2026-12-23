"""The word list of Portuguese and Spanish: `<data>/dictionary.jsonl`, one word per line, as words.py makes for English.

    .venv/bin/python -m aula_voice.g2p.romance.dictionary --language pt-BR --data <data folder>

The spelling gives the possible pronunciations of a word (portuguese.py, spanish.py). English Wiktionary, as wiktextract
parses it (kaikki.org), says which one is right, and it has the words that do not follow the spelling. It has the grammar
of each form too ("comprou" is a past of "comprar"), so a form with no transcription gets the sounds that its base word
gives. The words of lists.py take the place of all others.

A line is `{"word", "readings": [{"ipa", "pos", "gloss"}], "sure", "gender", "options"}`. `sure` is false when nothing says
which of the `options` is right.
"""

import argparse
import gzip
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from . import lists, portuguese, spanish
from .corpora import frequencies, source

MODULES = {module.CODE: module for module in (portuguese, spanish)}
KAIKKI = {"pt-BR": "kaikki-Portuguese.jsonl.gz", "es-419": "kaikki-Spanish.jsonl.gz"}
_BRAZIL = {"Brazil", "São-Paulo"}
_NOT_WORDS = {"prefix", "suffix", "infix", "interfix", "circumfix", "affix", "character", "symbol", "punct", "combining_form"}
_NOT_OURS = {"obsolete", "dated", "archaic", "nonstandard", "dialectal", "proscribed", "rare", "uncommon", "unstressed", "Early", "Spain",
             "Argentina", "Uruguay", "Andalusia", "Canary-Islands", "Caribbean", "Chile", "informal", "colloquial"}
_RARE_SENSES = {"obsolete", "archaic", "misspelling", "abbreviation", "initialism", "acronym", "pronunciation-spelling", "dialectal", "historical",
                "rare", "slang", "nonstandard", "Internet", "dated", "Portugal", "Spain", "letter", "Azores", "Mozambique", "Angola", "regional", "uncommon"}


_FORM = re.compile(r"^((?:[\w/-]+ )*(?:indicative|subjunctive|imperative|participle|singular|plural|infinitive|gerund)) of ([^\W\d_]+)")


def plain(word: str) -> str:
    """`word` with no accents."""
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def read_entries(path: Path, brazil: bool):
    """(word, part of speech, transcriptions, forms, gloss, rare, gender) for each entry that is one word."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            word = entry["word"].replace("’", "'")
            if entry.get("pos") in _NOT_WORDS or not re.fullmatch(r"[^\W\d_]+", word):
                continue
            senses = entry.get("senses") or [{}]
            forms = [(form["word"], frozenset(sense.get("tags", []))) for sense in senses for form in sense.get("form_of", [])]
            gloss = next((g for sense in senses for g in sense.get("glosses", [])[-1:]), "")
            if not forms and (match := _FORM.search(gloss)):  # "third-person plural preterite/pluperfect indicative of aprender"
                forms = [(match[2], frozenset(re.findall("[a-z-]+", match[1])))]
            rare = all(set(sense.get("tags", [])) & _RARE_SENSES for sense in senses)
            sounds = [s["ipa"] for s in entry.get("sounds", []) if "ipa" in s and not set(s.get("tags", [])) & _NOT_OURS
                      and (not brazil or set(s.get("tags", [])) & _BRAZIL or not s.get("tags") and not s.get("note"))]
            given = {str(v)[0] for h in entry.get("head_templates", []) for k, v in h.get("args", {}).items() if k in ("1", "g", "g2") and str(v)[:1] in ("m", "f")
                     and str(v).split("-")[0] in ("m", "f", "mf", "mfbysense", "mfequiv")}  # "habitante" is masculine when nothing says more
            tags = {t for sense in senses for t in sense.get("tags", [])} & {"masculine", "feminine"}
            both = given or {t[0] for t in tags}
            yield word, entry["pos"], sounds, forms, gloss, rare, both.pop() if len(both) == 1 and entry["pos"] in ("noun", "name") else ""


def pick(word: str, found: list[str], module) -> str | None:
    """The pronunciation of an entry: that of the spelling which Wiktionary has too, else that of Wiktionary."""
    for same in (module.key, module.loose_key):
        options: dict[str, str] = {}
        for option in module.read(word):
            options.setdefault(same(option), option)
        for ipa in found:
            if (option := options.get(same(ipa))) is not None:
                return option
    return found[0] if found else None


def build(path: Path, module, frequency: Counter) -> tuple[dict[str, dict], Counter]:
    counts: Counter = Counter()
    entries = defaultdict(list)
    own: dict[tuple[str, str], list[str]] = defaultdict(list)
    for word, pos, sounds, forms, gloss, rare, gender in read_entries(path, module is portuguese):
        found = list(dict.fromkeys(module.mend(word, ipa) for s in sounds if (ipa := module.normalize_ipa(s))))
        ipa = pick(word, found, module)
        if ipa is None and not forms and module.native(word):
            ipa = module.usual(word, pos, module.read(word))
            counts["base words from the spelling"] += ipa is not None
        entries[word].append((pos, ipa, forms, gloss, rare, gender, bool(found)))
        if ipa and (not forms or found):
            own[word, pos].append(ipa)
    bases = defaultdict(set)
    for word, pos in own:
        if pos in _BASES and word.islower():
            bases[plain(word)].add(word)
    known: dict[str, tuple[dict, bool]] = {}
    for _ in range(2):  # a form can be a form of a form: "guiados" of "guiado" of "guiar"
        for word, items in entries.items():
            known[word] = readings, _ = _readings(word, [e for e in items if not e[4]] or items, module, own, bases, frequency)
            for sounds, reading in readings.items():
                for pos in reading["pos"]:
                    if sounds not in own[word, pos]:
                        own[word, pos].append(sounds)
    dictionary = {}
    for word, items in entries.items():
        readings, unknown = known[word]
        genders = {e[5] for e in items if e[5] and not e[4]}
        if len(genders) != 1:  # "casas" has the gender of "casa"
            genders = {e[5] for _, _, forms, *_ in items for base, _ in forms for e in entries.get(base, []) if e[5] and not e[4]}
        row = {"word": word, "readings": list(readings.values()), "sure": bool(readings), "gender": genders.pop() if len(genders) == 1 else ""}
        if not readings:
            row["options"] = module.read(word)
        dictionary[word] = row
        counts["words"] += 1
        counts["words with more than one pronunciation"] += len(readings) > 1
        counts["words with no certain pronunciation"] += not readings
        counts["words with an entry that is not known"] += unknown and bool(readings)
    return dictionary, counts


_BASES = ("adj", "noun", "adv", "num", "pron")


def _readings(word: str, items: list, module, own: dict, bases: dict, frequency: Counter) -> tuple[dict[str, dict], bool]:
    """The pronunciations of a word from its entries, and true when one entry gives none."""
    readings: dict[str, dict] = {}
    unknown, ending = False, module.suffixed(word)
    for pos, ipa, forms, gloss, _, _, has_ipa in items:
        found = [ipa] if ipa else []
        if ending:
            derived = {module.join(b.replace("ˌ", "").replace("ˈ", "ˌ"), ending[1]) + ending[1] for w in bases[plain(ending[0])] for p in _BASES for b in own.get((w, p), [])}
            if len(derived) == 1:
                found, has_ipa = [*derived], True
        if forms and not has_ipa:
            given = [module.inflect(word, base, sounds, pos, set(tags)) for base, tags in forms for sounds in list(own.get((base, pos), []))
                     if pos != "verb" or frequency[base] or len(items) == 1]
            found = list(dict.fromkeys(module.mend(word, d) for d in given if d))
            if not found:
                one = module.usual(word, pos, module.read(word)) if module.native(word) else None
                found = [one] if one else []
                unknown |= not found and (pos != "verb" or any(frequency[b] for b, _ in forms))
        elif not found:
            unknown = True
        for sounds in found:
            reading = readings.setdefault(sounds, {"ipa": sounds, "pos": [], "gloss": gloss[:120]})
            if pos not in reading["pos"]:
                reading["pos"].append(pos)
    return readings, unknown


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", choices=MODULES, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    module = MODULES[args.language]
    frequency = frequencies(args.data, args.language)
    dictionary, counts = build(source(args.data, KAIKKI[args.language]), module, frequency)
    chosen = lists.words(module)
    chosen = {word: entry for word, entry in lists.plurals(chosen, module).items() if word in dictionary or frequency[word]} | chosen
    for word, entry in chosen.items():
        entry["gender"] = dictionary.get(word, {}).get("gender", "")
    dictionary.update(chosen)
    counts["words of texts/g2p"] = len(chosen)
    with (args.data / "dictionary.jsonl").open("w", encoding="utf-8") as stream:
        for word in sorted(dictionary):
            stream.write(json.dumps(dictionary[word], ensure_ascii=False) + "\n")
    print(json.dumps(counts, indent=1))


def load(data: Path) -> dict[str, dict]:
    with (data / "dictionary.jsonl").open(encoding="utf-8") as stream:
        return {row["word"]: row for row in map(json.loads, stream)}


if __name__ == "__main__":
    main()
