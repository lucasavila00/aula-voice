"""The English word list of the G2P: `<data>/dictionary.jsonl`, one word per line.

    .venv/bin/python -m aula_voice.g2p.words --data <data folder>

Two sources give the pronunciations:

- Britfone: 16,000 common words in one British transcription. Where a word has one reading, it is the first choice.
- English Wiktionary, as wiktextract parses it (kaikki.org): the other words, and the readings of each heteronym.
  Many editors wrote it, so it has free variants ("data") that Britfone settles for the common words.

WikiPron comes from the same Wiktionary pages, but it drops the stress marks, the part of speech and the reading
of each heteronym, so it is only a check here.

A line is `{"word", "readings": [{"ipa", "pos", "gloss"}], "sure", "derived"}`. A word with one reading has one
pronunciation in every sentence. A word with more is a heteronym ("read", "lead"). `sure` is false when the
dictionary has another reading whose British pronunciation it does not give. `derived` is true for a word that
only a suffix rule gives ("cupless"): it may not exist.
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..data.pins import file_sha256
from .inflect import add_s, derive, inflect, regular_forms
from .symbols import STRESS, normalize_ipa, one_main_stress, well_formed

# (address, SHA-256, license). kaikki.org and Tatoeba replace their files, so the copy on disk is the pin.
SOURCES = {
    "kaikki-English.jsonl.gz": (
        "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl.gz",
        "4d03b6cba283744756c57ff661c2c6cbfe34fcf8ff513a966576cf7d97e91a99", "CC BY-SA 4.0 and GFDL (Wiktionary)"),
    "britfone.main.3.0.1.csv": (
        "https://raw.githubusercontent.com/JoseLlarena/Britfone/1062be14adc96c358f2087ac5449d72130c7a6f4/"
        "britfone.main.3.0.1.csv",
        "59f197e98520856d1cc88e380beb54e4314d8712efc4d588b6778819c502d920", "MIT (Britfone)"),
    "eng_latn_uk_broad.tsv": (
        "https://raw.githubusercontent.com/CUNY-CL/wikipron/d282e848a211ea31cfd730f0ced8bc8cdab9e83d/"
        "data/scrape/tsv/eng_latn_uk_broad.tsv",
        "f8ca476aa2e96cb22cafbf9099d689b5902a9d321579055081909b2eeafa1b8d", "CC BY-SA 4.0 and GFDL (Wiktionary)"),
    "tatoeba-eng.tsv.bz2": (
        "https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2",
        "3de4dfae557e97f78f579501f465af0623981aa51bcc56254277196c7258c347", "CC BY 2.0 FR (Tatoeba)"),
    "cv17-en-validated-sentences.tsv": (
        "https://huggingface.co/datasets/fsicoli/common_voice_17_0/resolve/"
        "8262c16bf297c87a9cd88c51997c4758ed7a8ba2/transcript/en/validated_sentences.tsv",
        "822008f030ad0bb0a60b0a03a63ce57e65ef412783d7fa3bf0c88be521cb504c", "CC0 (Common Voice 17)"),
    "gb_gold.json": (
        "https://raw.githubusercontent.com/lucasavila00/aula/d92f88ffa8c57914c0214491932cf1aea970f0c4/"
        "crates/aula-voice-g2p/data/gb_gold.json",
        "29e62f4b60261c88f7f3c2c7811ca3825978948090b72d2b27d565b729282f71", "Apache 2.0 (misaki)"),
    "gb_silver.json": (
        "https://raw.githubusercontent.com/lucasavila00/aula/d92f88ffa8c57914c0214491932cf1aea970f0c4/"
        "crates/aula-voice-g2p/data/gb_silver.json",
        "48131e2d92ccc41655f4543e87e0f938e71463eb5a54be7f0693bb712ebb6bce", "Apache 2.0 (misaki)"),
}

HAND_LISTS = Path(__file__).resolve().parents[3] / "texts" / "g2p"
RP, UK, GA = "Received-Pronunciation", "UK", "General-American"
# Labels that name no accent.
_NO_ACCENT = {"stressed", "standard", "common", "usually", "also", "often", "sometimes", "careful-style", "phoneme",
              "letter", "name"}
# A pronunciation with one of these labels is not the narrator's.
_NOT_OURS = {"obsolete", "dated", "archaic", "nonstandard", "dialectal", "proscribed", "rare", "uncommon", "unstressed",
             "Early", "Modern", "historical", "humorous", "Conservative-RP", "error", "colloquial", "informal"}
# "UK" with one of these is a regional accent.
_REGIONS = {"Northern-England", "Northumbria", "Southern", "Midlands", "Cockney", "Wales", "Scotland", "Northern-Ireland",
            "Multicultural-London-English", "London", "Yorkshire", "Lancashire", "Estuary-English", "Bristol"}
_FINE_NOTES = {"non-rhotic", "strong form", "stressed form", "weak vowel merger", "weak vowel distinction",
               "without t-flapping", "trap–bath split", "foot–strut split", "bad–lad split", "toe–tow merger",
               "horse–hoarse merger", "happy-tensing", "ng-coalescence", "without /æ/ raising",
               "yod-coalescence", "pane–pain merger", "wine–whine merger", "non-yod-coalescence", "pour–poor merger"}
# Where an American pronunciation does not give the British one: TRAP or BATH, a merger before r, a weak t.
_AMERICAN = re.compile("æ(?:[fsθ]|n[sʧt]|mpl)|[æɛɪʌʊ]ɹ|ɜːɹ|ɾ")


def _american_only(word: str, ipa: str) -> bool:
    return bool(_AMERICAN.search(ipa) or re.search("[tdnszlθ]ˈ?uː", ipa) and re.search("u|ew", word))
# An entry with only these senses does not make a word a heteronym.
_RARE_SENSES = {"obsolete", "archaic", "misspelling", "abbreviation", "initialism", "acronym", "pronunciation-spelling",
                "dialectal", "historical", "rare", "Scotland", "Ireland", "Northern-England", "slang", "nonstandard",
                "US", "Australia", "India", "South-Africa", "Internet", "dated"}
# Words with a second reading that running text does not have ("a river" is not "one who rives"). Reviewed by hand,
# from the heteronyms that are most frequent in the sentences. The reading of Britfone stays, else the first one.
ONE_READING = set("""
Abe absent affect affects Albanian analyses apply Archie ate Ava Bangor bathed bathing Batman Brazil breathed
candidate Canton cashier cave cello certificate China choral closer clothed code comb combines comes commune congress
conserve cosmos da dedicate Delhi demos den dig discount dive document documents dominate envied evening experiment
financing fine frequent fungi gender give goggles gravely grind Guide Gus heavy hinder illegitimate intricate irony
jagged Jung Karen kite Laos laser laureate leading legitimate lied liver longer loss low lower lowering Macon Maine
Manor mare Marian Mary merchandise misled mole more More moth mouth mow naked net Nissan none number one outside
overdose pace parade passage Pauline pension periodic Persian phases piano prayer prime process prostate prove putting
quite raven re real really recite recited recounted recounts recover recreation refer refers release releases repair
repairs replicate represent representation resented resign resigning resolve resort resorted resting river rose routed
routing rugged sake Sami says second secretive segment segments sew sewer shaken shower sin singer singers skier
skiers skies slavery son spread spreading stage staged stainless starboard stingy supply supposed swinging Tai tales
taxes terminate texted thou tier tiers ton tower Vegas Versailles versus viola waits wicked windy won
""".split())
_NOT_WORDS = {"prefix", "suffix", "infix", "interfix", "circumfix", "affix", "character", "symbol", "punct",
              "combining_form"}


def source(data: Path, name: str) -> Path:
    """A source file in `<data>/sources`, checked against its pin."""
    url, sha, _ = SOURCES[name]
    path = data / "sources" / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. It came from {url}")
    if file_sha256(path) != sha:
        raise SystemExit(f"{path} is not the pinned file (SHA-256 {sha})")
    return path


def _accent(sound: dict) -> int | None:
    """0 for Received Pronunciation, 1 for UK, 2 for no accent label, 3 for American, None for the others."""
    tags, note = set(sound.get("tags", [])) - _NO_ACCENT, sound.get("note", "")
    if tags & _NOT_OURS or re.search("weak form|unstressed|without the trap|Early Modern|fronting|smoothing|(?<!without )/æ/ raising|also", note):
        return None
    labels = {part.strip() for part in re.split("[,;]", note)}
    if RP in tags or "Received Pronunciation" in labels:
        return 0
    if UK in tags and not tags & _REGIONS and (not note or labels & _FINE_NOTES):
        return 1
    if not tags and "UK" in labels and "Ottawa Valley" not in labels:
        return 1
    if not tags and labels <= _FINE_NOTES | {""}:
        return 2
    return 3 if tags & {GA, "US"} else None


def _old(word: str, ipa: str) -> bool:
    """An older or a merged variant, which Wiktionary often lists first: /ɔːf/ "off", /ʤuːs/ of "produce"."""
    return bool(re.search("ɔː(?:[fsθ]|lv)", ipa) and not re.search("[ao]u|aw|or|al|oa", word)
                or re.search("ʤˈuː|ʧˈuː", ipa) and re.search("du|tu|dew|dua", word))


def british(word: str, sounds: list[dict]) -> list[str]:
    """The British pronunciations of one entry in our symbols, the best first. An entry with no accent label
    counts when it has no sound that differs between the accents (`normalize_ipa`). An American one counts
    only when there is no other, and no sound of it differs."""
    ranked = []
    for order, sound in enumerate(sounds):
        accent = _accent(sound) if "ipa" in sound else None
        if accent is None:
            continue
        written = re.match(r"/[^/]+/|\[[^\]]+\]", sound["ipa"])
        ipa = normalize_ipa(written.group(0), british=accent < 2) if written else None
        if ipa and not (accent == 3 and _american_only(word.lower(), ipa)):
            ranked.append(((accent == 3, written.group(0)[0] == "[", _old(word.lower(), ipa), accent, order), ipa))
    best = [ipa for rank, ipa in sorted(ranked) if not rank[0]] or [ipa for _, ipa in sorted(ranked)]
    return list(dict.fromkeys(best))


ALTERNATIVE = frozenset()


def read_entries(path: Path):
    """(word, part of speech, sounds, form of, gloss, rare) for each entry that is one word. An alternative
    spelling ("colour") is a form of the main one, with no tags."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line)
            word = entry["word"].replace("’", "'")
            if entry.get("pos") in _NOT_WORDS or " " in word or not any(c.isalpha() for c in word):
                continue
            senses = entry.get("senses") or [{}]
            forms = [(form["word"], frozenset(sense.get("tags", []))) for sense in senses
                     for form in sense.get("form_of", [])]
            if not forms:
                # Only the first word: "Ridgeway" is an alternative of "Ridgway, Colorado". A plural has other sounds ("Prairies").
                forms = [(form["word"], ALTERNATIVE) for sense in senses for form in sense.get("alt_of", [])[:1]
                         if "alternative" in sense.get("tags", []) and " " not in form["word"] and form["word"] != word + "s"]
            gloss = next((g for sense in senses for g in sense.get("glosses", [])[-1:]), "")
            rare = all(set(sense.get("tags", [])) & _RARE_SENSES for sense in senses)
            yield word, entry["pos"], entry.get("sounds", []), forms, gloss, rare


def same_but_stress(a: str, b: str) -> bool:
    return a.replace("ˌ", "") == b.replace("ˌ", "")


def merge(entries: list[tuple[str, list[str], str]]) -> list[dict]:
    """The readings of a word from (part of speech, variants, gloss) of its entries. Entries that share a variant
    have the same pronunciation: the editors only wrote the variants in another order."""
    groups: list[dict] = []
    for pos, variants, gloss in entries:
        for group in groups:
            shared = [v for v in group["variants"] if any(same_but_stress(v, w) for w in variants)]
            if shared:
                group["variants"] = shared
                break
        else:
            group = {"variants": variants, "pos": [], "gloss": []}
            groups.append(group)
        group["pos"].append(pos)
        group["gloss"].append(gloss)
    return [{"ipa": g["variants"][0], "pos": sorted(set(g["pos"])), "gloss": g["gloss"][0][:120]} for g in groups]


# Common words where Britfone gives the unusual form ("sometimes" with no strong first syllable).
_NOT_BRITFONE = {"sometimes", "anyone"}


def read_britfone(path: Path) -> dict[str, list[str]]:
    """The pronunciations of each word, in lower case."""
    out = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        word, sounds = line.split(", ", 1)
        ipa = normalize_ipa("/" + sounds.replace(" ", "") + "/")
        word = re.sub(r"\(\d+\)$", "", word).lower()
        if ipa and word not in _NOT_BRITFONE:
            out[word].append(ipa)
    return out


# misaki's letters in the symbols here.
_MISAKI = str.maketrans({"A": "eɪ", "I": "aɪ", "W": "aʊ", "Y": "ɔɪ", "Q": "əʊ", "O": "əʊ", "ᵊ": "ə", "a": "æ"})


def read_misaki(data: Path) -> dict[str, str]:
    """The words of misaki's two British lists that have one pronunciation. The list that a person checked is first."""
    out = {}
    for name in ("gb_silver.json", "gb_gold.json"):
        for word, sounds in json.loads(source(data, name).read_text(encoding="utf-8")).items():
            ipa = normalize_ipa(f"/{sounds.translate(_MISAKI)}/") if isinstance(sounds, str) else None
            if ipa:
                out[word] = ipa
    return out


# American spellings and the British ones.
_AMERICAN_SPELLING = (("or(?=s?$|ed$|ing|hood|able|ful|ite)", "our"), ("er(?=s?$)", "re"), ("iz(?=e|ing|ation)", "is"), ("yz", "ys"),
                      ("(?<=[ea])l(?=ed$|ing$|ers?$)", "ll"), ("ense(?=s?$)", "ence"), ("elry", "ellery"), ("mold", "mould"),
                      ("plow", "plough"), ("is(?=ed$|es?$|ing$|ation)", "iz"))


def other_spelling(word: str, dictionary: dict) -> str | None:
    """The sounds of an American spelling ("kilometers") from the British one, or the other way."""
    for old, new in _AMERICAN_SPELLING:
        for match in re.finditer(old, word):
            if ipa := one_reading(word[: match.start()] + new + word[match.end() :], dictionary):
                return ipa
    return None


def joined(word: str, dictionary: dict) -> str | None:
    """The sounds of a word that is two known words ("songwriter"). It needs a second source: "tri-cot" is wrong."""
    parts = [(word[:n], word[n:]) for n in range(3, len(word) - 2)]
    for first, last in sorted(parts, key=lambda pair: abs(len(pair[0]) - len(pair[1]))):
        a, b = one_reading(first, dictionary), one_reading(last, dictionary)
        if a and b and "ˈ" in b and not dictionary[last]["derived"]:
            return a + b.replace("ˌ", "").replace("ˈ", "ˌ")
    return None


def one_reading(word: str, dictionary: dict) -> str | None:
    entry = dictionary.get(word)
    return entry["readings"][0]["ipa"] if entry and entry["sure"] and len(entry["readings"]) == 1 else None


def alike(a: str, b: str) -> bool:
    """Two ways to write one pronunciation: they differ only in secondary stress and in unstressed vowels."""
    a, b = (re.sub("(?<!ˈ)[əɪiʊuɛæʌ]", "ə", re.sub("[ˌːj]", "", x)) for x in (a, b))
    return a == b


def settle(word: str, entries: list[tuple], preferred: list[str]) -> list[tuple]:
    """The entries of `word` with Britfone's transcription. When all entries have one reading, it takes the
    place of the variants. A heteronym keeps its readings, and only a reading that is `alike` changes."""
    if not preferred:
        return entries
    known = [e for e in entries if e[1]]
    one = len(preferred) == 1 and (len(merge([(e[0], e[1], "") for e in known if not e[4]])) < 2 or word in ONE_READING)
    out = []
    for pos, found, forms, gloss, rare, has_ipa in entries:
        if one and (found or not known):
            found = preferred
        elif found:
            found = [p for p in preferred if any(alike(p, f) for f in found[:1])][:1] or found
        out.append((pos, found, forms, gloss, rare, has_ipa))
    return out


def build(path: Path, britfone: dict[str, list[str]]) -> tuple[dict[str, dict], Counter]:
    counts: Counter = Counter()
    own: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    words: dict[str, list] = defaultdict(list)
    for word, pos, sounds, forms, gloss, rare in read_entries(path):
        found = british(word, sounds)
        has_ipa = any("ipa" in s for s in sounds)
        counts["entries"] += 1
        counts["entries with a British pronunciation"] += bool(found)
        counts["entries with IPA but no usable British one"] += has_ipa and not found
        words[word].append((pos, found, forms, gloss, rare, has_ipa))
    for word in britfone.keys() - words.keys() - {w.lower() for w in words}:
        words[word].append(("", britfone[word], [], "", False, False))
    for word, entries in words.items():
        # A name does not take the transcription of a common word with the same letters ("Reading").
        if word.islower() or word.lower() not in words:
            entries[:] = settle(word, entries, britfone.get(word.lower(), []))
        for pos, found, _, _, rare, _ in entries:
            if found and not rare:
                own[word, pos].append(found)
    for word, entries in words.items():
        for pos, found, forms, _, rare, has_ipa in entries:
            if not has_ipa and not rare and (word, pos) not in own:
                own[word, pos] = [v for base, tags in forms if tags == ALTERNATIVE for v in own.get((base, pos), [])]
    derivations = set()
    for word, sounds in list(derive(own)):
        found = {v for variants in own.get((word, "adv"), []) + own.get((word, "noun"), []) for v in variants}
        if found:
            counts["suffix agrees" if any(same_but_stress(sounds, f) for f in found) else "suffix differs"] += 1
        elif not any(has_ipa for *_, has_ipa in words.get(word, [])):
            words[word].append(("adv" if word.endswith("ly") else "noun", [sounds], [], "", False, False))
            derivations.add(word)
            counts["words from a suffix"] += 1
    dictionary = {}
    for word, entries in words.items():
        readings, sure, inflected = [], True, False
        common = [e for e in entries if not e[4]] or entries
        for pos, found, forms, gloss, _, has_ipa in common:
            derived, regular = [], []
            for base, tags in forms:
                bases = {variants[0]: None for variants in own.get((base, pos), [])}
                made = [d for b in bases if (d := b if tags == ALTERNATIVE else inflect(base, b, word, set(tags)))]
                derived += made
                regular += made if tags != ALTERNATIVE else []
            derived = list(dict.fromkeys(derived))
            if found and derived:
                counts["rule agrees" if any(same_but_stress(d, f) for d in derived for f in found)
                       else "rule differs"] += 1
            if found:
                # "lanterns" with /s/: the last sound of a regular form follows the rule.
                ends = {d[:-1]: d for d in regular if d[-1] in "sz" and not d.endswith("ɪz")}
                readings.append((pos, [ends.get(f[:-1], f) if f[-1] in "sz" else f for f in found], gloss))
            elif derived:
                readings += [(pos, [d], gloss) for d in derived]
                inflected = True
            elif has_ipa:
                sure = False
        if readings:
            merged = merge(readings)
            if word in ONE_READING:
                best = [r for r in merged if r["ipa"] in britfone.get(word.lower(), [])] or merged
                merged, sure = best[:1], True
            dictionary[word] = {"word": word, "readings": merged, "sure": sure, "derived": word in derivations}
            counts["words"] += 1
            counts["words from a rule only"] += inflected and not any(e[1] for e in common)
            counts["heteronyms"] += len(merged) > 1
            counts["words with a reading that is not known"] += not sure
    return dictionary, counts


LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "ˈeɪ bˈiː sˈiː dˈiː ˈiː ˈɛf ʤˈiː ˈeɪʧ ˈaɪ ʤˈeɪ kˈeɪ ˈɛl ˈɛm ˈɛn ˈəʊ pˈiː kjˈuː ˈɑː ˈɛs tˈiː jˈuː vˈiː dˈʌbəljuː "
    "ˈɛks wˈaɪ zˈɛd").split(), strict=True))


def spell(letters: str) -> str:
    """The names of the letters as one word, with the main stress on the last one."""
    *first, last = (LETTERS[c] for c in letters.upper())
    return "".join(first).replace("ˈ", "ˌ") + last


def read_hand() -> dict[str, list[tuple[str, str]]]:
    """The words of `texts/g2p/`, each with the pronunciations that a person chose: [(phonemes, kind)]."""
    out = defaultdict(list)
    for name in ("words_en", "one_reading_en"):
        for line in (HAND_LISTS / f"{name}.tsv").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                word, ipa, kind = line.split("\t")[:3]
                out[word].append((spell(word.strip(".")) if ipa == "letters" else ipa, kind))
    return dict(out)


_FORMS = {"s": ({"plural"}, {"noun", "verb", "name"}), "ed": ({"past"}, {"verb", "adj"}), "ing": ({"gerund"}, {"verb"})}


def _forms(word: str, readings: list[dict], dictionary: dict) -> dict[str, list[dict]]:
    """The regular forms of `word` in the dictionary (-s, -ed, -ing), with the sounds that follow from `readings`."""
    out = {}
    for ending, spellings in regular_forms(word).items():
        tags, parts = _FORMS[ending]
        bases = [r for r in readings if len(readings) == 1 or set(r["pos"]) & (parts - {"adj"})]
        for form in dictionary.keys() & set(spellings):
            old = dictionary[form]["readings"]
            new = [{**(old[0] if len(bases) == 1 else r), "ipa": ipa} for r in bases if (ipa := inflect(word, r["ipa"], form, tags))]
            if new and len(old) <= len(new) and all(set(r["pos"]) & parts for r in old):
                out[form] = new
    return out


def load(data: Path) -> dict[str, dict]:
    """The dictionary, with the words of `texts/g2p/` in place of its own."""
    with (data / "dictionary.jsonl").open(encoding="utf-8") as stream:
        out = {row["word"]: row for row in map(json.loads, stream)}
    more = data / "names.jsonl"  # scripts/g2p_label.py makes it: the names and words where two sources agree
    for row in map(json.loads, more.read_text(encoding="utf-8").splitlines() if more.exists() else ()):
        out.setdefault(row["word"], {"word": row["word"], "readings": [{"ipa": row["ipa"], "pos": ["name"], "gloss": ""}],
                                     "sure": True, "derived": False, "second": True})
    for word, entry in list(out.items()):
        readings = [{**r, "ipa": one_main_stress(r["ipa"])} for r in entry["readings"] if r["ipa"]]
        if all(well_formed(part) for r in readings for part in r["ipa"].split()):
            out[word] = {**entry, "readings": readings}
        else:
            del out[word]
    known, hand = set(out), read_hand()
    for word, chosen in hand.items():
        old = {r["ipa"]: r for r in out[word]["readings"]} if word in out else {}
        if len(chosen) > 1:
            readings = [{"ipa": ipa, "pos": kind.split(), "gloss": ""} for ipa, kind in chosen]
        else:
            ipa, kind = chosen[0]
            readings = [old.get(ipa) or {"ipa": ipa, "pos": next(iter(old.values()))["pos"] if old else [], "gloss": ""}]
        entry = {"word": word, "readings": readings, "sure": True, "derived": False, "hand": True}
        out[word] = entry
        kind = chosen[0][1] if len(chosen) == 1 else ""
        if kind in ("tool", "word", "letters"):  # "github" in a web address, "ssh" in a command
            for form in {word.lower(), word.capitalize() if kind != "letters" else word.lower()} - known - {"it", "us"}:
                out[form] = {**entry, "word": form}
        if kind == "letters":
            out[word + "s"] = {**entry, "word": word + "s", "readings": [{"ipa": add_s(readings[0]["ipa"]), "pos": ["noun"], "gloss": ""}]}
        elif {kind for _, kind in chosen} & {"reading", "noun", "verb", "one"}:
            for form, sounds in _forms(word, readings, out).items():
                # A word of one_reading_en.tsv can have another form of the same spelling ("addict", "addicted").
                if form in known and form not in hand and (kind != "one" or sounds[0]["gloss"] == f"plural of {word}"):
                    out[form] = {**out[form], "readings": sounds, "sure": True, "hand": True}
    return out


def compare_wikipron(path: Path, dictionary: dict[str, dict]) -> Counter:
    """How many WikiPron words have the sounds of a reading here, stress aside."""
    listed = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        word, sounds = line.split("\t")
        ipa = normalize_ipa("/ˈ" + sounds.replace(" ", "") + "/")
        if ipa:
            listed[word].add(plain(ipa))
    result = Counter({"WikiPron words": len(listed)})
    for word, sounds in listed.items():
        ours = {plain(r["ipa"]) for r in dictionary[word]["readings"]} if word in dictionary else None
        result["not here" if ours is None else "same sounds" if ours & sounds else "other sounds"] += 1
    return result


def plain(ipa: str) -> str:
    """`ipa` without stress, and without the lengths that depend on the stress."""
    return ipa.translate({ord(c): None for c in STRESS + "ː"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    dictionary, counts = build(source(args.data, "kaikki-English.jsonl.gz"),
                               read_britfone(source(args.data, "britfone.main.3.0.1.csv")))
    with (args.data / "dictionary.jsonl").open("w", encoding="utf-8") as stream:
        for word in sorted(dictionary):
            stream.write(json.dumps(dictionary[word], ensure_ascii=False) + "\n")
    counts.update(compare_wikipron(source(args.data, "eng_latn_uk_broad.tsv"), dictionary))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
