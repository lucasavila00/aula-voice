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
from .inflect import derive, inflect
from .symbols import STRESS, normalize_ipa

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
}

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
                forms = [(form["word"], ALTERNATIVE) for sense in senses for form in sense.get("alt_of", [])
                         if "alternative" in sense.get("tags", []) and " " not in form["word"]]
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
            derived = []
            for base, tags in forms:
                bases = {variants[0]: None for variants in own.get((base, pos), [])}
                derived += [d for b in bases if (d := b if tags == ALTERNATIVE else inflect(base, b, word, set(tags)))]
            derived = list(dict.fromkeys(derived))
            if found and derived:
                counts["rule agrees" if any(same_but_stress(d, f) for d in derived for f in found)
                       else "rule differs"] += 1
            if found:
                readings.append((pos, found, gloss))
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


def load(data: Path) -> dict[str, dict]:
    with (data / "dictionary.jsonl").open(encoding="utf-8") as stream:
        return {row["word"]: row for row in map(json.loads, stream)}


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
