"""The training data of the Portuguese and Spanish G2P, in the form of the English data (../data.py).

    .venv/bin/python -m aula_voice.g2p.romance.data --language pt-BR --data <data folder> --aula <aula clone>

It needs `<data>/dictionary.jsonl` (dictionary.py). The output is in `<data>/<language>/`, with the files that ../data.py
describes. The held-out sentences are in `<data>/tests/`: the first build makes them, and they stay the same in each new set.
The labels from Claude (`label/labelled.jsonl`, scripts/g2p_label_romance.py) come on top of the certain sentences.
"""

import argparse
import functools
import json
import multiprocessing
import random
import re
from collections import Counter
from pathlib import Path

from ...data.pins import file_sha256
from ...data.testset import TestSet, chapter_cues, normalize
from ..choice import STRESS, WORD, Shape
from ..data import (CAPITAL_WORDS, CAPITALS, COMMON, HELD_OUT_WORDS, MAX_CHARACTERS, SEED, TRAIN_SENTENCES, alphabet, bucket, capitals,
                    letter_rows, phoneme_tests, mark_corrected)
from ..model import fits
from ..front import inputs, whole
from . import corpora, dictionary, lists
from .frames import SLOT, SLOTS, Values, fill
from .sentences import Language, accented, label, letter_words, load, settle
from .sentences import rows as relabelled

ROOT = Path(__file__).resolve().parents[4]
OWN_TEXTS = ("aula_style", "aula_examples_style", "headings", "short_headings")
PROCESSES = 8
FILLS = 12  # the sentences of each frame
OWN_FILLS = 250  # each frame of `texts/g2p`
TEST_SENTENCES = 3000
HELD_OUT_NAMES = 25  # one name in this many
HELD_OUT_READINGS = 12  # one labelled sentence in this many is a test of the heteronyms
FEW = 20  # a word with fewer sentences has no copy in capitals
FAMILY = re.compile("(?<=..)[aeiou]+(ndo|nd[oa]s?|d[oa]s?|r|res|rem|ram|ron|ria[smn]?|mos|va[smn]?|ba[smn]?|ste|stes|steis|rei|rao|ra[sn]?|re[sn]?|sse[ms]?|[smnu])?$")


def symbols(module) -> list[str]:
    """What a slot of the model can give: a space, a mark, a consonant, or a vowel with its stress."""
    return [*" ", *dict.fromkeys(module.MARKS), *module.CONSONANTS, *(stress + vowel for stress in ("", *STRESS) for vowel in module.VOWELS)]


def family(word: str) -> str:
    """One key for a word and its regular forms, so that "gatos" is not held out while "gato" is trained."""
    return FAMILY.sub("", re.sub("mente$", "", dictionary.plain(word.lower())))


def folder(language: str) -> str:
    return "pt-br" if language == "pt-BR" else "es-419"


def own_texts(code: str):
    """The training texts of the voices in this repository, and each sentence of them."""
    for name in OWN_TEXTS:
        for line in (ROOT / "texts" / folder(code) / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                parts = re.split(r"(?<=[.!?])\s+", line)
                yield from ((("aula-style", part) for part in dict.fromkeys([line, *parts])))


def narration(aula: Path, code: str) -> list[str]:
    files = sorted((aula / "projects" / {"pt-BR": "pt-br", "es-419": "es"}[code]).glob("*/*.ts"))
    if not files:
        raise SystemExit(f"no chapter modules for {code} in {aula / 'projects'}")
    return [cue for path in files for cue in chapter_cues(path.read_text(encoding="utf-8"))]


def reviewed(name: str, language: Language) -> list[dict]:
    """The sentences of a list of `texts/g2p`, as aula gives them to the G2P, with their labels. A line is a sentence and the answer for
    each word that the rules do not decide: `word=sound`, as in lists.py."""
    lines, out = [(line + [""])[:2] for line in lists.rows(name, language.module)], []
    for (line, given), texts in zip(lines, inputs((line for line, _ in lines), language.module.CODE), strict=True):
        answers = {word: lists.respell(sound, language.module) for word, sound in re.findall(r"(\S+?)=(.*?)(?= \S+=|$)", given)}
        for text in texts:
            found = label(text, language)
            places = {n: answers.get(found.tokens[n].text) for _, n, _ in found.reasons}
            if None in places.values():
                raise ValueError(f"{name}: {line!r} has no answer for {[found.tokens[n].text for n in places if not places[n]]}")
            out.append({"text": text, "ipa": settle(found, places, language.module).ipa, "source": name})
    return out


_language: list[Language] = []


def _label(text: str) -> tuple[str | None, list]:
    """(phonemes, reasons)."""
    found = label(text, _language[0])
    return found.ipa, found.reasons


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def again(row: dict, language: Language) -> dict:
    """A held-out sentence with the label of today's rules and lists, or its own label where they do not decide."""
    return {**row, "ipa": label(row["text"], language).ipa or row["ipa"]}


def held_out(data: Path, certain: list, labelled: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """The held-out sentences of `<data>/tests/`. A set that is not there yet is made."""
    path = data / "tests"
    path.mkdir(exist_ok=True)
    if not (path / "sentences.jsonl").exists():
        rows = [{"text": t, "ipa": i, "source": s} for s, t, i in rng.sample(certain, len(certain)) if s != "aula-style" and len(t) > 12]
        write_rows(path / "sentences.jsonl", rows[:TEST_SENTENCES])
    if labelled and not (path / "heteronyms.jsonl").exists():
        write_rows(path / "heteronyms.jsonl", [row for row in labelled if row.get("heteronyms") and bucket(normalize(row["text"]), HELD_OUT_READINGS) == 0])
    return {name: read_rows(path / f"{name}.jsonl") for name in ("sentences", "heteronyms") if (path / f"{name}.jsonl").exists()}


def pronunciations(data: Path, code: str) -> dict[str, list[str]]:
    """The words with more than one pronunciation, for the model file (choice.py): those of `texts/g2p/readings_<language>.tsv`.
    A final s has two sounds in Portuguese."""
    module = dictionary.MODULES[code]
    out: dict[str, list[str]] = {}
    for word, entry in lists.words(module).items():
        if len(entry["readings"]) > 1:
            sounds = [module.local(word, r["ipa"]) for r in entry["readings"]]
            out[word] = list(dict.fromkeys(form for ipa in sounds for form in (ipa, module.join(ipa, "a"))))
    return out


def build(data: Path, code: str, aula: Path, before: Path | None = None, processes: int = PROCESSES) -> dict:
    language = load(data, code)
    module, words, step = language.module, language.words, relabelled(language)
    shape = Shape(symbols(module))
    cues = narration(aula, code)
    sets = {name: reviewed(name, language) for name in ("hard", "technical", "numbers")} | {name: step.test(phoneme_tests(name, code)) for name in ("letters", "corrections")}
    testset = TestSet(cues + [row["text"] for name in ("technical", "numbers") for row in sets[name]])
    counts: Counter = Counter()
    seen, kept, certain, unsure, frequency = set(), [], [], [], Counter()
    read = [*own_texts(code), *corpora.read_sentences(data, code)]
    for source, text in [(source, text) for (source, _), texts in zip(read, whole((raw for _, raw in read), code), strict=True) for text in texts]:
        counts[f"{source}: read"] += 1
        key = normalize(text) + text[-1:]
        if key in seen or len(text) > MAX_CHARACTERS:
            counts[f"{source}: repeat or too long"] += 1
            continue
        seen.add(key)
        kept.append((source, text))
    _language[:] = [language]  # the workers are forks, so they have it already
    with multiprocessing.get_context("fork").Pool(processes) as pool:
        for (source, text), (ipa, reasons) in zip(kept, pool.imap(_label, (t for _, t in kept), 1_000), strict=True):
            frequency.update(w.lower() for w in WORD.findall(text))
            if ipa is None:
                counts[f"{source}: not certain ({'+'.join(sorted({kind for kind, *_ in reasons}))})"] += 1
                unsure.append({"text": text, "source": source, "reasons": reasons})
            else:
                counts[f"{source}: certain"] += 1
                certain.append((source, text, ipa))

    rng = random.Random(SEED)
    out = data / code
    out.mkdir(exist_ok=True)
    labelled = read_rows(out / "label" / "labelled.jsonl")
    tests = {name: [again(row, language) if name == "sentences" else row for row in (accented(row, language) for row in step.test(rows))]
             for name, rows in held_out(data, certain, labelled, random.Random(SEED)).items()}
    never = {normalize(row["text"]) for rows in (*tests.values(), *sets.values()) for row in rows}

    # A word is held out with all its forms, in small letters and capitals. A family with a common word stays in the training.
    known = {family(word) for word, count in frequency.items() if count > COMMON} | {family(w) for w, e in words.items() if e.get("hand")}
    names = {w for w, e in words.items() if w.istitle() and w.lower() not in words}
    outside = {key for word in words if (key := family(word)) not in known and bucket(key, HELD_OUT_NAMES if word in names else HELD_OUT_WORDS) == 0}

    @functools.cache
    def held(word: str) -> bool:
        return family(word) in outside

    def usable(text: str) -> bool:
        return normalize(text) not in never and not testset.match(text) and not any(held(w) for w in WORD.findall(text))

    train, test_words, test_names = [], [], []
    for word, entry in words.items():
        if len(entry["readings"]) != 1 or word.isupper() and len(word) > 1 and not entry.get("hand"):  # the sources do not say how "HSI" is read
            counts["words: no one reading"] += 1
            continue
        row = {"text": word, "ipa": label(word, language).ipa, "source": "word"}
        if row["ipa"] is None:
            counts["words: no label alone"] += 1
        else:
            (train if not held(word) else test_names if word in names else test_words).append(row)
    train, test_words, test_names = map(step.stable, (train, test_words, test_names))
    counts["words: train"], counts["words: held out"], counts["names: held out"] = len(train), len(test_words), len(test_names)

    rng.shuffle(certain)
    several = {word for word, entry in words.items() if len(entry["readings"]) > 1}
    # First the sentences that the model learns most from: our own style, a heteronym, a question.
    certain.sort(key=lambda row: not (row[0] == "aula-style" or row[1].endswith("?") or any(w in several for w in WORD.findall(row[1]))))
    rows = []
    for source, text, ipa in certain:
        if len(rows) >= TRAIN_SENTENCES:
            counts["sentences: more than the limit"] += 1
        elif not usable(text):
            counts["sentences: a test has it, or a word of it"] += 1
        else:
            rows.append({"text": text, "ipa": ipa, "source": source})
    counts["sentences: train"] = len(rows)
    told = [accented(row, language) for row in step.through(labelled)[0]]
    more = [{"text": row["text"], "ipa": row["ipa"], "source": row["source"]} for row in told if usable(row["text"])]
    counts["labelled: train"], counts["labelled: not used"] = len(more), len(told) - len(more)
    rows += more
    common = {word for word, n in frequency.items() if n >= FEW}
    values = Values(sorted(w for w in common if 3 <= len(w) <= 9 and w.isascii() and w.isalpha() and len(language.find(w, False)) == 1 and w in words
                           and not held(w) and w not in module.WEAK and w not in module.HALF), language)
    frames = sorted({line.strip() for row in read_rows(out / "label" / "frame.answers.jsonl") for line in row["answer"].splitlines()
                     if (slots := set(SLOT.findall(line))) and slots <= SLOTS and line.count("{") == len(SLOT.findall(line))})
    own = [line[0] for line in lists.rows("frames", module)]
    made = fill([frame for group, times in ((frames, FILLS), (own, OWN_FILLS)) for frame in group for _ in range(times)], values, rng)
    made = [row for row in step.once(step.stable(made), [])[0] if usable(row["text"])]
    counts["technical: train"] = len(made)
    upper = capitals(rows, words, common, CAPITALS, rng, module.OTHER_IN_CAPITALS, str.isalpha)
    can = [row for row in train if row["text"].isalpha() and len(row["text"]) > 3 and row["text"].islower() and frequency[row["text"]]
           and row["text"].upper() not in words]
    upper += [{**row, "text": row["text"].upper()} for row in rng.sample(can, min(CAPITAL_WORDS, len(can)))]
    counts["capitals: train"] = len(upper)
    rows += made + step.stable(upper)
    groups = letter_rows("".join(module.LETTERS), letter_words(module), lambda letters: lists.spell(letters, module), usable, rng)
    counts["letters alone: train"] = len(groups)
    train += rows + groups
    counts["train: another label than before"] = mark_corrected(train, before)
    characters = alphabet(train, before)
    good = [row for row in train if shape.right(row["ipa"])]
    counts["train: malformed"] = len(train) - len(good)
    possible = [row for row in good if characters.issuperset(row["text"])]
    counts["train: rare character"] = len(good) - len(possible)
    train = [row for row in possible if fits(row["text"], row["ipa"])]
    counts["train: more symbols than slots"] = len(possible) - len(train)
    rng.shuffle(train)

    narrated = [{"text": text, "ipa": label(text, language).ipa, "source": "aula"} for texts in inputs(cues, code) for text in texts]
    counts["aula: texts"], counts["aula: with a label"] = len(narrated), sum(row["ipa"] is not None for row in narrated)
    files = {"train": train, "words": test_words, "names": test_names, **tests, **sets, "aula": [row for row in narrated if row["ipa"]]}
    step.refuse([row for content in files.values() for row in content])
    files["unsure"] = unsure
    for name, content in files.items():
        write_rows(out / f"{name}.jsonl", content)
    manifest = {
        "language": code, "symbols": symbols(module), "characters": "".join(sorted(characters)), "counts": dict(sorted(counts.items())),
        "sources": {name: {"url": url, "sha256": sha, "license": terms} for name, (url, sha, terms) in corpora.SOURCES[code].items()},
        "files": {name: file_sha256(out / f"{name}.jsonl") for name in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--language", choices=dictionary.MODULES, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--aula", type=Path, required=True)
    parser.add_argument("--before", type=Path, help="the train.jsonl of the last model: rows with another label get the source `corrected`, and the characters are the same")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.data, args.language, args.aula, args.before), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
