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
from ..data import (CAPITAL_WORDS, CAPITALS, COMMON, HELD_OUT_WORDS, JOINED, MAX_CHARACTERS, SEED, TRAIN_SENTENCES, alphabet, bucket, capitals,
                    joined, letter_rows, phoneme_tests, mark_corrected)
from ..model import fits
from . import corpora, dictionary, lists, numbers
from .frames import RARER, SLOT, SLOTS, Values, fill
from .sentences import Language, clean, label, letter_words, load, settle

ROOT = Path(__file__).resolve().parents[4]
OWN_TEXTS = ("aula_style", "aula_examples_style", "headings", "short_headings")
PROCESSES = 8
FILLS = 12  # the sentences of each frame
RARE_FILLS = 6  # the same for the numbers that sentences seldom have
OWN_FILLS = 250  # each frame of `texts/g2p`
ORDINALS = 1_000  # sentences for each ordinal or fraction ("2ª")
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
    """The sentences of a list of `texts/g2p` with their labels. A line is a sentence and the answer for each word that the rules
    do not decide: `word=sound`, as in lists.py. `*=text` is the full sentence in words, where numbers.py does not decide."""
    out = []
    for line in lists.rows(name, language.module):
        text, given = (line + [""])[:2]
        answers = dict(re.findall(r"(\S+?)=(.*?)(?= \S+=|$)", given))
        said = answers.pop("*", None) or language.read(clean(text))
        if said is None:
            raise ValueError(f"{name}: {text!r} needs *=<the sentence in words>")
        found = label(said, language)
        places = {n: answers.get(found.tokens[n].text) for _, n, _ in found.reasons}
        if None in places.values():
            raise ValueError(f"{name}: {text!r} has no answer for {[found.tokens[n].text for n in places if not places[n]]}")
        out.append({"text": clean(text), "ipa": settle(found, {n: lists.respell(a, language.module) for n, a in places.items()}, language.module).ipa,
                    "source": name})
    return out


_language: list[Language] = []


def _label(text: str) -> tuple[str | None, list[tuple[str, str]], list]:
    """(phonemes, the same sentence with other forms of its numbers, reasons)."""
    language, rng = _language[0], random.Random(text)
    said = language.read(text)
    if said is None:
        return None, [], [("numbers", 0, [])]
    found = label(said, language)
    if found.ipa is None:
        return None, [], found.reasons
    more: dict[str, str] = {}
    if said == text:
        digits = numbers.in_digits(text, language.module, rng)
        if digits != text and language.read(digits) == text:
            more[digits] = found.ipa
    else:
        more[said] = found.ipa
        digits = text
    if re.search(r"\d", digits):
        new = numbers.other(digits, rng)
        new_said = language.read(new) if new != digits else None
        if new_said and (ipa := label(new_said, language).ipa):
            more[new] = ipa
    return found.ipa, [*more.items()], []


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def again(row: dict, language: Language) -> dict:
    """A held-out sentence with the label of today's rules and lists, or its own label where they do not decide."""
    said = language.read(row["text"])
    return {**row, "ipa": said and label(said, language).ipa or row["ipa"]}


def held_out(data: Path, certain: list, labelled: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """The held-out sentences of `<data>/tests/`. A set that is not there yet is made."""
    path = data / "tests"
    path.mkdir(exist_ok=True)
    if not (path / "sentences.jsonl").exists():
        rows = [{"text": t, "ipa": i, "source": s} for s, t, i, _ in rng.sample(certain, len(certain)) if s != "aula-style" and len(t) > 12]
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
            sounds = [r["ipa"] for r in entry["readings"]]
            out[word] = list(dict.fromkeys(form for ipa in sounds for form in (ipa, module.join(ipa, "a"))))
    return out


def with_of(text: str, language: Language) -> str:
    """Half of the texts with a round number of millions get the word of the good spelling: "2.000.000 de linhas". It sounds the same."""
    new = re.sub(r"(\d\.000\.000)(?= [^\W\d_])", rf"\1 {language.module.TERMS['of']}", text)
    return new if new != text and random.Random(text).random() < 0.5 and language.read(new) == language.read(text) else text


def rare_numbers(certain: list, usable, frames: list[str], values: Values, language: Language) -> list[dict]:
    """The rows of the numbers that sentences seldom have in digits: "a 2ª etapa", "-5", "1/3", "1 mesa", "101 linhas", "3.12". The
    trainer can take them more often than the others (`--number-repeats`)."""
    rng, count, out = random.Random(SEED), Counter(), []
    for _, text, ipa, _ in certain:
        digits = numbers.ordinals_in_digits(text, language.module, rng)
        if digits != text and usable(text) and language.read(digits) == text:
            form = re.search(r"\d+(?:[ºª]|/\d+)?", digits)[0]
            count[form] += 1
            if count[form] <= ORDINALS:
                out.append({"text": digits, "ipa": ipa})
    harder = [new for frame in frames if (new := SLOT.sub(lambda m: f"{{{RARER.get(m[1], m[1])}}}", frame)) != frame]
    own = [line[0] for line in lists.rows("frames", language.module)]
    for group, times in ((harder, RARE_FILLS), (own, OWN_FILLS)):
        out += [row for frame in group for _ in range(times) if (row := fill(frame, values, rng)) and usable(row["text"])]
    unique = {with_of(row["text"], language): row["ipa"] for row in out}
    return [{"text": text, "ipa": ipa, "source": "number"} for text, ipa in unique.items()]


def build(data: Path, code: str, aula: Path, before: Path | None = None, processes: int = PROCESSES) -> dict:
    language = load(data, code)
    module, words = language.module, language.words
    shape = Shape(symbols(module))
    cues = narration(aula, code)
    sets = {name: reviewed(name, language) for name in ("hard", "technical", "numbers")} | {name: phoneme_tests(name, code) for name in ("letters", "corrections")}
    testset = TestSet(cues + [row["text"] for name in ("technical", "numbers") for row in sets[name]])
    counts: Counter = Counter()
    seen, kept, certain, unsure, frequency = set(), [], [], [], Counter()
    for source, raw in [*own_texts(code), *corpora.read_sentences(data, code)]:
        text = clean(raw)
        counts[f"{source}: read"] += 1
        key = normalize(text) + text[-1:]
        if key in seen or not text or len(text) > MAX_CHARACTERS:
            counts[f"{source}: repeat or too long"] += 1
            continue
        seen.add(key)
        kept.append((source, text))
    _language[:] = [language]  # the workers are forks, so they have it already
    with multiprocessing.get_context("fork").Pool(processes) as pool:
        for (source, text), (ipa, more, reasons) in zip(kept, pool.imap(_label, (t for _, t in kept), 1_000), strict=True):
            frequency.update(w.lower() for w in WORD.findall(text))
            if ipa is None:
                counts[f"{source}: not certain ({'+'.join(sorted({kind for kind, *_ in reasons}))})"] += 1
                unsure.append({"text": text, "source": source, "reasons": reasons})
            else:
                counts[f"{source}: certain"] += 1
                certain.append((source, text, ipa, more))

    rng = random.Random(SEED)
    out = data / code
    out.mkdir(exist_ok=True)
    labelled = read_rows(out / "label" / "labelled.jsonl")
    tests = {name: [again(row, language) if name == "sentences" else row for row in rows]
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
    counts["words: train"], counts["words: held out"], counts["names: held out"] = len(train), len(test_words), len(test_names)

    rng.shuffle(certain)
    several = {word for word, entry in words.items() if len(entry["readings"]) > 1}
    # First the sentences that the model learns most from: our own style, a number, a heteronym, a question.
    certain.sort(key=lambda row: not (row[0] == "aula-style" or row[3] or row[1].endswith("?") or any(w in several for w in WORD.findall(row[1]))))
    rows = []
    for source, text, ipa, more in certain:
        if len(rows) >= TRAIN_SENTENCES:
            counts["sentences: more than the limit"] += 1
        elif not usable(text):
            counts["sentences: a test has it, or a word of it"] += 1
        else:
            rows.append({"text": text, "ipa": ipa, "source": source})
            rows += [{"text": t, "ipa": i, "source": "digits"} for t, i in more]
    counts["sentences: train"] = len(rows)
    counts["sentences: in digits"] = sum(row["source"] == "digits" for row in rows)
    more = [{"text": row["text"], "ipa": row["ipa"], "source": row["source"]} for row in labelled if usable(row["text"])]
    counts["labelled: train"], counts["labelled: not used"] = len(more), len(labelled) - len(more)
    rows += more
    common = {word for word, n in frequency.items() if n >= FEW}
    values = Values(sorted(w for w in common if 3 <= len(w) <= 9 and w.isascii() and w.isalpha() and len(language.find(w, False)) == 1 and w in words
                           and not held(w) and w not in module.WEAK and w not in module.HALF), language)
    frames = sorted({line.strip() for row in read_rows(out / "label" / "frame.answers.jsonl") for line in row["answer"].splitlines()
                     if (slots := set(SLOT.findall(line))) and slots <= SLOTS and line.count("{") == len(SLOT.findall(line))})
    made = [row for frame in frames for _ in range(FILLS) if (row := fill(frame, values, rng)) and usable(row["text"])]
    counts["technical: train"] = len(made)
    rare = rare_numbers(certain, usable, frames, values, language)
    counts["rare numbers: train"] = len(rare)
    upper = capitals(rows, words, common, CAPITALS, rng, module.OTHER_IN_CAPITALS, str.isalpha)
    can = [row for row in train if row["text"].isalpha() and len(row["text"]) > 3 and row["text"].islower() and frequency[row["text"]]
           and row["text"].upper() not in words]
    upper += [{**row, "text": row["text"].upper()} for row in rng.sample(can, min(CAPITAL_WORDS, len(can)))]
    counts["capitals: train"] = len(upper)
    rows += made + upper
    rows += joined(rows, round(len(rows) * JOINED), rng) + rare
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

    answers = {line[0]: line[1] for line in lists.rows("aula", module)}
    told = []
    for cue in map(clean, cues):
        said = answers.get(cue) or language.read(cue)
        ipa = label(said, language).ipa if said else None
        told.append({"text": cue, "ipa": ipa, "source": "aula"})
    counts["aula: cues"], counts["aula: with a label"] = len(told), sum(row["ipa"] is not None for row in told)
    files = {"train": train, "words": test_words, "names": test_names, **tests, "joined": joined(tests["sentences"], 500, rng), **sets,
             "aula": [row for row in told if row["ipa"]], "unsure": unsure}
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
