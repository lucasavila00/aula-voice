"""The training data of the English G2P, from the word list (words.py) and open sentences.

    .venv/bin/python -m aula_voice.g2p.data --data <data folder> --texts <data/texts/sources> --aula <aula clone>

Every label is certain (sentences.py): a sentence with one uncertain word is not in the training set, it is in
`unsure.jsonl` with the reason. scripts/g2p_label.py labels those (`label/labelled.jsonl`). They come on top of the certain
sentences, so the held-out words and sentences are the same with and without them.
The output in `<data>/en-GB/`:

| File | Content |
| --- | --- |
| `train.jsonl` | words and sentences: `{"text", "ipa", "source"}` |
| `words.jsonl` | held-out words that no training word or sentence has, in any inflection |
| `sentences.jsonl` | held-out sentences |
| `aula.jsonl` | the narration of aula's `projects/en`, where the label is certain |
| `heteronyms.jsonl` | held-out labelled sentences with a heteronym, each with its place |
| `hard.jsonl` | the hard sentences of `texts/g2p/hard_en.tsv` |
| `unsure.jsonl` | sentences that need a label, with the reasons |
| `manifest.json` | the symbols, the characters, the counts, the sources and the settings |

The split is by a hash of the normalized text, so it is the same on each run and for new data.
"""

import argparse
import bz2
import csv
import hashlib
import functools
import json
import multiprocessing
import random
import re
from collections import Counter
from pathlib import Path

from ..data.testset import TestSet, chapter_cues, normalize
from . import numbers, words
from .model import fits
from .sentences import Label, clean, label
from .symbols import SYMBOLS

LANGUAGE = "en-GB"
SEED = 189
ROOT = Path(__file__).resolve().parents[3]
OWN_TEXTS = ("aula_style", "aula_examples_style", "headings", "short_headings", "intonation")
MAX_CHARACTERS = 240
TRAIN_SENTENCES = 600_000
HELD_OUT_WORDS = 50  # one family of words in 50
HELD_OUT_HETERONYMS = 40
HELD_OUT_SENTENCES = 200  # one sentence in 200
EVALUATION = 3_000
PROCESSES = 4
RARE = 20  # a character with fewer rows than this is not in the set of the model
# A word that is more frequent than this stays in the training set: without "house" too many sentences go.
COMMON = 200


def bucket(text: str, parts: int) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % parts


def family(word: str) -> str:
    """One key for a word and its regular forms, so that "walked" is not held out while "walk" is trained."""
    word = re.sub("'s?$", "", word.lower())
    for ending in ("ingly", "edly", "ness", "less", "ship", "ing", "ers", "ied", "ies", "est", "ed", "er", "es", "ly", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    word = re.sub("(?<=..)[eiy]$", "", word)
    return re.sub(r"([^aeiou])\1$", r"\1", word)


def spoken_words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", text)


def read_sentences(data: Path, texts: Path):
    """(source, sentence) for each sentence of the open sources."""
    for name in OWN_TEXTS:
        for line in (ROOT / "texts" / f"{name}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                yield "aula-style", line
                parts = re.split(r"(?<=[.!?])\s+", line)
                yield from (("aula-style", part) for part in parts if len(parts) > 1)
    for path in sorted((texts / "libritts-r").glob("*/*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            yield "libritts-r", json.loads(line)["text_normalized"]
    with bz2.open(words.source(data, "tatoeba-eng.tsv.bz2"), "rt", encoding="utf-8") as stream:
        for line in stream:
            yield "tatoeba", line.rstrip("\n").split("\t")[2]
    with words.source(data, "cv17-en-validated-sentences.tsv").open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        for row in rows:
            if len(row) > 5:
                text = row[1]
                if len(text) > 1 and text[0] == text[-1] == '"':  # the quotes of the CSV format
                    text = text[1:-1].replace('""', '"')
                yield "common-voice", text


def in_digits(found: Label) -> tuple[str, str] | None:
    """The sentence with its numbers in digits, or None when it has no number."""
    items = [n for n, t in enumerate(found.tokens) if t.kind != "space"]
    spans = numbers.find([found.tokens[n].text.lower() for n in items])
    if not spans:
        return None
    text, ipa, at = "", "", 0
    for start, end, digits in spans:
        first, last = items[start], items[end - 1] + 1
        before = found.tokens[at:first]
        text += "".join(t.text for t in before) + digits
        ipa += "".join(t.ipa or "" for t in before) + "".join(t.ipa or "" for t in found.tokens[first:last])
        at = last
    text += "".join(t.text for t in found.tokens[at:])
    ipa += "".join(t.ipa or "" for t in found.tokens[at:])
    return text, re.sub(" +", " ", ipa).strip()


def hard_cases(path: Path, dictionary: dict) -> list[dict]:
    """The hard sentences with their labels. An answer that is not phonemes is words."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line:
            continue
        text, given, _ = line.split("\t")
        found = label(clean(text), dictionary)
        parts = re.findall(r"(\S+?)=(.*?)(?= \S+=|$)", given)
        answers = {part: ipa if "ˈ" in ipa else label(ipa, dictionary).ipa for part, ipa in parts}
        places = {n: answers.get(found.tokens[n].text) for _, n, _ in found.reasons}
        if None in places.values():
            raise ValueError(f"{path}: {text!r} has no answer for {[found.tokens[n].text for n in places if not places[n]]}")
        out.append({"text": found.text, "ipa": found.settle(places).ipa, "source": "hard"})
    return out


def aula_narration(aula: Path) -> list[str]:
    files = sorted((aula / "projects" / "en").glob("*/*.ts"))
    if not files:
        raise SystemExit(f"no chapter modules in {aula / 'projects' / 'en'}")
    return [cue for path in files for cue in chapter_cues(path.read_text(encoding="utf-8"))]


_dictionary: dict = {}


def _start(dictionary: dict) -> None:
    _dictionary.update(dictionary)


def _label(text: str) -> tuple[str, str | None, list[tuple[str, str]], list]:
    """(sentence, phonemes, the same with other forms of its numbers, reasons). A sentence with a number in digits
    comes back in words, when they are certain."""
    spelled = numbers.in_words(text)
    found = label(spelled, _dictionary) if spelled else None
    if found is None or found.ipa is None:
        found = label(text, _dictionary)
        return text, found.ipa, [], found.reasons
    digits = in_digits(found)
    if digits is None:
        return spelled, found.ipa, [], []
    out = [digits]
    new = numbers.other(digits[0], random.Random(text))
    new_words = numbers.in_words(new) if new else None
    if new_words:
        again = label(new_words, _dictionary)
        if again.ipa and (row := in_digits(again)) and row[0] == new:
            out.append(row)
    return spelled, found.ipa, out, []


def read_labels(data: Path, name: str) -> list[dict]:
    path = data / LANGUAGE / "label" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def build(data: Path, texts: Path, aula: Path) -> dict:
    dictionary = words.load(data)
    cues = aula_narration(aula)
    hard = hard_cases(ROOT / "texts" / "g2p" / "hard_en.tsv", dictionary)
    testset = TestSet(cues)
    counts: Counter = Counter()
    never = {normalize(row["text"]) for row in hard}
    seen, kept, certain, unsure, frequency = set(), [], [], [], Counter()
    for source, raw in read_sentences(data, texts):
        text = clean(raw)
        counts[f"{source}: read"] += 1
        key = normalize(text) + text[-1:]
        if key in seen or not text or normalize(text) in never and " " in text or len(text) > MAX_CHARACTERS:
            counts[f"{source}: repeat or too long"] += 1
            continue
        seen.add(key)
        kept.append((source, text))
    # The workers are forks, so they have the dictionary already.
    with multiprocessing.get_context("fork").Pool(PROCESSES, _start, (dictionary,)) as pool:
        for (source, _), (text, ipa, digits, reasons) in zip(kept, pool.imap(_label, (t for _, t in kept), 2_000), strict=True):
            frequency.update(w.lower() for w in spoken_words(text))
            if ipa is None:
                kinds = sorted({kind for kind, *_ in reasons})
                counts[f"{source}: not certain ({'+'.join(kinds)})"] += 1
                unsure.append((source, text, reasons))
            else:
                counts[f"{source}: certain"] += 1
                certain.append((source, text, ipa, digits))

    @functools.cache
    def held(word: str) -> bool:
        return frequency[word.lower()] <= COMMON and bucket(family(word), HELD_OUT_WORDS) == 0

    # Words: each one alone, when it has one reading. A word that only a suffix rule gives must be in a sentence.
    train, test_words = [], []
    for word, entry in dictionary.items():
        if len(entry["readings"]) > 1 or not entry["sure"]:
            counts["words: more than one reading"] += 1
            continue
        if entry["derived"] and not frequency[word.lower()]:
            continue
        found = label(clean(word), dictionary)
        if found.ipa is None or len(found.tokens) != 1:
            counts["words: hyphen, letters or function word"] += 1
            continue
        row = {"text": word, "ipa": found.ipa, "source": "word"}
        (test_words if held(word) else train).append(row)
    counts["words: train"], counts["words: held out"] = len(train), len(test_words)

    rng = random.Random(SEED)
    rng.shuffle(certain)
    # First the sentences that the model learns most from: our own style, a heteronym, a number, a short question.
    heteronyms = {word for word, entry in dictionary.items() if len(entry["readings"]) > 1}

    def useful(row) -> bool:
        source, text, _, digits = row
        return source in ("aula-style", "libritts-r") or digits or (
            text.endswith("?") and len(text) < 25) or any(w in heteronyms for w in spoken_words(text)[1:])

    certain.sort(key=lambda row: not useful(row))
    test_sentences, rows = [], []
    for source, text, ipa, digits in certain:
        if any(held(w) for w in spoken_words(text)):
            counts["sentences: has a held-out word"] += 1
        elif bucket(normalize(text), HELD_OUT_SENTENCES) == 0:
            test_sentences.append({"text": text, "ipa": ipa, "source": source})
        elif len(rows) >= TRAIN_SENTENCES:
            counts["sentences: more than the limit"] += 1
        elif testset.match(text):
            counts["sentences: too close to aula's narration"] += 1
        else:
            rows.append({"text": text, "ipa": ipa, "source": source})
            rows += [{"text": t, "ipa": i, "source": "digits"} for t, i in digits]
            counts["sentences: in digits"] += len(digits)
    counts["sentences: train"], counts["sentences: held out"] = len(rows), len(test_sentences)
    rng.shuffle(test_sentences)
    rng.shuffle(test_words)
    labelled = read_labels(data, "labelled")
    wrong = {row["text"] for row in read_labels(data, "wrong")}
    tests = [row for row in labelled if row["heteronyms"] and bucket(normalize(row["text"]), HELD_OUT_HETERONYMS) == 0]
    rng.shuffle(tests)
    closed = never | {normalize(row["text"]) for row in tests + test_sentences}
    more = [row for row in labelled if normalize(row["text"]) not in closed and len(row["text"]) <= MAX_CHARACTERS
            and bucket(normalize(row["text"]), HELD_OUT_SENTENCES) and not testset.match(row["text"])
            and not any(held(w) for w in spoken_words(row["text"]))]
    counts["labelled: train"], counts["labelled: not used"] = len(more), len(labelled) - len(more) - len(tests)
    counts["sentences: Claude does not agree"] = sum(row["text"] in wrong for row in rows)
    rows = [row for row in rows if row["text"] not in wrong and normalize(row["text"]) not in closed]
    train += rows + [{key: row[key] for key in ("text", "ipa", "source")} for row in more]
    characters = Counter(c for row in train for c in row["text"])
    known = {c for c, n in characters.items() if n >= RARE}
    possible = [row for row in train if known.issuperset(row["text"])]
    counts["train: rare character"] = len(train) - len(possible)
    train = [row for row in possible if fits(row["text"], row["ipa"])]
    counts["train: more symbols than slots"] = len(possible) - len(train)
    rng.shuffle(train)

    narration = [label(clean(cue), dictionary) for cue in cues]
    out = data / LANGUAGE
    out.mkdir(exist_ok=True)
    files = {
        "train": train, "words": test_words[:EVALUATION], "sentences": test_sentences[:EVALUATION],
        "heteronyms": tests, "hard": hard,
        "aula": [{"text": n.text, "ipa": n.ipa, "source": "aula"} for n in narration if n.ipa],
        "unsure": [{"text": t, "source": s, "reasons": r} for s, t, r in unsure],
    }
    counts["aula: cues"], counts["aula: certain"] = len(cues), len(files["aula"])
    for name, content in files.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in content)
    manifest = {
        "language": LANGUAGE, "symbols": SYMBOLS,
        "characters": "".join(sorted(known)),
        "counts": dict(sorted(counts.items())),
        "sources": {name: {"url": url, "sha256": sha, "license": terms} for name, (url, sha, terms) in words.SOURCES.items()},
        "files": {name: words.file_sha256(out / f"{name}.jsonl") for name in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True, help="the sources folder of scripts/training_texts.py")
    parser.add_argument("--aula", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.data, args.texts, args.aula), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
