"""The set of run 72 with short whole texts (one letter or one word with each mark, and texts of a few words) and with sentences for the
words that a released model read badly.

    PY=".venv/bin/python scripts/g2p_experiments/set_78.py"
    $PY open          # the short sentences of the open texts: runs/78-short/open.jsonl (CPU, about 10 minutes)
    $PY set <base> <new>    # data/<new>: the set data/<base> and the short rows. The test `short` has 400 of the short sentences, and no training row is one of them

A word alone has its strong form, with each mark ("us?"). A word with two pronunciations is not in the rows of one word."""

import json
import multiprocessing
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import g2p_reader as reader
import set_72
from paths import ROOT

from aula_voice.data.testset import TestSet
from aula_voice.g2p import words
from aula_voice.g2p.data import NEVER, family, stems
from aula_voice.g2p.front import inputs, refuse, stay
from aula_voice.g2p.model import Codec, Config, fits, slots
from aula_voice.g2p.sentences import STRONG, label
from aula_voice.g2p.symbols import right_shape
from aula_voice.g2p.words import spell

HERE = Path(__file__).parents[2]
WORK = ROOT / "runs/78-short"
WORD_TESTS = ("words", "names", "new_words", "new_names")
MARKS = ".!?"
LETTER_COPIES = 6  # the trainer takes the source `letters` five times more
COMMON, ALL = 2_000, 20_000  # the words with all forms, and the words with each mark one time
OPEN = 9_000
TEST = 400
FIXES = 3_000  # sentences of frames_fix_en.tsv: words that a released model read badly
SHORT = re.compile(r"\"?[A-Z][A-Za-z ,;:'\"—-]{2,60}[a-z\"][.!?]\"?")

_dictionary: dict = {}


def bare(text: str) -> str:
    """The family of a short text: its letters."""
    return " ".join(re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*", text.lower()))


def letter_rows() -> list[dict]:
    """Each letter alone, with each mark."""
    return [
        {"text": letter + mark, "ipa": spell(letter.upper()) + mark, "source": "letters"}
        for small in "abcdefghijklmnopqrstuvwxyz"
        for letter in (small, small.upper())
        for mark in ("", *MARKS, ",", ":", ";")
    ]


def room(row: dict, codec: Codec) -> bool:
    """True when the letters of the text have a slot for each symbol of the label. "w" has two slots, and its name has seven symbols: with
    such a row the loss is not finite."""
    symbols = codec.encode_symbols(row["ipa"])
    return len(symbols) + int((symbols[1:] == symbols[:-1]).sum()) <= sum(map(slots, row["text"]))


def one_reading(word: str) -> str | None:
    entry = _dictionary.get(word)
    return entry["readings"][0]["ipa"] if entry and entry["sure"] and len(entry["readings"]) == 1 else None


def word_rows(train: list[dict], held: set[str]) -> list[dict]:
    """The common words with one pronunciation, alone, small and with a capital, with no mark and with each mark."""
    count = Counter(
        word
        for row in train
        if row["source"] != "word"
        for word in re.findall(r"(?<![\w'-])[a-z]+(?:'[a-z]+)?(?![\w'-])", row["text"])
    )
    rng, out, taken = random.Random(78), [], 0
    for word, _ in count.most_common():
        if len(word) < 2 or one_reading(word) is None and word not in STRONG or not held.isdisjoint(stems(word)):
            continue
        forms = [word, word.capitalize()]
        if taken < COMMON:
            texts = [form + mark for form in forms for mark in ("", *MARKS)]
        else:
            texts = [rng.choice(forms) + mark for mark in MARKS]
        found = [label(text, _dictionary).ipa for text in texts]
        if None in found or len({ipa.rstrip(MARKS) for ipa in found}) != 1:
            continue
        out += [{"text": text, "ipa": ipa, "source": "short-word"} for text, ipa in zip(texts, found, strict=True)]
        taken += 1
        if taken == ALL:
            break
    return out


def short_sentences(document: list[str]) -> list[dict]:
    parts = [
        " ".join(part.split())
        for text in document
        for part in (re.split(r"\n\s*\n", text) if text.count("\n\n") > 3 else text.split("\n"))
    ]
    out = []
    for found in inputs(parts, "en"):
        for text in found:
            if (
                SHORT.fullmatch(text)
                and 2 <= text.count(" ") + 1 <= 5
                and text.count('"') % 2 == 0
                and not reader.SHORT.search(text)
                and (ipa := label(text, _dictionary).ipa)
            ):
                out.append({"text": text, "ipa": ipa, "source": "short-open"})
    return out


def make_open() -> None:
    WORK.mkdir(exist_ok=True)
    rows = {}
    for name in reader.OPEN_TEXTS:
        before = len(rows)
        with multiprocessing.get_context("fork").Pool(10) as pool:
            for part in pool.imap(short_sentences, reader.batches(ROOT / "data/open-texts", name)):
                rows.update((bare(row["text"]), row) for row in part)
                if len(rows) - before >= 60_000:
                    pool.terminate()
                    break
        print(name, len(rows) - before, flush=True)
    reader.write(WORK / "open.jsonl", list(rows.values()))


def make_set() -> None:
    base, out = (ROOT / "data" / name for name in sys.argv[2:4])
    train = reader.read(base / "en-GB/train.jsonl")
    manifest = json.loads((base / "en-GB/manifest.json").read_text())
    held = {family(row["text"].lower()) for name in WORD_TESTS for row in reader.read(base / f"en-GB/{name}.jsonl")}
    tests = {
        bare(row["text"])
        for file in (base / "en-GB").glob("*.jsonl")
        if file.stem != "train"
        for row in reader.read(file)
    }
    rng = random.Random(78)
    opened = reader.read(WORK / "open.jsonl")
    rng.shuffle(opened)
    length = [min(row["text"].count(" ") + 1, 4) for row in opened]
    groups = [
        [row for row, words_ in zip(opened, length, strict=True) if words_ == n] for n in (2, 3, 4)
    ]  # each length has the same weight
    test = [
        {**row, "source": "short"}
        for group in groups
        for row in [row for row in group if bare(row["text"]) not in tests][: TEST // 3 + 1]
    ][:TEST]
    families = {bare(row["text"]) for row in test}
    out_of_training = families | tests
    before = len(train)
    train = [row for row in train if row["source"] == "word" or bare(row["text"]) not in families]
    counts = Counter({"old: a text of the new test": before - len(train)})
    letters = letter_rows()
    single = {row["text"] for row in letters}
    train = [row for row in train if row["text"] not in single]
    new = word_rows(train, held) + [row for group in groups for row in group[: OPEN // 3 + 500]]
    seen, characters, texts = (
        {row["text"] for row in train},
        set(manifest["characters"]),
        stay((row["text"] for row in new), "en"),
    )
    for row, good in zip(new, texts, strict=True):
        text = row["text"]
        why = next(
            (
                k
                for k, bad in (
                    ("enough", row["source"] == "short-open" and counts["short-open: taken"] >= OPEN),
                    ("there", text in seen),
                    ("not a text of aula", not good or bool(NEVER.search(text))),
                    ("a test", bare(text) in (families if " " not in text else out_of_training)),
                    ("a word of a test", any(not held.isdisjoint(stems(w)) for w in bare(text).split())),
                    ("characters", not characters.issuperset(text)),
                    ("shape", not right_shape(row["ipa"])),
                    ("fits", not fits(text, row["ipa"])),
                )
                if bad
            ),
            "taken",
        )
        counts[f"{row['source']}: {why}"] += 1
        if why == "taken":
            seen.add(text)
            train.append(row)
    near = TestSet(
        [
            row["text"]
            for file in (base / "en-GB").glob("*.jsonl")
            if file.stem not in ("train", *WORD_TESTS)
            for row in reader.read(file)
        ]
    )
    set_72._dictionary.update(_dictionary)
    set_72._new.update(set_72.programming_words())
    out_names, known = set_72.kept_out(train), {w for w, e in _dictionary.items() if e.get("hand")}
    for row in set_72.made(FIXES, 78, HERE / "texts/g2p/frames_fix_en.tsv"):
        bad = (
            row["text"] in seen
            or near.match(row["text"])
            or not fits(row["text"], row["ipa"])
            or set_72.out_of_training(row, out_names, known)
        )
        bad = bad or any(not held.isdisjoint(stems(w)) for w in bare(row["text"]).split())
        counts[f"fixes: {'out' if bad else 'taken'}"] += 1
        if not bad:
            seen.add(row["text"])
            train.append({"text": row["text"], "ipa": row["ipa"], "source": "corrected"})
    codec = Codec(Config(characters=manifest["characters"], symbols=manifest["symbols"]))
    print("no room in the model:", [row["text"] for row in letters if not room(row, codec)])
    letters = [row for row in letters if room(row, codec)]
    train += letters * LETTER_COPIES
    counts["letters"] = len(letters)
    if bad := [row for row in train if not room(row, codec)]:
        raise SystemExit(f"{len(bad)} rows have no room in the model: {bad[:10]}")
    rng.shuffle(train)
    refuse([row["text"] for row in train] + [row["text"] for row in test], "en")
    folder = out / "en-GB"
    folder.mkdir(parents=True, exist_ok=True)
    for file in (base / "en-GB").glob("*.jsonl"):
        (folder / file.name).write_bytes(file.read_bytes())
    reader.write(folder / "train.jsonl", train)
    reader.write(folder / "short.jsonl", test)
    for name in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
        if not (out / name).exists():
            (out / name).symlink_to(f"../{base.name}/{name}")
    if not (folder / "label").exists():  # the words of the list of pronunciations (choice.py)
        (folder / "label").symlink_to("../../g2p-en-63/en-GB/label")
    manifest["files"] |= {file.stem: words.file_sha256(file) for file in folder.glob("*.jsonl")}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(counts, indent=1), len(train), "rows")


if __name__ == "__main__":
    _dictionary.update(words.load(ROOT / "data/g2p-en-75"))
    {"open": make_open, "set": make_set}[sys.argv[1]]()
