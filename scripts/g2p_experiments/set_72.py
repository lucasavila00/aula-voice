"""The set of run 72: the set of run 63 and sentences with programming words, abbreviations and names from code.

    PY=".venv/bin/python scripts/g2p_experiments/set_72.py"
    $PY rows    # the labelled sentences, on the CPU (about 15 minutes): runs/72-technical-data/
    $PY test    # the sentences for the test, to look at: texts/g2p/tests_en/programming.tsv after the look
    $PY set     # data/g2p-en-72

Each text goes through the text step of aula (front.py). The encoder of g2p_reader.py answers the words with
two pronunciations. One new word in eight (`held_out`) is only in the test."""

import json
import multiprocessing
import random
import re
import sys
from collections import Counter
from pathlib import Path

from paths import ROOT

sys.path.insert(0, str(Path(__file__).parents[1]))
import g2p_reader as reader

from aula_voice.data.testset import TestSet
from aula_voice.g2p import technical, words
from aula_voice.g2p.data import family, spoken_words, stems
from aula_voice.g2p.frames import Values
from aula_voice.g2p.model import fits
from aula_voice.g2p.front import inputs, refuse
from aula_voice.g2p.symbols import right_shape

HERE = Path(__file__).parents[2]
WORK, BASE, OUT = ROOT / "runs/72-technical-data", ROOT / "data/g2p-en-63", ROOT / "data/g2p-en-72"
REAL, EACH = 60_000, 60  # the sentences of Stack Exchange, and those of one name
MADE = 60_000
SENTENCE = re.compile(r"[A-Z\"][A-Za-z0-9 ,;:'\"—\-/_.@+#()]{12,200}[a-z0-9)\"][.!?]")
NAME = re.compile(r"[A-Za-z]*[a-z][A-Z]\w*|\w+_\w+|\b[A-Z]{2,5}s?\b|\w+\.[a-z]\w+|\b[A-Za-z]{1,4}\d+\b|@\w+/\w+|\w+::\w+")

_dictionary: dict = {}
_new: set[str] = set()  # the programming words


def programming_words() -> set[str]:
    """The words below the headings of words_en.tsv that this set adds."""
    lines = (HERE / "texts/g2p/words_en.tsv").read_text(encoding="utf-8").split("# More abbreviations that are read letter by letter", 1)[1]
    return {line.split("\t")[0] for line in lines.splitlines() if "\t" in line}


def names_of(text: str) -> set[str]:
    """The names from code in a text of a person."""
    return {n for n in re.findall(r"[@\w][\w@/:.+#-]*\w|\w", text) if n in _new or n.removesuffix("s") in _new or NAME.fullmatch(n)}


def candidate(text: str) -> tuple[str, list[str]] | None:
    names = names_of(text)
    return (text, sorted(names)) if names else None


def cut(document: str) -> list[tuple[str, list[str]]]:
    out = []
    for part in document.split("\n"):
        for sentence in re.split(r"(?<=[.!?])[\"”]?\s+(?=[\"“A-Z])", " ".join(part.split())):
            if SENTENCE.fullmatch(sentence) and 4 <= sentence.count(" ") + 1 <= 30 and sentence.count('"') % 2 == 0 and not reader.SHORT.search(sentence):
                if found := candidate(sentence):
                    out.append(found)
    return out


def labelled(row: dict) -> dict | None:
    """The row with the questions for the encoder, or None when a word is not certain."""
    found = technical.label_code(row["text"], _dictionary)
    if any(kind not in ("reading", "stress") for kind, *_ in found.reasons):
        return None
    starts, at = [], 0
    for token in found.tokens:
        starts.append(at)
        at += len(token.text)
    row["text"] = found.text
    row["questions"] = [{"n": n, "start": starts[n], "end": starts[n] + len(found.tokens[n].text), "word": found.tokens[n].text.lower(),
                         "options": given, "asked": True} for _, n, given in found.reasons]
    return row


def answered(rows: list[dict]) -> list[dict]:
    chosen = json.loads((ROOT / "runs/61-reader/limits.json").read_text())
    reader.Reader(ROOT / "runs/61-reader", "cpu").answer([row for row in rows if row["questions"]])
    out = []
    for row in rows:
        good = all("best" in q and reader.ONLY.get(q["word"], q["best"]) == q["best"]
                   and q["chance"] >= chosen.get(q["word"], chosen["all small" if q["word"] in reader.SMALL else "all other"]) for q in row["questions"])
        if good:
            found = technical.label_code(row["text"], _dictionary).settle({q["n"]: q["best"] for q in row["questions"]})
            out.append({"text": row["text"], "ipa": found.ipa, "source": row["source"], "names": row["names"]})
    return out


def make_rows() -> None:
    WORK.mkdir(exist_ok=True)
    _dictionary.update(words.load(BASE))
    _new.update(programming_words())
    given = []
    for line in (HERE / "texts/g2p/programming_en.txt").read_text(encoding="utf-8").splitlines():
        if line[0] != "#":
            given.append({"written": line, "names": sorted(names_of(line)), "source": "programming"})
    taken: Counter = Counter()
    name = next(n for n in reader.OPEN_TEXTS if n.startswith("stackexchange"))
    real = []
    with multiprocessing.get_context("fork").Pool(8) as pool:
        for part in pool.imap(cut, reader.documents(ROOT / "data/open-texts", name), 50):
            for text, names in part:
                if any(taken[n] < EACH for n in names):
                    taken.update(names)
                    real.append({"written": text, "names": names, "source": "code-real"})
        print("Stack Exchange", len(real), "names", len(taken), flush=True)
        given += list({row["written"]: row for row in real}.values())
        for row, found in zip(given, inputs([row["written"] for row in given], "en"), strict=True):
            row["text"] = found[0] if len(found) == 1 else ""
        given = [row for row in given if row["text"]]
        sure = [row for row in pool.imap(labelled, given, 500) if row]
    # First the sentences with the names that few others have.
    count = Counter(name for row in sure for name in row["names"])
    sure.sort(key=lambda row: (row["source"] != "programming", min((count[name] for name in row["names"]), default=0)))
    kept, taken = [], Counter()
    for row in sure:
        if row["source"] == "programming" or len(kept) < REAL and any(taken[name] < EACH and (count[name] > 1 or name in _new) for name in row["names"]):
            taken.update(row["names"])
            kept.append(row)
    sure = kept
    print("certain but for the words with two pronunciations", Counter(row["source"] for row in sure), "of", Counter(row["source"] for row in given), flush=True)
    rows = answered(sure)
    print("labelled", Counter(row["source"] for row in rows), "with a question", sum(bool(row["questions"]) for row in sure))
    reader.write(WORK / "rows.jsonl", rows)
    missing = Counter(word for row in given if row["source"] == "programming" for word in uncertain(row["text"]))
    print("not certain in our sentences:", missing.most_common(150))


def uncertain(text: str) -> list[str]:
    found = technical.label_code(text, _dictionary)
    return [found.tokens[n].text for kind, n, _ in found.reasons if kind not in ("reading", "stress")]


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]+", text))


def kept_out(old: list[dict]) -> set[str]:
    """The programming words that are only in the test: one in eight of those that no row of the old set has."""
    seen = {word.lower() for row in old for word in tokens(row["text"])}
    return {word for word in _new if technical.held_out(word) and word.lower() not in seen}


def out_of_training(row: dict, held: set[str], known: set[str]) -> bool:
    """True when the row has a held-out word, or held-out letters that are in no list."""
    found = tokens(row["text"])
    if held & {form for word in found for form in (word, word.removesuffix("s"))} or {w.lower() for w in held if len(w) > 3} & {w.lower() for w in found}:
        return True
    return any(re.fullmatch("[A-Z]{2,5}s?", w) and w not in known and w.lower() not in _dictionary and technical.held_out(w.removesuffix("s")) for w in found)


def made(count: int, seed: int) -> list[dict]:
    common = Counter(w for row in reader.read(BASE / "en-GB/train.jsonl")[::20] for w in row["text"].split())
    names = sorted(w for w, n in common.items() if n >= 5 and 3 <= len(w) <= 9 and w.isascii() and w.isalpha() and w.islower() and words.one_reading(w, _dictionary))
    return technical.rows(Values(names, _dictionary), _dictionary, count, random.Random(seed))


def make_test() -> None:
    """Writes the 500 sentences to look at: the text, the phonemes, the kind."""
    _dictionary.update(words.load(BASE))
    _new.update(programming_words())
    old, rng = reader.read(BASE / "en-GB/train.jsonl"), random.Random(72)
    held, known = kept_out(old), {w for w, e in _dictionary.items() if e.get("hand")}
    print(len(held), "held-out words:", " ".join(sorted(held, key=str.lower)))
    rows = reader.read(WORK / "rows.jsonl")
    rng.shuffle(rows)
    out, taken = [], Counter()
    for kind, wanted, given in (("new", 200, rows), ("new made", 50, made(4_000, 720)), ("known", 80, [r for r in rows if r["source"] == "programming"]),
                                ("known", 170, [r for r in rows if r["source"] == "code-real"])):
        n = 0
        for row in given:
            new = out_of_training(row, held, known)
            keys = [name for name in map(str, row["names"]) if kind != "new" or name in held] or [row["text"]]
            if n < wanted and new == kind.startswith("new") and len(row["text"]) > 20 and all(taken[key] < 2 for key in keys):
                taken.update(keys)
                out.append(f"{row['text']}\t{row['ipa']}\t{kind}")
                n += 1
        print(kind, n)
    (WORK / "test.tsv").write_text("\n".join(out) + "\n")


def make_set() -> None:
    """The training set: the old rows that aula can give to the model, the technical rows, and each word alone."""
    _dictionary.update(words.load(BASE))
    _new.update(programming_words())
    old = reader.read(BASE / "en-GB/train.jsonl")
    held, known = kept_out(old), {w for w, e in _dictionary.items() if e.get("hand")}
    test = [line.split("\t") for line in (HERE / "texts/g2p/tests_en/programming.tsv").read_text(encoding="utf-8").splitlines() if line[0] != "#"]
    manifest = json.loads((BASE / "en-GB/manifest.json").read_text())
    characters = set(manifest["characters"])
    names = ("heteronyms", "sentences", "joined", "technical", "hard", "corrections", "letters", "aula")
    never = TestSet([row["text"] for n in names for row in reader.read(BASE / f"en-GB/{n}.jsonl")] + [t[0] for t in test])
    families = {family(row["text"].lower()) for n in ("words", "names", "new_words", "new_names") for row in reader.read(BASE / f"en-GB/{n}.jsonl")}
    counts: Counter = Counter()
    changed = changed_readings()
    train = []
    for row, found in zip(old, inputs([row["text"] for row in old], "en"), strict=True):
        if found != [row["text"]]:
            counts["old: not a text of aula"] += 1
            continue
        if again := changed.keys() & tokens(row["text"]):
            found = technical.label_code(row["text"], _dictionary).ipa
            if found is None:
                parts = row["ipa"].split()
                for word in again:
                    was, new = changed[word]
                    parts = [part.replace(was, new) if re.sub(r"[^\w]", "", part) == re.sub(r"[^\w]", "", was) else part for part in parts]
                found = " ".join(parts)
            counts["old: another reading"] += found != row["ipa"]
            row = {**row, "ipa": found}
        train.append(row)
    seen = {row["text"] for row in train}
    new = [{**row, "source": "corrected"} for row in reader.read(WORK / "rows.jsonl")]
    new += [{**row, "source": "letters"} for row in made(MADE, 72)]  # the trainer repeats `letters` and `corrected`
    new += [{"text": word, "ipa": _dictionary[word]["readings"][0]["ipa"], "source": "corrected"} for word in sorted(_new)]
    for row in new:
        text = row["text"]
        why = next((k for k, bad in (
            ("there", text in seen), ("held out", out_of_training(row, held, known)), ("characters", not characters.issuperset(text)),
            ("shape", not right_shape(row["ipa"])), ("fits", not fits(text, row["ipa"])),
            ("a word of the other tests", any(not families.isdisjoint(stems(w)) for w in spoken_words(text))),
            ("near a test", " " in text and bool(never.match(text)))) if bad), "taken")
        counts[f"{row['source']}: {why}"] += 1
        if why == "taken":
            seen.add(text)
            train.append({"text": text, "ipa": row["ipa"], "source": row["source"]})
    random.Random(72).shuffle(train)
    refuse([row["text"] for row in train] + [t[0] for t in test], "en")
    folder = OUT / "en-GB"
    folder.mkdir(parents=True, exist_ok=True)
    reader.write(folder / "train.jsonl", train)
    reader.write(folder / "programming.jsonl", [{"text": t, "ipa": i, "source": k} for t, i, k in test])
    for file in (BASE / "en-GB").glob("*.jsonl"):
        if file.name != "train.jsonl":
            (folder / file.name).write_bytes(file.read_bytes())
    for name in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
        if not (OUT / name).exists():
            (OUT / name).symlink_to(f"../g2p-en-63/{name}")
    manifest["files"] |= {name: words.file_sha256(folder / f"{name}.jsonl") for name in ("train", "programming")}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(counts, indent=1), len(train), "rows")


def changed_readings() -> dict[str, tuple[str, str]]:
    """The words of the lists that had another reading in the old set: {word: (old, new)}."""
    out = {}
    lists = words.read_hand()
    rows = (json.loads(line) for line in (BASE / "dictionary.jsonl").open(encoding="utf-8"))
    for row in rows:
        word = row["word"]
        if word in _new and word in lists and len(row["readings"]) == 1:
            was, new = words.one_main_stress(row["readings"][0]["ipa"] or ""), lists[word][0][0]
            if was and was != new:
                out[word] = (was, new)
    return out


if __name__ == "__main__":
    {"rows": make_rows, "test": make_test, "set": make_set}[sys.argv[1]]()
