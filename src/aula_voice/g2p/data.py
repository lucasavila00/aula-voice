"""The training data of the English G2P, from the word list (words.py) and open sentences.

    .venv/bin/python -m aula_voice.g2p.data --data <data folder> --texts <data/texts/sources> --aula <aula clone>

Every label is certain (sentences.py): a sentence with one uncertain word is not in the training set, it is in
`unsure.jsonl` with the reason. scripts/g2p_label.py labels those (`label/labelled.jsonl`). They come on top of the
certain sentences. The held-out sentences are in `<data>/tests/` and stay the same in each new set: only a label that a
rule or a word list corrects changes. `corrected.jsonl` has each change.
The output in `<data>/en-GB/`:

| File | Content |
| --- | --- |
| `train.jsonl` | words and sentences: `{"text", "ipa", "source"}` |
| `words.jsonl` | held-out words that no training word or sentence has, in any inflection |
| `names.jsonl` | the same for the words of `names.jsonl` in the data folder: names, and words that the dictionary lacks |
| `new_words.jsonl`, `new_names.jsonl` | the large tests of new words and names, one word for each family. `<data>/tests/` has them; they stay the same |
| `sentences.jsonl` | held-out sentences |
| `joined.jsonl` | the same sentences, two or three in one text |
| `technical.jsonl` | the sentences of `texts/g2p/technical_en.tsv`: versions, file names, tools |
| `aula.jsonl` | the narration of aula's `projects/en`, with the labels of `texts/g2p/aula_en_review.tsv` |
| `heteronyms.jsonl` | held-out labelled sentences with a heteronym, each with its place and all its readings |
| `hard.jsonl` | the hard sentences of `texts/g2p/hard_en.tsv` |
| `letters.jsonl` | the texts of `texts/g2p/letters_en.tsv`: letters that are read by name, and the article |
| `corrections.jsonl` | the texts of `texts/g2p/corrections_en.tsv`: words and rules whose old label was wrong |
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
from collections import Counter, defaultdict
from collections.abc import Callable, Collection
from pathlib import Path

from ..data.testset import TestSet, chapter_cues, normalize
from . import numbers, words
from .choice import WORD
from .frames import Values, fill
from .model import fits
from .sentences import LETTER_WORDS, Label, clean, label
from .symbols import SOUNDS, SYMBOLS, one_main_stress, right_shape

LANGUAGE = "en-GB"
SEED = 189
ROOT = Path(__file__).resolve().parents[3]
OWN_TEXTS = ("aula_style", "aula_examples_style", "headings", "short_headings", "intonation")
MAX_CHARACTERS = 240
TRAIN_SENTENCES = 600_000
# A small test: one family of words in 1,500. The model learns all the other words of the dictionary.
HELD_OUT_WORDS = 1500
HELD_OUT_NAMES = 180
NEW_WORDS, NEW_NAMES = 1_000, 500  # the large tests
STEM = 6  # a training word with this much of a new word in it is out too ("reignited" of "ignite")
FILLS = 14  # the sentences of each technical frame
JOINED = 0.12  # texts of two or three sentences, for each sentence
READING_FILLS = 40  # the sentences of each frame of readings_en.tsv
CAPITALS = 40_000  # sentences with a word in capitals
CAPITAL_WORDS = 15_000  # words in capitals alone
TITLES = 6_000
LETTERS = 6_000  # texts that are only letters ("G A M")
LETTER_FILLS = 90  # the sentences of each frame of frames_en.tsv
PLACE_FILLS = 200  # of a frame with a slot for the noun too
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


def stems(word: str) -> set[str]:
    """The family of a word, and each part of the word that can be the family of another one."""
    word = word.lower()
    parts = {word[a:b] for a in range(len(word)) for b in range(a + STEM, len(word) + 1)}
    return {family(word)} | parts


def new_words(data: Path, dictionary: dict, frequency: Counter, avoid: set[str]) -> dict[str, list[dict]]:
    """The large tests of new words and names, from `<data>/tests/`, or a new choice of them. Each word is rare in the
    sentences, but it is there, and two sources give it the same pronunciation: Wiktionary or Britfone, and misaki.
    No common word, no word of the hand lists and no word in `avoid` is of its family."""
    paths = {name: data / "tests" / f"{name}.jsonl" for name in ("new_words", "new_names")}
    if all(path.exists() for path in paths.values()):
        return {name: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] for name, path in paths.items()}
    taken = {stem for word, n in frequency.items() if n > COMMON for stem in stems(word)}
    taken |= {stem for word, entry in dictionary.items() if entry.get("hand") for stem in stems(word)}
    taken |= {stem for word in avoid for stem in stems(word)}
    second, found = words.read_misaki(data), {name: {} for name in paths}
    for word, entry in sorted(dictionary.items()):
        ipa, key = words.one_reading(word, dictionary), family(word.lower())
        other = second.get(word)
        if ipa and other and ipa == one_main_stress(other) and word.isalpha() and word.isascii() and len(word) > 3 and len(key) > 2 \
                and not entry["derived"] and frequency[word.lower()] and key not in taken:
            found["new_names" if word.istitle() else "new_words"].setdefault(key, {"text": word, "ipa": ipa, "source": "word"})
    for name, size in (("new_words", NEW_WORDS), ("new_names", NEW_NAMES)):
        both = found["new_words"].keys() & found["new_names"].keys()
        keys = sorted(found[name].keys() - both, key=lambda key: hashlib.sha256(key.encode()).digest())[:size]
        paths[name].write_text("".join(json.dumps(found[name][key], ensure_ascii=False) + "\n" for key in keys), encoding="utf-8")
    return new_words(data, dictionary, frequency, avoid)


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
        text, given = (line.split("\t") + [""])[:2]
        found = label(numbers.in_words(clean(text)) or clean(text), dictionary)
        parts = re.findall(r"(\S+?)=(.*?)(?= \S+=|$)", given)
        answers = {part: ipa if not ipa.isascii() else label(ipa, dictionary).ipa for part, ipa in parts}
        places = {n: answers.get(found.tokens[n].text) for _, n, _ in found.reasons}
        if None in places.values():
            raise ValueError(f"{path}: {text!r} has no answer for {[found.tokens[n].text for n in places if not places[n]]}")
        out.append({"text": clean(text), "ipa": found.settle(places).ipa, "source": path.stem})
    return out


def aula_narration(aula: Path) -> list[str]:
    files = sorted((aula / "projects" / "en").glob("*/*.ts"))
    if not files:
        raise SystemExit(f"no chapter modules in {aula / 'projects' / 'en'}")
    return [cue for path in files for cue in chapter_cues(path.read_text(encoding="utf-8"))]


def correct(row: dict, dictionary: dict) -> dict:
    """A held-out sentence with the label of today's rules and word lists. A place that needs a person or Claude keeps
    its label, except a word that has one pronunciation now."""
    found = label(numbers.in_words(row["text"]) or row["text"], dictionary)
    ipa = found.ipa
    if ipa is None:
        places = [n for n, t in enumerate(found.tokens) if t.kind in ("word", "number", "other", "name", "spelled")]
        parts = row["ipa"].split(" ")
        spans = [n for n, part in enumerate(parts) if set(part) & set(SOUNDS)]
        if len(places) == len(spans):
            for n, place in zip(places, spans, strict=True):
                token = found.tokens[n]
                entry = dictionary.get(token.text) or dictionary.get(token.text.lower())
                if token.kind == "word" and token.ipa and entry and entry.get("hand") and len(entry["readings"]) == 1:
                    parts[place] = re.sub("[" + re.escape(SOUNDS) + "]+", token.ipa, parts[place], count=1)
        ipa = one_main_stress(" ".join(parts))
    out = {**row, "ipa": ipa}
    if row.get("heteronyms"):
        sounds = ["".join(c for c in w if c in SOUNDS) for w in ipa.split()]
        kept = []
        for word, reading, place in row["heteronyms"]:
            options = [r["ipa"] for r in (dictionary.get(word) or dictionary.get(word.capitalize()) or {"readings": []})["readings"]]
            now = sounds[place] if len(ipa.split()) == len(row["ipa"].split()) else reading
            kept.append([word, now, place, options])
        out["heteronyms"] = kept
    return out


def joined(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    """Texts of two or three of the sentences: a caller may give more than one sentence."""
    ends = [row for row in rows if row["text"][-1:] in ".!?" and len(row["text"]) < 120]
    out = []
    while len(out) < count:
        part = rng.sample(ends, rng.choice((2, 2, 3)))
        text = " ".join(row["text"] for row in part)
        if len(text) <= MAX_CHARACTERS:
            out.append({"text": text, "ipa": " ".join(row["ipa"] for row in part), "source": "joined"})
    return out


def letter_rows(alphabet: str, words: Collection[str], spell: Callable[[str], str], usable: Callable[[str], bool], rng: random.Random) -> list[dict]:
    """Texts of two to five letters with spaces, half of them with a full stop. The letters that are also a word come more often."""
    found: dict[str, str] = {}
    while len(found) < LETTERS:
        letters = [rng.choice(sorted(words)) if rng.random() < 0.3 else rng.choice(alphabet) for _ in range(rng.choice((2, 3, 3, 3, 4, 4, 5)))]
        text = " ".join(letters)
        if usable(text):
            found.setdefault(text, spell("".join(letters)))
    return [{"text": text + "." * (n % 2), "ipa": ipa + "." * (n % 2), "source": "letters"} for n, (text, ipa) in enumerate(found.items())]


def phoneme_tests(name: str, language: str) -> list[dict]:
    """The texts of `texts/g2p/<name>_<language>.tsv`, each with the phonemes that a person chose."""
    lines = (ROOT / "texts" / "g2p" / f"{name}_{language}.tsv").read_text(encoding="utf-8").splitlines()
    return [dict(zip(("text", "ipa"), line.split("\t"), strict=True)) | {"source": name} for line in lines if line and line[0] != "#"]


def mark_corrected(rows: list[dict], before: Path | None) -> int:
    """Give the source `corrected` to the rows whose text lost each label that it has in the set `before` (its train.jsonl): the
    trainer can take them more often."""
    if before is None:
        return 0
    old, new = defaultdict(set), defaultdict(set)
    with before.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            old[row["text"]].add(row["ipa"])
    for row in rows:
        new[row["text"]].add(row["ipa"])
    changed = [row for row in rows if row["text"] in old and not old[row["text"]] & new[row["text"]]]
    for row in changed:
        row["source"] = "corrected"
    return len(changed)


def alphabet(rows: list[dict], before: Path | None) -> set[str]:
    """The characters of the model: those of the set `before`, because a training from its checkpoint needs the same ones, or
    those that `rows` have often enough."""
    if before is not None:
        return set(json.loads(before.with_name("manifest.json").read_text(encoding="utf-8"))["characters"])
    return {c for c, n in Counter(c for row in rows for c in row["text"]).items() if n >= RARE}


# In capitals these are another word, or can be one.
_OTHER_IN_CAPITALS = {"us", "it", "who", "am", "pm", "ad", "bc", "la", "dc", "id", "ok", "aids", "or", "mr", "mrs", "ms", "dr"}


def capitals(rows: list[dict], dictionary: dict, common: set[str], count: int, rng: random.Random,
             other=frozenset(_OTHER_IN_CAPITALS), letters=str.isascii) -> list[dict]:
    """The sentences with a word in capitals, or all of them: it is the same word ("THE END", "a NULL value"). The words
    with the fewest rows come first, so each common word is there. `other` has the words that are another word in capitals."""
    def can(word: str) -> bool:
        small = word.lower()
        return (len(word) > 1 and letters(word) and small in common and small not in other
                and word.upper() not in dictionary)

    out, used = [], Counter()
    for row in rng.sample(rows, len(rows)):
        if len(out) == count:
            break
        found = [m for m in WORD.finditer(row["text"]) if not (m.group().isupper() and len(m.group()) > 1)]
        good = [m for m in found if can(m.group())]
        if not good:
            continue
        if rng.random() < 0.25:
            if len(good) < sum(len(m.group()) > 1 for m in found) or len(row["text"]) > 90:
                continue
            chosen = good
        else:
            chosen = [min(good, key=lambda m: used[m.group().lower()])]
            if used[chosen[0].group().lower()] > 12:
                continue
        text = row["text"]
        for match in chosen:
            used[match.group().lower()] += 1
            text = text[: match.start()] + match.group().upper() + text[match.end() :]
        out.append({"text": text, "ipa": row["ipa"], "source": "capitals"})
    return out


def titles(rows: list[dict], dictionary: dict, names: list[str], count: int, rng: random.Random) -> list[dict]:
    """The sentences about Tom, with a title and a family name in his place ("Mr Jackson")."""
    out = []
    for row in rng.sample(rows, len(rows)):
        if len(out) == count:
            break
        if re.search(r"\bTom\b(?!')", row["text"]):
            title = rng.choice(("Mr", "Mr", "Mr", "mr", "Mrs", "Mrs", "mrs", "Ms", "Dr"))
            text = re.sub(r"\bTom\b(?!')", f"{title} {rng.choice(names)}", row["text"])
            if len(text) <= MAX_CHARACTERS and (ipa := label(text, dictionary).ipa):
                out.append({"text": text, "ipa": ipa, "source": "titles"})
    return out


def readings_frames() -> list[tuple[str, str, str]]:
    """(word, phonemes, frame) of `texts/g2p/readings_en.tsv`."""
    lines = (ROOT / "texts" / "g2p" / "readings_en.tsv").read_text(encoding="utf-8").splitlines()
    return [tuple(line.split("\t")) for line in lines if line and line[0] != "#"]


def frames(data: Path) -> list[str]:
    """The technical frames that Claude wrote."""
    return sorted({line.strip() for row in read_labels(data, "frame.answers") for line in row["answer"].splitlines() if "{" in line})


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
        return spelled, found.ipa, [(text, found.ipa)] if text != spelled else [], []
    out = [digits] + ([(text, found.ipa)] if text not in (spelled, digits[0]) else [])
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


def build(data: Path, texts: Path, aula: Path, before: Path | None = None) -> dict:
    dictionary = words.load(data)
    cues = aula_narration(aula)
    hard = hard_cases(ROOT / "texts" / "g2p" / "hard_en.tsv", dictionary)
    technical = hard_cases(ROOT / "texts" / "g2p" / "technical_en.tsv", dictionary)
    letters, corrections = phoneme_tests("letters", "en"), phoneme_tests("corrections", "en")
    first = {name: [json.loads(line) for line in (data / "tests" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
             for name in ("sentences", "heteronyms")}
    tests = {name: [correct(row, dictionary) for row in rows] for name, rows in first.items()}
    corrected = [{"set": name, "text": old["text"], "old": old["ipa"], "new": new["ipa"]} for name, rows in first.items()
                 for old, new in zip(rows, tests[name], strict=True) if old["ipa"] != new["ipa"]]
    testset = TestSet(cues + [row["text"] for row in technical])
    counts: Counter = Counter()
    never = {normalize(row["text"]) for row in hard + technical + letters + corrections + tests["sentences"] + tests["heteronyms"]}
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

    # A word is held out with all its forms, in small letters and capitals. A family with a common word stays in the training.
    known = {family(word) for word, count in frequency.items() if count > COMMON}
    known |= {family(word.lower()) for word, entry in dictionary.items() if entry.get("hand")}
    held_out = {key for word, entry in dictionary.items() if (key := family(word.lower())) not in known
                and bucket(key, HELD_OUT_NAMES if entry.get("second") else HELD_OUT_WORDS) == 0}

    tested = {w for rows in (hard, technical, letters, corrections, *tests.values(), [{"text": cue} for cue in cues])
              for row in rows for w in spoken_words(row["text"])}
    new = new_words(data, dictionary, frequency, tested)
    new_families = {family(row["text"].lower()) for rows in new.values() for row in rows}

    @functools.cache
    def held(word: str) -> bool:
        return family(word.lower()) in held_out or not new_families.isdisjoint(stems(word))

    # Words: each one alone, when it has one reading. A word that only a suffix rule gives must be in a sentence.
    train, test_words, test_names = [], [], []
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
        if not held(word):
            train.append(row)
        elif family(word.lower()) in held_out:
            (test_names if entry.get("second") else test_words).append(row)
        else:
            counts["words: of the families of the large tests"] += 1
    counts["words: train"], counts["words: held out"], counts["names: held out"] = len(train), len(test_words), len(test_names)

    rng = random.Random(SEED)
    rng.shuffle(certain)
    # First the sentences that the model learns most from: our own style, a heteronym, a number, a short question.
    heteronyms = {word for word, entry in dictionary.items() if len(entry["readings"]) > 1}

    def useful(row) -> bool:
        source, text, _, digits = row
        return source in ("aula-style", "libritts-r") or digits or (
            text.endswith("?") and len(text) < 25) or any(w in heteronyms for w in spoken_words(text)[1:])

    certain.sort(key=lambda row: not useful(row))
    rows = []
    for source, text, ipa, digits in certain:
        if any(held(w) for w in spoken_words(text)):
            counts["sentences: has a held-out word"] += 1
        elif len(rows) >= TRAIN_SENTENCES:
            counts["sentences: more than the limit"] += 1
        elif testset.match(text):
            counts["sentences: too close to aula's narration"] += 1
        else:
            rows.append({"text": text, "ipa": ipa, "source": source})
            rows += [{"text": t, "ipa": i, "source": "digits"} for t, i in digits]
            counts["sentences: in digits"] += len(digits)
    counts["sentences: train"] = len(rows)
    labelled = read_labels(data, "labelled")
    wrong = {row["text"] for row in read_labels(data, "wrong")}
    broken = {row["text"] for row in labelled
              if any(label(said, dictionary).ipa not in row["ipa"] for said in numbers.points(row["text"]))}
    counts["labelled: a number breaks the rule"] = len(broken)
    more = [row for row in labelled if row["text"] not in broken and normalize(row["text"]) not in never and len(row["text"]) <= MAX_CHARACTERS
            and not testset.match(row["text"]) and not any(held(w) for w in spoken_words(row["text"]))]
    counts["labelled: train"], counts["labelled: not used"] = len(more), len(labelled) - len(more)
    counts["sentences: Claude does not agree"] = sum(row["text"] in wrong for row in rows)
    rows = [row for row in rows if row["text"] not in wrong and normalize(row["text"]) not in never]
    rows += [{"text": row["text"], "ipa": one_main_stress(row["ipa"]), "source": row["source"]} for row in more]
    values = Values(sorted(w for w, n in frequency.items() if n >= 50 and 3 <= len(w) <= 9 and w.isascii() and w.isalpha()
                           and words.one_reading(w, dictionary) and not held(w)), dictionary)
    wanted = [(frame, "", "", FILLS) for frame in frames(data)]
    wanted += [(frame, word, reading, READING_FILLS) for word, reading, frame in readings_frames()]
    technical_rows = [row for frame, word, reading, fills in wanted for _ in range(fills)
                      if (row := fill(frame, values, rng, word, reading)) and not testset.match(row["text"]) and normalize(row["text"]) not in never
                      and not any(held(w) for w in spoken_words(row["text"]))]
    counts["technical: train"] = len(technical_rows)
    lines = (ROOT / "texts" / "g2p" / "frames_en.tsv").read_text(encoding="utf-8").splitlines()
    single = {row["text"]: row for frame in lines if frame and frame[0] != "#" for _ in range(PLACE_FILLS if "{place}" in frame else LETTER_FILLS)
              if (row := fill(frame, values, rng)) and normalize(row["text"]) not in never}
    single_rows = [{**row, "source": "letters"} for row in single.values()]
    groups = letter_rows("ABCDEFGHIJKLMNOPQRSTUVWXYZ", LETTER_WORDS, words.spell, lambda text: normalize(text) not in never, rng)
    counts["letters in a sentence: train"], counts["letters alone: train"] = len(single_rows), len(groups)
    common = {word for word, n in frequency.items() if n >= 20}
    upper = capitals(rows, dictionary, common, CAPITALS, rng)
    can = [row for row in train if row["text"].isascii() and row["text"].isalpha() and len(row["text"]) > 3
           and row["text"].islower() and frequency[row["text"]] and row["text"].upper() not in dictionary]
    upper += [{**row, "text": row["text"].upper()} for row in rng.sample(can, min(CAPITAL_WORDS, len(can)))]
    surnames = sorted(w for w, entry in dictionary.items() if w.istitle() and w.isalpha() and frequency[w.lower()] >= 20
                      and entry["readings"][0]["pos"] == ["name"] and not held(w))
    titled = [row for row in titles(rows, dictionary, surnames, TITLES, rng) if not testset.match(row["text"])
              and normalize(row["text"]) not in never]
    counts["capitals: train"], counts["titles: train"] = len(upper), len(titled)
    rows += technical_rows + upper + titled
    rows += joined(rows, round(len(rows) * JOINED), rng)
    train += rows + single_rows + groups
    clear = [row for row in train if not any(map(held, spoken_words(row["text"])))]
    counts["train: made row with a held-out word"] = len(train) - len(clear)
    train = clear
    counts["train: another label than before"] = mark_corrected(train, before)
    characters = alphabet(train, before)
    counts["train: malformed"] = sum(not right_shape(row["ipa"]) for row in train)
    train = [row for row in train if right_shape(row["ipa"])]
    possible = [row for row in train if characters.issuperset(row["text"])]
    counts["train: rare character"] = len(train) - len(possible)
    train = [row for row in possible if fits(row["text"], row["ipa"])]
    counts["train: more symbols than slots"] = len(possible) - len(train)
    rng.shuffle(train)

    narration = [label(clean(cue), dictionary) for cue in cues]
    reviewed = {line.split("\t")[0]: line.split("\t")[1] for line in
                (ROOT / "texts" / "g2p" / "aula_en_review.tsv").read_text(encoding="utf-8").splitlines() if line[0] != "#"}
    out = data / LANGUAGE
    out.mkdir(exist_ok=True)
    files = {
        "train": train, "words": test_words, "names": test_names, **new, **tests, "joined": joined(tests["sentences"], 500, rng),
        "technical": technical, "hard": hard, "letters": letters, "corrections": corrections, "corrected": corrected,
        "aula": [{"text": n.text, "ipa": ipa, "source": "aula"} for n in narration if (ipa := n.ipa or reviewed.get(n.text))],
        "unsure": [{"text": t, "source": s, "reasons": r} for s, t, r in unsure],
    }
    counts["aula: cues"], counts["aula: certain"] = len(cues), sum(n.ipa is not None for n in narration)
    for name, content in files.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in content)
    manifest = {
        "language": LANGUAGE, "symbols": SYMBOLS,
        "characters": "".join(sorted(characters)),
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
    parser.add_argument("--before", type=Path, help="the train.jsonl of the last model: rows with another label get the source `corrected`, and the characters are the same")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.data, args.texts, args.aula, args.before), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
