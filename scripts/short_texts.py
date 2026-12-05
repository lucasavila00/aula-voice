"""The short texts of issue #111: single words, headings and phrases of 2 to 4 words.

    uv run --frozen python scripts/short_texts.py --aula <aula clone at the pinned commit> \
        --base data/sets/full-012-kokoro-f0-phonevoice-durfix --out data/texts/short.jsonl

The narrator breaks on one-word headings ("Pitch", "Energy"): the training set had no text this short.
This list is the input of a set of short clips (`python -m aula_voice.data build ... --min-seconds 0
--exact-words 2`), which merge.py joins to the base set.

| Source | Texts | Speed | From |
| --- | --- | --- | --- |
| short-tech | all | 0.9 | `texts/short_headings.txt`: technical one-word headings |
| short-heading | all | 0.9 | the headings of 4 words or fewer: `texts/headings.txt`, the chapter names of `texts/aula_examples_style.txt` and the batch names of `texts/aula_style.txt` |
| short-word | `WORDS` | 0.9 or 1 | content words of the aula-style prose |
| short-phrase | `PHRASES` | 0.9 or 1 | runs of 2 to 4 words of the aula-style prose, that do not start or end with a small word |

A heading has a capital first letter and no final mark, and aula speaks it at 0.9. Half of the words and
phrases are headings so (a capital first letter, speed 0.9); the other half stay as in the prose (speed 1).

Left out: a text that is in the base set (the same words after `testset.normalize`), a repeat, and a text
too close to the test set (aula's `projects/`). The list is the same on each run: fixed inputs and seeds.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aula_voice.data.testset import TestSet, normalize  # noqa: E402

SEED = 111
WORDS = 1000
PHRASES = 1350
HEADING_SPEED = 0.9
HEADING_SHARE = 0.5
MAX_WORDS = 4

ROOT = Path(__file__).resolve().parent.parent
TECH = ROOT / "texts" / "short_headings.txt"
HEADINGS = ROOT / "texts" / "headings.txt"
PROSE = ROOT / "texts" / "aula_style.txt"
EXAMPLES_STYLE = ROOT / "texts" / "aula_examples_style.txt"

# Small words: a word or a phrase does not start or end with one.
SMALL = set(
    """a an the and or but nor so yet of in on at to for from by with into onto over under about as than then
    that this these those it its it's is are was were be been being am do does did done has have had having
    i you he she we they me him her us them my your his our their not no if when while where which who whom
    whose what how why can could will would shall should may might must also only just very more most much
    many some any each every all both few other such own same too there here up down out off again once
    one two three four five six seven eight nine ten first second next last new old now still even back
    get gets got make makes made let lets say says said like way ways thing things""".split()
)
WORD = re.compile(r"^[A-Za-z][a-z]+(?:-[a-z]+)?$")
CHUNK = re.compile(r"[^.,;:!?()\"“”—]+")


def plain_lines(path: Path) -> list[str]:
    """The lines of a text file that are not comments (`#`)."""
    return [" ".join(line.split()) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def as_heading(text: str) -> str:
    """A heading: a capital first letter, no final mark."""
    text = text.strip().rstrip(".!?:;,")
    return text[:1].upper() + text[1:]


def heading_texts() -> list[str]:
    """Headings of `MAX_WORDS` words or fewer: `texts/headings.txt`, the chapter names of the examples-style
    narration ("# Topic: Name") and the batch names of the aula-style prose ("# batch 01: web browsers")."""
    out = [line for line in plain_lines(HEADINGS)]
    for path in (EXAMPLES_STYLE, PROSE):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^#\s*(?:batch \d+|[^:]+):\s*(.+)$", line)
            if match and "," not in match.group(1):
                out.append(match.group(1))
    return [as_heading(t) for t in out if 1 <= len(t.split()) <= MAX_WORDS]


def prose_chunks() -> list[list[str]]:
    """The runs of words between punctuation marks of the aula-style prose."""
    chunks = []
    for path in (PROSE, EXAMPLES_STYLE):
        for line in plain_lines(path):
            for chunk in CHUNK.findall(line):
                words = chunk.split()
                if words:
                    chunks.append(words)
    return chunks


def content_words(chunks: list[list[str]]) -> list[str]:
    """Each content word once (lower case, 4 letters or more, not a small word), in first-seen order."""
    seen, out = set(), []
    for words in chunks:
        for word in words:
            low = word.lower()
            if WORD.match(word) and len(low) >= 4 and low not in SMALL and low not in seen:
                seen.add(low)
                out.append(low)
    return out


def phrases(chunks: list[list[str]], rng: random.Random) -> list[str]:
    """One run of 2 to 4 plain words from each chunk that has one: the words are letters only, and the
    first and last are not small words."""
    out = []
    for words in chunks:
        size = rng.randint(2, MAX_WORDS)
        starts = list(range(len(words) - size + 1))
        rng.shuffle(starts)
        for start in starts:
            run = words[start:start + size]
            if all(WORD.match(w) or w.lower() in SMALL for w in run) and \
                    run[0].lower() not in SMALL and run[-1].lower() not in SMALL:
                out.append(" ".join(run))
                break
    return out


def base_texts(base: Path | None) -> set[str]:
    """The normalized texts of every row (kept or not) of a set."""
    if base is None:
        return set()
    manifest = json.loads((base / "manifest.json").read_text())
    out = set()
    for name in manifest["shard_dirs"]:
        for line in (base / name / "rows.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                out.add(normalize(json.loads(line)["text"]))
    return out


def build(testset: TestSet, base: set[str], seed: int = SEED, words: int = WORDS, count: int = PHRASES):
    """The rows (source, text, speed) and the counts of what was left out."""
    rng = random.Random(seed)
    seen = set(base)
    left = Counter()
    rows = []

    def add(source, texts, limit=None, speeds=None):
        kept = 0
        for i, text in enumerate(texts):
            if limit is not None and kept >= limit:
                break
            speed = speeds[i] if speeds else HEADING_SPEED
            if speeds and speed == HEADING_SPEED:
                text = as_heading(text)
            key = normalize(text)
            if not key or key in seen:
                left[f"{source}: {'base set' if key in base else 'repeat'}"] += 1
                continue
            if testset.match(text):
                left[f"{source}: test set"] += 1
                continue
            seen.add(key)
            rows.append((source, text, speed))
            kept += 1

    add("short-tech", [as_heading(t) for t in plain_lines(TECH)])
    add("short-heading", heading_texts())
    chunks = prose_chunks()
    pool = content_words(chunks)
    rng.shuffle(pool)
    add("short-word", pool, words, [HEADING_SPEED if rng.random() < HEADING_SHARE else 1.0 for _ in pool])
    runs = phrases(chunks, rng)
    rng.shuffle(runs)
    add("short-phrase", runs, count, [HEADING_SPEED if rng.random() < HEADING_SHARE else 1.0 for _ in runs])
    rng.shuffle(rows)
    return rows, left


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aula", type=Path, required=True, help="a clone of aula: its projects/ are the test set")
    parser.add_argument("--base", type=Path, help="the set that these clips join: its texts are left out")
    parser.add_argument("--out", type=Path, default=Path("data/texts/short.jsonl"))
    args = parser.parse_args()
    rows, left = build(TestSet.from_aula(args.aula), base_texts(args.base))
    numbers = Counter()
    lines = []
    for source, text, speed in rows:
        numbers[source] += 1
        row = {"id": f"{source}-{numbers[source]:05d}", "source": source, "text": text}
        if speed != 1.0:
            row["speed"] = speed
        lines.append(json.dumps(row, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    words = Counter(min(len(t.split()), MAX_WORDS) for _, t, _ in rows)
    print(json.dumps({"texts": len(rows), "per_source": dict(numbers), "words": dict(sorted(words.items())),
                      "heading_speed": sum(s != 1.0 for *_, s in rows), "left_out": dict(sorted(left.items()))},
                     indent=1))
    print(f"{len(rows)} texts in {args.out}")


if __name__ == "__main__":
    main()
