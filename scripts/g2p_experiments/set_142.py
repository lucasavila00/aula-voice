"""set_142.py <base> <new>: the set data/<base> with rows that are only a word with a hyphen ("take-off", "Word-for-word."). The phonemes
of a word are those that it has most often in the sentences of the set.

The new test `alone` has common words with a hyphen, each alone. The training has them only in sentences."""

import json
import random
import re
import sys
from collections import Counter, defaultdict

from paths import ROOT
from set_78 import reader

from aula_voice.g2p import words
from aula_voice.g2p.choice import HYPHEN
from aula_voice.g2p.model import slots
from aula_voice.g2p.symbols import SOUNDS

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*(?:-[^\W_]+(?:['’][^\W_]+)*)+")
SPOKEN = re.compile(f"[{SOUNDS}]+(?:-[{SOUNDS}]+)*")
SURE = 0.7  # the part of the sentences that must have the same phonemes
COMMON, HELD_OUT = 10, 300
MARKS = "!?,:;…"


def readings(rows: list[dict]) -> dict[str, Counter]:
    """The phonemes of each word with a hyphen, from the rows whose words and phonemes line up."""
    found = defaultdict(Counter)
    for row in rows:
        if HYPHEN in row["ipa"]:
            text = [part for part in row["text"].split() if any(map(str.isalnum, part))]
            spoken = [part for part in row["ipa"].split() if SPOKEN.search(part)]
            if len(text) == len(spoken):
                for part, ipa in zip(text, spoken):
                    word, said = WORD.search(part), SPOKEN.search(ipa)[0]
                    if word and word[0].count(HYPHEN) == said.count(HYPHEN):
                        found[word[0].lower()][said] += 1
    return found


def fits(row: dict) -> bool:
    """The model has a place for each symbol. A short text with many letter names ("w-w-work") can have too few."""
    return sum(map(slots, row["text"])) >= len(row["ipa"])


def main() -> None:
    base, out = (ROOT / "data" / name for name in sys.argv[1:3])
    source, target = base / "en-GB", out / "en-GB"
    target.mkdir(parents=True)
    rows = list(reader.read(source / "train.jsonl"))
    known = {}
    for word, said in readings(rows).items():
        ipa, count = said.most_common(1)[0]
        if count >= SURE * said.total():
            known[word] = ipa, said.total()
    dice = random.Random(142)
    held = set(dice.sample(sorted(word for word, (_, count) in known.items() if count >= COMMON), HELD_OUT))
    new = []
    for word, (ipa, count) in sorted(known.items()):
        if word not in held:
            marks = ["", ".", *dice.sample(MARKS, 2)] if count > 1 else [dice.choice(["", ".", *MARKS])]
            new += [
                {
                    "text": (word.capitalize() if dice.random() < 0.5 else word) + mark,
                    "ipa": ipa + mark,
                    "source": "hyphen-alone",
                }
                for mark in marks
            ]
    new = [row for row in new if fits(row)]
    rows = [row for row in rows if row["text"].strip(" .!?,:;…").lower() not in held]
    reader.write(target / "train.jsonl", rows + new)
    reader.write(
        target / "alone.jsonl",
        [{"text": word, "ipa": known[word][0], "source": "hyphen-alone"} for word in sorted(held)],
    )
    for file in source.glob("*.jsonl"):
        if file.stem != "train":
            (target / file.name).hardlink_to(file)
    for name in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
        (out / name).symlink_to(f"../{base.name}/{name}")
    (target / "label").symlink_to("../../g2p-en-63/en-GB/label")
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["files"] = {file.stem: words.file_sha256(file) for file in target.glob("*.jsonl")}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(len(known), "words,", len(new), "new rows,", len(rows) + len(new), "rows")


if __name__ == "__main__":
    main()
