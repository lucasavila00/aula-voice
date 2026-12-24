"""set_73_front.py <name>: the set of run 63 with the texts that aula gives to the model, in the new folder data/<name>. The tests go
through the same step. About 5 minutes."""

import json
import random
import sys
from collections import Counter

from paths import ROOT

from aula_voice.data.testset import TestSet
from aula_voice.g2p import words
from aula_voice.g2p.data import english, family, hard_cases, spoken_words, stems
from aula_voice.g2p.data import ROOT as HERE
from aula_voice.g2p.model import fits
from aula_voice.g2p.symbols import right_shape

BASE, OUT = ROOT / "data/g2p-en-63", ROOT / "data" / sys.argv[1]
WORDS = ("words", "names", "new_words", "new_names")


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (BASE / f"en-GB/{name}.jsonl").read_text(encoding="utf-8").splitlines()]


dictionary = words.load(BASE)
step = english(dictionary)
tests = {name: read(name) for name in WORDS}
tests |= {name: step.test(read(name)) for name in ("heteronyms", "sentences", "corrections", "letters", "aula")}
tests |= {name: hard_cases(HERE / f"texts/g2p/{name}_en.tsv", dictionary) for name in ("hard", "technical")}

before = read("train")
old = {row["text"] for row in before}
rows, counts = step.through(before)
never = TestSet([row["text"] for name, content in tests.items() if name not in WORDS for row in content])
held = {family(row["text"].lower()) for name in WORDS for row in tests[name]}
manifest = json.loads((BASE / "en-GB/manifest.json").read_text(encoding="utf-8"))
characters = set(manifest["characters"])
train, taken = [], Counter()
for row in rows:
    text = row["text"]
    if text not in old:
        why = next(
            (
                name
                for name, bad in (
                    ("a character that the model does not have", not characters.issuperset(text)),
                    ("malformed", not right_shape(row["ipa"])),
                    ("more symbols than slots", not fits(text, row["ipa"])),
                    ("a held-out word", any(not held.isdisjoint(stems(word)) for word in spoken_words(text))),
                    ("near a test", bool(never.match(text))),
                )
                if bad
            ),
            None,
        )
        if why:
            counts[f"out: {why}"] += 1
            continue
    taken[row["source"]] += 1
    train.append(row)
random.Random(73).shuffle(train)
files = {"train": train, **tests}
step.refuse([row for name, content in files.items() for row in content])

(OUT / "en-GB").mkdir(parents=True)
for name in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
    (OUT / name).symlink_to(f"../{BASE.name}/{name}")
for name, content in files.items():
    (OUT / f"en-GB/{name}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in content), encoding="utf-8"
    )
sources = Counter(row["source"] for row in before)
manifest["counts"] = {
    "before": len(before),
    **counts,
    "after": len(train),
    "sources": {name: [sources[name], taken[name]] for name in sorted(sources)},
}
manifest["files"] = {name: words.file_sha256(OUT / f"en-GB/{name}.jsonl") for name in files}
(OUT / "en-GB/manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(manifest["counts"], indent=1), {name: len(content) for name, content in tests.items()})
