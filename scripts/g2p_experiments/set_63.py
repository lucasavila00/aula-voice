"""The set of run 63: the base set with the labels that the encoder corrected, and the new sentences that it labelled."""

import json
import random
from collections import Counter
from aula_voice.g2p import words, data
from aula_voice.g2p.symbols import right_shape
from aula_voice.g2p.model import fits
from aula_voice.data.testset import TestSet
from paths import ROOT

out = ROOT / "data/g2p-en-63/en-GB"
W = ROOT / "runs/61-reader"


def rd(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


man = json.load(open(ROOT / "data/g2p-en-60/en-GB/manifest.json"))
C = set(man["characters"])
tests = [
    r["text"]
    for n in ("heteronyms", "sentences", "joined", "technical", "hard", "corrections", "letters", "aula")
    for r in rd(out / f"{n}.jsonl")
]
T = TestSet(tests)
held = {
    data.family(r["text"].lower()) for n in ("words", "names", "new_words", "new_names") for r in rd(out / f"{n}.jsonl")
}
old = rd(out / "train.jsonl")
seen = {r["text"] for r in old}
n = Counter()
new = []
for r in rd(W / "reader.jsonl"):
    t = r["text"]
    why = next(
        (
            k
            for k, b in (
                ("there", t in seen),
                ("characters", not C.issuperset(t)),
                ("shape", not right_shape(r["ipa"])),
                ("fits", not fits(t, r["ipa"])),
                ("held", any(not held.isdisjoint(data.stems(w)) for w in data.spoken_words(t))),
                ("test", bool(T.match(t))),
            )
            if b
        ),
        None,
    )
    n[why or "new"] += 1
    if not why:
        new.append(r)
        seen.add(t)
rows = old + new
random.Random(63).shuffle(rows)
(out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
man["files"]["train"] = words.file_sha256(out / "train.jsonl")
(out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
print(dict(n), len(rows), "rows")
