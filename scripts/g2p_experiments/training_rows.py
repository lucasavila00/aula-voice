"""training_rows.py <run>...: is a model right on its own training rows? One training row for each place of the test, with the same word and pronunciation."""

import sys
import random
import torch

sys.path.insert(0, "scripts")
from collections import defaultdict, Counter
from difflib import SequenceMatcher
import multiprocessing as mp
import g2p_reader as g
from aula_voice.g2p import words
from aula_voice.g2p.choice import sounds_of
from aula_voice.g2p.model import load_model
from aula_voice.g2p.evaluate import outputs
from paths import ROOT

torch.set_num_threads(6)
D = ROOT / "data/g2p-en-63"
R = ROOT / "runs"
test = g.read(D / "en-GB/heteronyms.jsonl")
want = Counter((h[0].lower(), h[1]) for r in test for h in r["heteronyms"])
ws = {w for w, _ in want}


def go(r):
    return g.solved(r)


if __name__ == "__main__":
    import re

    g._dictionary.update(words.load(D))
    random.seed(4)
    rows = [
        r
        for r in g.read(D / "en-GB/train.jsonl")
        if " " in r["text"]
        and r["source"] not in ("joined", "frame", "digits", "capitals", "titles", "letters")
        and ws & set(re.findall("[a-z']+", r["text"].lower()))
    ]
    random.shuffle(rows)
    full = Counter()
    by = defaultdict(list)
    n = 0
    with mp.get_context("fork").Pool(8) as pool:
        for r, s in zip(rows, pool.imap(go, rows, 2000)):
            for q in s["questions"] if s else []:
                k = (q["word"], q["answer"])
                if len(by[k]) < want.get(k, 0):
                    by[k].append((r["text"], r["ipa"], q["place"], r["source"], k))
    tr = [x for v in by.values() for x in v]
    te = [(r["text"], r["ipa"], h[2], "test", (h[0].lower(), h[1])) for r in test for h in r["heteronyms"]]
    have = Counter(x[4] for x in tr)
    c = Counter()
    t2 = []
    for x in te:
        if c[x[4]] < have[x[4]]:
            c[x[4]] += 1
            t2.append(x)
    print("train places", len(tr), "test places with the same words", len(t2))
    for run in sys.argv[1:]:
        m = load_model(R / run / "g2p.safetensors")
        for name, S in (("train", tr), ("test", t2)):
            out = outputs(m, [x[0] for x in S])
            ok = [
                any(
                    b.a <= x[2] < b.a + b.size
                    for b in SequenceMatcher(None, sounds_of(x[1]), sounds_of(o), autojunk=False).get_matching_blocks()
                )
                for x, o in zip(S, out)
            ]
            full = sum(o == x[1] for x, o in zip(S, out))
            print(
                run,
                name,
                sum(ok),
                len(S),
                f"{100 * sum(ok) / len(S):.1f}%",
                "whole rows",
                f"{100 * full / len(S):.1f}%",
            )
            if name == "train" and run == sys.argv[1]:
                for a in ("new", "old"):
                    chosen = [k for x, k in zip(S, ok) if x[3].startswith("reader-") == (a == "new")]
                    print("   ", a, sum(chosen), len(chosen))
                bad = [(x[4], x[0][:90]) for x, k in zip(S, ok) if not k]
                print(random.sample(bad, min(12, len(bad))))
