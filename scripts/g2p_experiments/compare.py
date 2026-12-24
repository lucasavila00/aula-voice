"""cmp.py <data> <base model> <model>... : each test, the rows that are right, and won/lost against the base, with p of a sign test."""

import sys
import math
from pathlib import Path
import torch
from difflib import SequenceMatcher
from aula_voice.g2p.evaluate import answers, read
from aula_voice.g2p.model import load_model

D = Path(sys.argv[1])
models = sys.argv[2:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(6)
N = "heteronym-places heteronyms new_words new_names words names sentences technical aula hard letters corrections".split()
N += ["programming"] * (D / "programming.jsonl").exists()
N += ["short"] * (D / "short.jsonl").exists()
R = {}
for m in models:
    model = load_model(Path(m)).to(dev)
    for n in N[1:]:
        rows = read(D / f"{n}.jsonl")
        out = [a.ipa for a in answers(model, [r["text"] for r in rows])]
        R[m, n] = [o == r["ipa"] for o, r in zip(out, rows)]
        if n == "heteronyms":
            p = []
            for r, o in zip(rows, out):
                bl = SequenceMatcher(None, r["ipa"].split(), o.split(), autojunk=False).get_matching_blocks()
                p += [any(b.a <= pl < b.a + b.size for b in bl) for _, _, pl, _ in r["heteronyms"]]
            R[m, N[0]] = p


def p(w, lost):
    n = w + lost
    k = min(w, lost)
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


print("| Test |" + " | ".join(Path(m).parent.name for m in models) + " |")
for n in N:
    a = R[models[0], n]
    s = f"| {n} | {sum(a)}/{len(a)}"
    for m in models[1:]:
        b = R[m, n]
        w = sum(y and not x for x, y in zip(a, b))
        lost = sum(x and not y for x, y in zip(a, b))
        s += f" | {sum(b)} (+{w} −{lost}, p={p(w, lost):.2g})"
    print(s + " |")

U = [n for n in N if n != N[0]]
s = "| all texts, one time |"
for m in models[1:]:
    w = sum(y and not x for n in U for x, y in zip(R[models[0], n], R[m, n]))
    lost = sum(x and not y for n in U for x, y in zip(R[models[0], n], R[m, n]))
    s += f" {sum(sum(R[m, n]) for n in U)}/{sum(len(R[m, n]) for n in U)} (+{w} −{lost}, p={p(w, lost):.2g}) |"
print(s, "first:", sum(sum(R[models[0], n]) for n in U))
