"""won_and_lost.py <run> <run>: which rows and which words of the tests the second run wins and loses."""

import json
import sys
import torch
from collections import Counter
from difflib import SequenceMatcher
from aula_voice.g2p.choice import sounds_of
from aula_voice.g2p.model import load_model
from aula_voice.g2p.evaluate import answers
from paths import ROOT

torch.set_num_threads(6)
D = ROOT / "data/g2p-en-60/en-GB"
R = ROOT / "runs"


def rd(n):
    return [json.loads(line) for line in (D / f"{n}.jsonl").open()]


A, B = [load_model(R / p / "g2p-with-list.safetensors") for p in sys.argv[1:3]]
for n in ("aula", "hard", "technical", "sentences"):
    T = rd(n)
    a = [x.ipa for x in answers(A, [r["text"] for r in T])]
    b = [x.ipa for x in answers(B, [r["text"] for r in T])]
    for r, x, y in zip(T, a, b):
        if (x == r["ipa"]) != (y == r["ipa"]):
            g = sounds_of(r["ipa"])
            z = sounds_of(y if x == r["ipa"] else x)
            print(
                n,
                "LOST" if x == r["ipa"] else "won",
                [
                    (g[i1:i2], z[j1:j2])
                    for t, i1, i2, j1, j2 in SequenceMatcher(None, g, z, autojunk=False).get_opcodes()
                    if t != "equal"
                ],
                r["text"][:90],
            )
T = rd("heteronyms")
a = [x.ipa for x in answers(A, [r["text"] for r in T])]
b = [x.ipa for x in answers(B, [r["text"] for r in T])]
W = Counter()
L = Counter()
S = Counter()
ex = []


def ok(r, o, p):
    return any(
        m.a <= p < m.a + m.size
        for m in SequenceMatcher(None, sounds_of(r["ipa"]), sounds_of(o), autojunk=False).get_matching_blocks()
    )


for r, x, y in zip(T, a, b):
    for h in r["heteronyms"]:
        u, v = ok(r, x, h[2]), ok(r, y, h[2])
        k = (h[0].lower(), h[1])
        if v and not u:
            W[k] += 1
        if u and not v:
            L[k] += 1
            ex.append((k, r["text"][:100]))
        if not v:
            S[k] += 1
print("WON", W.most_common(25))
print("LOST", L.most_common(25))
print("STILL", sum(S.values()), S.most_common(60))
for e in ex[:30]:
    print(e)
