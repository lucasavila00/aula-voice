"""loops.py <model> <number>...: the looped model with another number of loops, no training. A loop after the last one uses its vector. Greedy output, no list."""

import sys
import json
import dataclasses
import torch
from pathlib import Path
from difflib import SequenceMatcher
from aula_voice.g2p.choice import sounds_of
from aula_voice.g2p.model import load_model
from aula_voice.g2p.evaluate import outputs
from paths import ROOT

torch.set_num_threads(6)
D = ROOT / "data/g2p-en-60/en-GB"


def rd(n):
    return [json.loads(line) for line in (D / f"{n}.jsonl").open()]


T = {n: rd(n) for n in ("heteronyms", "new_words", "new_names", "sentences")}
m = load_model(Path(sys.argv[1]))
own = m.config.loops
P = m.passes.detach().clone()
for k in map(int, sys.argv[2:]):
    m.config = dataclasses.replace(m.config, loops=k)
    m.passes = torch.nn.Parameter(torch.stack([P[min(i, own - 1)] for i in range(k)]))
    r = []
    for n, R in T.items():
        out = outputs(m, [x["text"] for x in R])
        if n == "heteronyms":
            c = t = 0
            for x, o in zip(R, out):
                b = SequenceMatcher(None, sounds_of(x["ipa"]), sounds_of(o), autojunk=False).get_matching_blocks()
                for h in x["heteronyms"]:
                    t += 1
                    c += any(q.a <= h[2] < q.a + q.size for q in b)
            r.append(f"places {c}/{t}")
        r.append(f"{n} {sum(o == x['ipa'] for o, x in zip(out, R))}/{len(R)}")
    print(k, "loops", " | ".join(r), flush=True)
