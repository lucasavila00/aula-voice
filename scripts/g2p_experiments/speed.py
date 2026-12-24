"""speed.py <model>...: ms for a sentence on one CPU thread (the model only), the models in turns; the median of 5 rounds."""

import sys
import time
import json
import statistics
import torch
from pathlib import Path
from aula_voice.g2p.model import load_model, Codec
from paths import ROOT

torch.set_num_threads(1)
T = [json.loads(line)["text"] for line in open(ROOT / "data/g2p-en-60/en-GB/sentences.jsonl")][:60]
M = [load_model(Path(p)) for p in sys.argv[1:]]
R = [[] for _ in M]
for _ in range(5):
    for m, r in zip(M, R):
        t = time.perf_counter()
        with torch.inference_mode():
            for x in T:
                ids = torch.from_numpy(Codec(m.config).encode(x))[None].long()
                m(ids, None)
        r.append(1000 * (time.perf_counter() - t) / len(T))
c = sum(map(len, T)) / len(T)
for p, r, m in zip(sys.argv[1:], R, M):
    print(
        Path(p).parent.name,
        round(statistics.median(r), 2),
        "ms a sentence of",
        round(c),
        "characters",
        sum(x.numel() for x in m.parameters()),
        "parameters",
    )
