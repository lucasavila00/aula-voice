"""steps.py <run> <run>...: the right rows (greedy output, no list, the first 1500 rows of a test) at equal steps."""

import json
import sys
from paths import ROOT

R = ROOT / "runs/"
N = {
    "new_words": 1000,
    "new_names": 500,
    "words": 106,
    "names": 38,
    "sentences": 1500,
    "joined": 500,
    "technical": 200,
    "letters": 785,
    "aula": 98,
    "hard": 70,
}
M = {
    r: {e["step"]: e for line in open(R / r / "metrics.jsonl") if '"heteronyms"' in line for e in [json.loads(line)]}
    for r in sys.argv[1:]
}
print("| Step | Run | two pronunciations | " + " | ".join(N) + " |")
for s in sorted(set.intersection(*map(set, M.values()))):
    if s % 5000 and s != 1000 * (s // 1000) or s % 5000 and s != max(set.intersection(*map(set, M.values()))):
        continue
    for r in M:
        e = M[r][s]
        print(
            f"| {s} | {r} | {100 * (1 - e['heteronyms']['reading_error']):.1f}% | "
            + " | ".join(str(round(n * (1 - e[k]["sentence_error"]))) for k, n in N.items())
            + " |"
        )
