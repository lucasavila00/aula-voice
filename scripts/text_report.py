"""Checks of a training text list (issue #3): the share per source, the length histogram, and the
diphone coverage of the training phonemes against the phonemes of the cues of aula's `projects/`.

    uv run python scripts/text_report.py --texts data/texts/train.jsonl --aula ../aula
    uv run python scripts/text_report.py --texts data/texts/train.jsonl --aula ../aula --fit 120

The phonemes and token counts come from aula's own text code (`aula tokens`, aula_text.py).

`--fit N` runs Kokoro `bf_emma` on the CPU on N texts of the list (a seeded sample) and on the cues,
and fits seconds = a + tokens / b: the length estimate of training_texts.py.

Diphones: pairs of neighbouring phonemes. The stress marks are left out, punctuation is left out, and
a word boundary is the symbol `#`, so pairs across words count too.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aula_voice.data.testset import TestSet, chapter_cues  # noqa: E402
from aula_voice import aula_text  # noqa: E402
from aula_voice.text import VOCAB  # noqa: E402
from training_texts import estimate_seconds  # noqa: E402

STRESS = set("ˈˌ")
PUNCTUATION = set(';:,.!?¡¿—…"«»“”()')
RARE = 10


def symbols(phonemes: str) -> list[str]:
    out = []
    for p in phonemes:
        if p in STRESS or p not in VOCAB:
            continue
        if p == " " or p in PUNCTUATION:
            if out and out[-1] != "#":
                out.append("#")
            continue
        out.append(p)
    return out


def diphones(phonemes: str) -> list[str]:
    s = ["#", *symbols(phonemes), "#"]
    return [a + b for a, b in zip(s, s[1:]) if not (a == "#" and b == "#")]


def tokens_of(texts: list[str]) -> list[tuple[str, int]]:
    """For each text, its phonemes and its token count, from aula's own text code (`aula tokens`)."""
    batches = aula_text.token_batches(texts, aula_text.checkout())
    return [(" ".join(b["phonemes"] for b in bs), sum(len(b["ids"]) for b in bs)) for bs in batches]


def cues_of(aula: Path) -> list[str]:
    files = sorted((aula / "projects").glob("*/*.ts"))
    return [cue for path in files for cue in chapter_cues(path.read_text(encoding="utf-8"))]


def histogram(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return counts


def fit(rows, cues, count, kokoro_dir):
    from aula_voice.data.kokoro import Kokoro

    kokoro = Kokoro(kokoro_dir, "cpu")
    sample = random.Random(0).sample(rows, count)
    points = []
    texts = [r["text"] for r in sample] + cues
    for batches in aula_text.token_batches(texts, aula_text.checkout()):
        if len(batches) != 1:
            continue
        ids = batches[0]["ids"]
        if not ids:
            continue
        audio, _ = kokoro(ids, 1.0)
        points.append((len(ids), len(audio) / 24000))
    x, y = np.array(points, dtype=float).T
    slope, intercept = np.polyfit(x, y, 1)
    error = y - (intercept + slope * x)
    old = y - np.array([estimate_seconds(int(t)) for t in x])
    return {
        "texts": len(points),
        "a_seconds": round(float(intercept), 3),
        "b_tokens_per_second": round(float(1 / slope), 2),
        "fit_error_s": {
            "mean_abs": round(float(np.abs(error).mean()), 3),
            "max_abs": round(float(np.abs(error).max()), 3),
        },
        "current_estimate_error_s": {
            "mean": round(float(old.mean()), 3),
            "mean_abs": round(float(np.abs(old).mean()), 3),
        },
        "tokens_per_second_of_speech": round(float(x.sum() / y.sum()), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--aula", type=Path, required=True)
    parser.add_argument("--fit", type=int, default=0, help="texts to speak with Kokoro on the CPU (0: none)")
    parser.add_argument("--kokoro", type=Path, default=Path("data/kokoro"))
    parser.add_argument("--json", type=Path, help="also write the full result here")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.texts.read_text(encoding="utf-8").splitlines() if line]
    cues = cues_of(args.aula)
    result = {}

    # Lengths and shares.
    seconds = defaultdict(list)
    train = Counter()
    for row, (phonemes, count) in zip(rows, tokens_of([r["text"] for r in rows])):
        seconds[row["source"]].append(estimate_seconds(count) / row.get("speed", 1.0))
        train.update(diphones(phonemes))
    total = sum(sum(v) for v in seconds.values())
    result["clips"] = len(rows)
    result["estimated_hours"] = round(total / 3600, 2)
    result["per_source"] = {
        s: {
            "clips": len(v),
            "clip_share": round(len(v) / len(rows), 3),
            "hours": round(sum(v) / 3600, 2),
            "time_share": round(sum(v) / total, 3),
            "mean_s": round(float(np.mean(v)), 2),
        }
        for s, v in sorted(seconds.items())
    }
    edges = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    every = [x for v in seconds.values() for x in v]
    result["length_edges_s"] = edges
    result["length_histogram"] = histogram(every, edges).tolist()
    result["length_histogram_per_source"] = {s: histogram(v, edges).tolist() for s, v in sorted(seconds.items())}
    result["length_mean_s"] = round(float(np.mean(every)), 2)
    result["length_median_s"] = round(float(np.median(every)), 2)

    # The cues: lengths (aula sends batches of at most 510 tokens) and diphones.
    test = Counter()
    cue_tokens = []
    for phonemes, count in tokens_of(cues):
        cue_tokens.append(count)
        test.update(diphones(phonemes))
    cue_seconds = [estimate_seconds(t) for t in cue_tokens]
    result["cues"] = {
        "count": len(cues),
        "estimated_seconds_max": round(max(cue_seconds), 1),
        "over_15_s": sum(s > 15 for s in cue_seconds),
        "over_510_tokens": sum(t > 510 for t in cue_tokens),
        "histogram_edges_s": [0, 2, 5, 10, 15, 20, 25, 30, 40, 60],
        "histogram": histogram(cue_seconds, [0, 2, 5, 10, 15, 20, 25, 30, 40, 60]).tolist(),
    }

    covered = sum(n for d, n in test.items() if train[d] > 0)
    well = sum(n for d, n in test.items() if train[d] >= RARE)
    missing = sorted(((d, n) for d, n in test.items() if train[d] == 0), key=lambda x: -x[1])
    rare = sorted(((d, n, train[d]) for d, n in test.items() if 0 < train[d] < RARE), key=lambda x: -x[1])
    result["diphones"] = {
        "test_types": len(test),
        "test_tokens": sum(test.values()),
        "train_types": len(train),
        "test_types_missing": len(missing),
        "test_types_rare": len(rare),
        "test_tokens_covered": round(covered / sum(test.values()), 5),
        "test_tokens_covered_10_times": round(well / sum(test.values()), 5),
        "missing": [f"{d} ({n} in the cues)" for d, n in missing],
        "rare": [f"{d} ({n} in the cues, {t} in training)" for d, n, t in rare],
        "least_in_training": [
            f"{d} ({train[d]} in training, {n} in the cues)"
            for d, n in sorted(test.items(), key=lambda x: train[x[0]])[:20]
        ],
        "train_rare_types": sum(1 for n in train.values() if n < RARE),
    }
    if args.fit:
        result["fit"] = fit(rows, cues, args.fit, args.kokoro)
    testset = TestSet(cues)
    result["test_set_matches_in_list"] = sum(1 for r in rows if testset.match(r["text"]))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
