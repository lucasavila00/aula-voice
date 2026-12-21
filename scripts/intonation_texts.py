"""The intonation texts of issue #183: questions, exclamations, short replies and statements, for a set that
already has a text list.

    python scripts/intonation_texts.py --aula <aula clone> --base data/george/train.jsonl data/george/short.jsonl \
        --out data/george/intonation.jsonl

The base lists have few questions (3% of the George texts end in `?`, none has 1 to 3 words). This list adds
texts of each kind of `text_kinds.KINDS` until the base and this list together have the shares of `SHARES`
(#183's table). Lists and short statements are already above their share in the English base, so only
the other kinds get texts; a few short statements and question-and-answer texts are added too (`EXTRA`).

The texts come from `texts/intonation.txt` (written for this repository by an LLM, Claude), then from the
seeded templates below. Left out: a repeat (the same words and final mark), a text of the base lists, and a
text too close to the test set (aula's `projects/`). The list is the same on each run: fixed inputs and seed.
The script writes the count of each kind, of the base, of this list and of both.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aula_voice.data.testset import TestSet, normalize  # noqa: E402
from text_kinds import KINDS, kind  # noqa: E402

SEED = 183
ROOT = Path(__file__).resolve().parent.parent
HAND = ROOT / "texts" / "intonation.txt"
# Issue #183: the share of each kind in the whole list (base and new texts), by text count.
SHARES = {"yes/no question": 0.05, "wh- question": 0.05, "short question": 0.02, "tag question": 0.01,
          "exclamation": 0.03, "short statement": 0.02, "list": 0.03}
# Texts added beyond the shares: short statements with a strong end, and a question with its answer.
EXTRA = {"short statement": 150, "question and answer": 300, "question inside": 300}

N1 = ("cache", "queue", "server", "model", "gradient", "signal", "battery", "bridge", "engine", "river", "market",
      "contract", "budget", "kernel", "compiler", "recipe", "garden", "ticket", "train", "sensor", "camera", "loan",
      "deposit", "graph", "curve", "triangle", "circle", "vector", "matrix", "function", "label", "chapter", "window",
      "button", "file", "folder", "browser", "network", "router", "planet", "comet", "telescope", "virus", "cell",
      "protein", "magnet", "pendulum", "spring", "lever", "pump", "valve", "furnace", "reactor", "glacier",
      "volcano", "forest", "harbour", "museum", "library", "kitchen", "doctor", "teacher", "pilot", "driver",
      "farmer", "judge", "council", "company", "factory", "village", "letter", "parcel", "meeting", "report",
      "lecture", "experiment", "sample", "measurement", "estimate", "average", "error", "limit", "slope", "orbit")
N2 = ("caches", "servers", "models", "signals", "batteries", "bridges", "rivers", "markets", "prices", "rates",
      "banks", "loans", "graphs", "curves", "vectors", "numbers", "labels", "frames", "files", "tests", "results",
      "cells", "stars", "planets", "waves", "forces", "atoms", "molecules", "trees", "roads", "trains", "tickets",
      "students", "workers", "voters", "readers", "customers", "patients", "neighbours", "children", "rules",
      "steps", "layers", "weights", "samples", "errors", "limits", "orbits", "seasons", "tides")
ADJ = ("warm", "ready", "stable", "safe", "empty", "full", "correct", "fast enough", "too large", "still open",
       "broken", "finished", "up to date", "too slow", "really needed", "the same", "much bigger", "still running",
       "in the right place", "worth the cost", "accurate", "expensive", "dangerous", "visible from here", "stuck",
       "growing", "shrinking", "reliable", "late again", "free today")
ADJ2 = ("strange", "lovely", "clever", "terrible", "beautiful", "huge", "tiny", "brilliant", "awful", "wonderful",
        "fast", "slow", "simple", "odd")
# base, third person, past, past participle
VERB = (("check", "checks", "checked", "checked"), ("measure", "measures", "measured", "measured"),
        ("update", "updates", "updated", "updated"), ("cancel", "cancels", "cancelled", "cancelled"),
        ("sort", "sorts", "sorted", "sorted"), ("split", "splits", "split", "split"),
        ("merge", "merges", "merged", "merged"), ("move", "moves", "moved", "moved"),
        ("open", "opens", "opened", "opened"), ("close", "closes", "closed", "closed"),
        ("fix", "fixes", "fixed", "fixed"), ("test", "tests", "tested", "tested"),
        ("draw", "draws", "drew", "drawn"), ("read", "reads", "read", "read"), ("write", "writes", "wrote", "written"),
        ("build", "builds", "built", "built"), ("break", "breaks", "broke", "broken"), ("find", "finds", "found", "found"),
        ("change", "changes", "changed", "changed"), ("replace", "replaces", "replaced", "replaced"),
        ("clean", "cleans", "cleaned", "cleaned"), ("count", "counts", "counted", "counted"),
        ("heat", "heats", "heated", "heated"), ("cool", "cools", "cooled", "cooled"),
        ("follow", "follows", "followed", "followed"), ("explain", "explains", "explained", "explained"),
        ("approve", "approves", "approved", "approved"), ("reject", "rejects", "rejected", "rejected"),
        ("finish", "finishes", "finished", "finished"))
PREFIX = ("So", "Now", "But then", "In that case", "Then", "Well", "And", "But", "Tell me", "Honestly",
          "After all that", "Before we go on", "In the end", "At this point", "For a moment")


def pick(rng, seq):
    return seq[rng.randrange(len(seq))]


def words(r):
    return pick(r, N1), pick(r, N1), pick(r, N2), pick(r, ADJ), pick(r, VERB)


def yes_no(r):
    n, n2, p, a, (v, v3, vp, vpp) = words(r)
    return pick(r, (
        f"Is the {n} {a}?", f"Are the {p} {a}?", f"Does the {n} {v} the {n2}?", f"Do we {v} the {n} first?",
        f"Can you {v} the {n} for me?", f"Should we {v} the {p} before the {n}?", f"Did the {n} {v} the {n2} again?",
        f"Will the {n} still be {a} tomorrow?", f"Has anyone {vpp} the {n} yet?", f"Would it help to {v} the {n}?",
        f"Is there a {n} for the {p}?", f"Could the {n} be the cause?", f"Is that why the {n} is {a}?",
        f"Was the {n} {a} last time?", f"Have the {p} {vpp} the {n}?", f"Do the {p} {v} the {n} on their own?",
        f"Is the {n} {a}, or is it the {n2}?", f"Did you {v} the {n} yourself?", f"Can the {p} {v} the {n}?",
        f"Is it the {n} that {v3} the {p}?"))


def wh(r):
    n, n2, p, a, (v, v3, vp, vpp) = words(r)
    return pick(r, (
        f"What does the {n} do?", f"Where does the {n} go after the {n2}?", f"Why is the {n} {a}?",
        f"How do we {v} the {n}?", f"Which {n} should we {v} first?", f"When does the {n} {v} the {n2}?",
        f"Who {vp} the {n}?", f"How long does the {n} take?", f"What happens when the {n} is {a}?",
        f"How many {p} does the {n} need?", f"Why would anyone {v} the {n}?", f"What makes the {n} so {pick(r, ADJ2)}?",
        f"Where are the {p} now?", f"Why did the {n} {v} the {p}?", f"How often do the {p} {v} the {n}?",
        f"What did the {n} look like before?", f"Which of the {p} is {a}?", f"How can the {n} be {a}?",
        f"What would change if the {n} were {a}?", f"Why do the {p} {v} the {n} at all?"))


def short_q(r):
    n, p = pick(r, N1), pick(r, N2)
    return pick(r, (f"The {n}?", f"Your {n}?", f"Which {n}?", f"Why the {n}?", f"Another {n}?", f"This {n}?",
                    f"All the {p}?", f"Which {p}?", f"Both {p}?", f"The {p}?", f"More {p}?", f"A {n}?"))


def tag(r):
    n, n2, p, a, (v, v3, vp, vpp) = words(r)
    return pick(r, (
        f"The {n} is {a}, isn't it?", f"The {n} isn't {a}, is it?", f"The {p} are {a}, aren't they?",
        f"We can {v} the {n}, can't we?", f"You {vp} the {n}, didn't you?", f"It {v3} the {n}, doesn't it?",
        f"That was the {n}, wasn't it?", f"We should {v} the {n}, shouldn't we?",
        f"The {n} won't {v} the {n2}, will it?", f"Let's {v} the {n}, shall we?", f"The {n} is {a}, right?",
        f"You haven't {vpp} the {n}, have you?", f"The {p} {v} the {n}, don't they?",
        f"Nobody {vp} the {n}, did they?", f"The {n} was {a}, wasn't it?"))


def exclaim(r):
    n, _, p, a, (v, v3, vp, vpp) = words(r)
    a2 = pick(r, ADJ2)
    return pick(r, (
        f"What a {a2} {n}!", f"How {a2} that {n} is!", f"The {n} is {a}!", f"Stop the {n}!", f"Look at the {n}!",
        f"That's the {n}!", f"The {p} are {a}!", f"Don't {v} the {n}!", f"We {vp} the {n}!", f"Never {v} the {n}!",
        f"Mind the {n}!", f"The {n} actually works!", f"What {a2} {p}!", f"So many {p}!", f"Not the {n} again!"))


def short_s(r):
    n, p = pick(r, N1), pick(r, N2)
    return pick(r, (f"The {n}.", f"Not the {n}.", f"Only the {p}.", f"Just the {n}.", f"Both {p}.",
                    f"No {p}.", f"The {n}, mostly.", f"That's the {n}."))


def q_and_a(r):
    n, n2, p, a, _ = words(r)
    question = pick(r, (yes_no, wh))(r)
    answer = pick(r, (f"Because the {n} is {a}.", "Not yet.", f"Yes, the {n} does.", f"Only when the {n} is {a}.",
                      f"No. The {p} are.", "It depends.", f"The {n2}, mostly.", "Nobody knows for sure.",
                      f"Let's look at the {n}.", "Good question."))
    return f"{question} {answer}"


def inside(r):
    n, a = pick(r, N1), pick(r, ADJ)
    question = pick(r, (yes_no, wh))(r)
    head = pick(r, (f"{pick(r, PREFIX)}, ", f"If the {n} is {a}, ", f"The {n} is {a}. ", f"Before we look at the {n}, "))
    return head + (question[0].lower() + question[1:] if head.endswith(", ") else question)


MAKERS = {"yes/no question": yes_no, "wh- question": wh, "short question": short_q, "tag question": tag,
          "exclamation": exclaim, "short statement": short_s, "question and answer": q_and_a, "question inside": inside}


def hand(path=HAND):
    out, section = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = " ".join(line.split())
        if line.startswith("## "):
            section = line[3:]
        elif line and not line.startswith("#"):
            out.setdefault(section, []).append(line)
    return out


def targets(base: Counter, total: int) -> dict:
    """New texts per kind: the base and the new texts together have SHARES. A kind above its share gets none."""
    need = {k: s for k, s in SHARES.items() if base[k] < s * total}
    s = sum(need.values())
    n = (s * total - sum(base[k] for k in need)) / (1 - s)   # the new texts: sum of (s_k (total + n) - base_k) = n
    return {k: max(0, round(v * (total + n) - base[k])) for k, v in need.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aula", type=Path, required=True, help="a clone of aula: its projects/ are the test set")
    p.add_argument("--base", type=Path, nargs="+", required=True, help="the text lists of the set")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    base_rows = [json.loads(line) for f in args.base for line in f.read_text(encoding="utf-8").splitlines() if line]
    base = Counter(kind(r["text"]) for r in base_rows)
    seen = {(normalize(r["text"]), r["text"].rstrip()[-1:]) for r in base_rows}
    testset = TestSet.from_aula(args.aula)
    want = targets(base, len(base_rows))
    for k, n in EXTRA.items():
        want[k] = want.get(k, 0) + n
    rng = random.Random(SEED)
    written, rows, refused = Counter(), [], Counter()

    def offer(group, text):
        key = (normalize(text), text.rstrip()[-1:])
        if key in seen:
            refused["repeat or in the base"] += 1
            return
        if testset.match(text):
            refused["test set"] += 1
            return
        seen.add(key)
        rows.append((group, text))
        written[group] += 1

    lines = hand()
    for group, n in want.items():
        for text in lines.get(group, []):
            if written[group] >= n:
                break
            offer(group, text)
        tries = 0
        while written[group] < n and tries < 200 * n:
            tries += 1
            offer(group, MAKERS[group](rng))
    rng.shuffle(rows)
    numbers = Counter()
    out = []
    for group, text in rows:
        source = "intonation-" + group.replace("/", "-").replace(" ", "-").replace("--", "-")
        numbers[source] += 1
        out.append(json.dumps({"id": f"{source}-{numbers[source]:05d}", "source": source, "text": text}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    new = Counter(kind(t) for _, t in rows)
    both = base + new
    total = sum(both.values())
    print(json.dumps({
        "texts": len(rows), "by_group": dict(written), "left_out": dict(refused),
        "kinds": {k: {"base": base[k], "new": new[k], "both": both[k], "share": round(both[k] / total, 4)} for k in KINDS},
    }, indent=1))
    print(f"{len(rows)} texts in {args.out}")


if __name__ == "__main__":
    main()
