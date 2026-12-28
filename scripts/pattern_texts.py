"""The texts of data/george/full-148-patterns that are new: the sentence patterns that the set of George almost never has.

    python scripts/pattern_texts.py --candidates <out of pattern_candidates.py> --base <the set of today> --aula <aula clone> --out texts/patterns.jsonl

| Source | License |
| --- | --- |
| Books of Project Gutenberg, from the file of the Common Pile that g2p_reader.py pins | public domain |
| `texts/patterns.txt`, written for this repository by an LLM (Claude) | Apache-2.0 (this repository) |

`WANTED` has the number of texts of each pattern. The larger the gap, the larger the number. Inside a pattern, the tags, the names and the
lengths take turns, so no single one is most of it. Left out: a text of the base set, a text too close to a validation clip, to aula's
`projects/` or to `HEARD` (the sentences that we listen to), and a text with a word that aula does not read whole.

The list starts with the largest gaps (`FIRST` of each pattern), so the first part of the recordings is already a useful set.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from aula_voice.data.testset import TestSet, normalize
from aula_voice.g2p.front import whole
from text_patterns import ADDRESS, KINDS, WORD, patterns, read, sentences, tag

SEED = 148
OWN = Path(__file__).resolve().parent.parent / "texts" / "patterns.txt"
GROUPS = {"tag": "tag at the end", "name or please": "name, title or please at the end", "short question": "question of one or two words",
          "list": "list of 3 to 5"}
# pattern: (texts in the first part, texts in all)
WANTED = {"tag at the end": (680, 680), "tag question": (170, 330), "name, title or please at the end": (260, 560), "yes/no question": (60, 240),
          "wh- question": (60, 200), "question of one or two words": (50, 100), "aside": (170, 800), "quote, speaker in the middle": (130, 520),
          "quote, speaker at the end": (130, 520), "contrast": (40, 600), "list of 3 to 5": (40, 500), "colon or semicolon": (0, 420),
          "technical": (0, 130), "two or three sentences": (0, 250), "1 to 4 words": (0, 150)}
# The words that people say most get their number first. Then all the others take turns, up to `EACH`.
MOST = {"you know": 75, "you see": 40, "i think": 30, "i suppose": 40, "of course": 35, "i believe": 20, "too": 20, "then": 20, "though": 20,
        "sir": 45, "please": 50}
EACH = 25
ENOUGH = 45_000  # of the books' sentences, by chance
HEARD = ["Mock thunder has been made by various peoples as a rain-charm.", "And he must be buried, you know.", "The old man was ghastly pale.",
         "In twenty thirteen, the daily reading.", "It sounds nicer than it seems in the book.",
         "With only a subject, the agent researches first.", "Subtract three x.", "Each stash entry stays.",
         "If some weights are negative, use Bellman-Ford instead."]
DIALECT = re.compile(r"\b(?:\w+eth|a-\w+in|s'pose\w*|wa'n't|leastways|paw|maw|feller|\w—\w|\w*in'|unto|aught|naught|whither|thence|hither|betwixt|lo|yonder|"
                     r"behold|smote|spake|begat|etc|plate|fig|kill\w*|corpse|blood\w*|whip\w*|oh|ah|uh|alas|lust|virgin\w*|seduc\w*|nude|slaughter\w*|corpses|accursed|harem|opium|wench\w*|hearken|befell|jesus|christ|lord|god|sin|sins)\b|[a-z]—[a-z]\b|[?!.,]'(?:\s|$)|^O\s|\b[A-Z][a-z]+, [A-Z][a-z]+\.", re.I)


def own() -> list[dict]:
    out, group = [], ""
    for line in OWN.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            group = line[3:]
        elif line and not line.startswith("#"):
            out.append({"text": line, "source": "pattern-own", "group": GROUPS.get(group, group)})
    return out


def variant(row: dict, pattern: str) -> str:
    """What takes turns inside a pattern: the tag, the name or the title, or the length."""
    if pattern == "tag at the end":
        return next(filter(None, map(tag, sentences(row["text"])[::-1])))
    if pattern == "name, title or please at the end":
        return next(m.group(0).strip(", .!?").lower() for s in sentences(row["text"])[::-1] if (m := ADDRESS.search(s)))
    return str(len(WORD.findall(row["text"])) // 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("candidates", "base", "aula", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(SEED)
    base = read(args.base)
    known = {normalize(t) for texts in base.values() for t in texts}
    far = [TestSet(base["validation"]), TestSet.from_aula(args.aula), TestSet(HEARD)]
    rows = [json.loads(line) for line in args.candidates.read_text().splitlines()]
    rows = [{**r, "source": "pattern-gutenberg"} for r in rows if not DIALECT.search(r["text"])]
    rng.shuffle(rows)
    rows = own() + rows[:ENOUGH]
    why, pool = Counter(), []
    for row in rows:
        key = normalize(row["text"])
        words = len(WORD.findall(row["text"]))
        reason = ("repeat" if key in known else "test" if any(t.match(row["text"]) for t in far) else "long" if words > 30 else None)
        why[reason] += 1
        if reason is None:
            known.add(key)
            pool.append({**row, "patterns": [k for k in KINDS if k in patterns(row["text"])]})
    read_whole = whole([r["text"] for r in pool], "en")
    pool = [r for r, said in zip(pool, read_whole, strict=True) if said]
    why["not read whole"] = len(read_whole) - len(pool)
    print(json.dumps({str(k): n for k, n in why.items()}))
    taken, chosen = set(), {}
    for pattern, (first, total) in WANTED.items():
        queues = defaultdict(list)
        for n, row in enumerate(pool):
            if n in taken:
                continue
            mine = row.get("group") == pattern or (pattern in row["patterns"] if "group" not in row else row["group"] not in KINDS and pattern in row["patterns"])
            if mine and (pattern in row["patterns"] or pattern == "technical"):
                queues["" if row["source"] == "pattern-own" else variant(row, pattern) if pattern in row["patterns"] else ""].append(n)
        picked, used = queues.pop("", [])[:total], Counter()
        for n in picked if pattern in ("tag at the end", "name, title or please at the end") else []:
            used[variant(pool[n], pattern)] += 1
        # A single sentence is most of what a listener hears: two of three texts have one.
        for queue in queues.values():
            queue.sort(key=lambda n: rng.random() + (0.45 if len(sentences(pool[n]["text"])) > 1 and pattern != "two or three sentences" else 0))
        named = pattern in ("tag at the end", "name, title or please at the end")
        for name in MOST if named else []:
            while queues.get(name) and used[name] < MOST[name]:
                picked.append(queues[name].pop(0))
                used[name] += 1
        while len(picked) < total and queues:
            for name in sorted(queues):
                if not queues[name] or named and used[name] >= max(EACH, MOST.get(name, 0)):
                    del queues[name]
                elif len(picked) < total:
                    picked.append(queues[name].pop(0))
                    used[name] += 1
        rng.shuffle(picked)
        taken.update(picked)
        chosen[pattern] = (picked[:first], picked[first:])
        print(json.dumps({"pattern": pattern, "wanted": total, "chosen": len(picked), "own": sum(pool[n]["source"] == "pattern-own" for n in picked),
                          "most used": used.most_common(12) if len(used) > 12 else None}))
    begin = [n for a, _ in chosen.values() for n in a]
    tags, others = [n for n in begin if n in set(chosen["tag at the end"][0])], [n for n in begin if n not in set(chosen["tag at the end"][0])]
    rest = [n for _, b in chosen.values() for n in b]
    rng.shuffle(others)
    rng.shuffle(rest)
    with args.out.open("w", encoding="utf-8") as stream:
        for number, n in enumerate([*tags, *others, *rest], 1):
            row = pool[n]
            stream.write(json.dumps({"id": f"pattern-{number:05d}", "source": row["source"], "text": row["text"], "patterns": row["patterns"],
                                     **({"book": row["book"]} if "book" in row else {})}, ensure_ascii=False) + "\n")
    print(json.dumps({"texts": len(tags) + len(others) + len(rest), "first part": len(begin)}))


if __name__ == "__main__":
    sys.exit(main())
