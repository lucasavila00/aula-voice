"""The sentence patterns that the set of a voice almost never has, as a text list: texts/patterns.jsonl for George, and
texts/es-419/patterns.jsonl for Jorge.

    python scripts/pattern_texts.py --candidates <out of pattern_candidates.py> --base <the set of today> --aula <aula clone> --out texts/patterns.jsonl
    python scripts/pattern_texts.py --language es --candidates <out of pattern_candidates_es.py> --g2p <g2p.safetensors> --base <the set of Dora> \\
        --aula <aula clone> --out texts/es-419/patterns.jsonl

| Source | License |
| --- | --- |
| Books of Project Gutenberg, from the file of the Common Pile that g2p_reader.py pins | public domain |
| For Spanish, the books of `pattern_candidates_es.py` | public domain |
| `texts/patterns.txt`, `texts/es-419/patterns.txt` and `letters.txt`, written for this repository by an LLM (Claude) | Apache-2.0 (this repository) |

`WANTED` has the number of texts of each pattern. The larger the gap, the larger the number. Inside a pattern, the tags, the names and the
lengths take turns, so no single one is most of it. Left out: a text of the base set, a text too close to a validation clip, to aula's
`projects/` or to `HEARD` (the sentences that we listen to), and a text with a word that aula does not read whole.

Spanish also has the following:

- **More tags.** The books have few tags at the end, so `tagged` puts those of `ANY` after plain sentences of the books.
- **A letter that is a name** ("el plan A no…"), from `letters.txt`.
- A text with a word that the G2P doubts is left out. So is a text with a letter that it does not read as `LETTER_NAMES` ("el siglo X").

The list starts with the largest gaps (`FIRST` of each pattern), so the first part of the recordings is already a useful set.
"""

import argparse
import dataclasses
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from aula_voice.data.testset import TestSet, normalize
from aula_voice.g2p.front import whole
import text_patterns
import text_patterns_es
from text_patterns import KINDS, WORD, read, sentences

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


# Spanish. The old set has questions, lists and short texts, so the gaps are the tags, the names, the asides and the quotes.
WANTED_ES = {"tag at the end": (620, 620), "tag question": (120, 220), "name, title or please at the end": (260, 520), "yes/no question": (40, 140),
             "wh- question": (40, 140), "question of one or two words": (20, 60), "aside": (170, 750), "quote, speaker in the middle": (130, 520),
             "quote, speaker at the end": (130, 520), "contrast": (60, 450), "list of 3 to 5": (40, 260), "colon or semicolon": (60, 330),
             "two or three sentences": (0, 200), "1 to 4 words": (0, 100)}
MOST_ES = {"claro": 40, "por supuesto": 35, "creo": 30, "supongo": 35, "la verdad": 25, "también": 20, "entonces": 20, "gracias": 20, "por favor": 45,
           "señor": 45, "señora": 30}
HEARD_ES = ["El plan A no funcionó.", "Solo el siete por ciento.", "Eso no lo sabía nadie, claro."]
# The tags that can follow almost any plain statement.
ANY = ("claro", "por supuesto", "creo", "supongo", "me parece", "al parecer", "según parece", "ya sabes", "la verdad", "de verdad", "al menos", "por lo menos",
       "además", "también", "sin embargo", "por cierto", "desde luego", "sin duda", "quizá", "quizás", "tal vez", "entonces", "dicen", "según dicen",
       "en realidad", "en cambio", "en general", "a veces", "por suerte", "por desgracia", "otra vez", "naturalmente", "seguramente", "probablemente",
       "después de todo", "por fin", "como siempre", "digo yo", "por ahora", "imagino", "eso creo", "a decir verdad", "en todo caso", "de todos modos")
# V and W have no one name in Latin America ("be", "uve", "ve corta"), so no text has them.
LETTER_NAMES = {"A": "ˈa", "B": "bˈe", "C": "sˈe", "D": "dˈe", "E": "ˈe", "F": "ˈefe", "G": "xˈe", "H": "ˈaʧe", "I": "ˈi", "J": "xˈota", "K": "kˈa", "L": "ˈele",
                "M": "ˈeme", "N": "ˈene", "O": "ˈo", "P": "pˈe", "Q": "kˈu", "R": "ˈere", "S": "ˈese", "T": "tˈe", "U": "ˈu", "X": "ˈekis",
                "Y": "ʝˈe", "Z": "sˈeta"}
LETTERS = 700
OFTEN = {"A": 5, "E": 4, "O": 4, "Y": 4, "U": 3, "B": 3, "C": 3, "D": 2, "X": 2}


@dataclasses.dataclass(frozen=True)
class Language:
    own: Path
    rules: object  # text_patterns or text_patterns_es
    wanted: dict
    most: dict
    heard: list


LANGUAGES = {"en": Language(OWN, text_patterns, WANTED, MOST, HEARD),
             "es": Language(OWN.parent / "es-419" / "patterns.txt", text_patterns_es, WANTED_ES, MOST_ES, HEARD_ES)}


def letters(path: Path, rng: random.Random) -> list[dict]:
    """The sentences of `letters.txt` with letters: `LETTERS` texts, each with one letter or two."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    bag = [letter for letter in LETTER_NAMES for _ in range(OFTEN.get(letter, 1))]
    out, names = {}, list(LETTER_NAMES)
    while len(out) < LETTERS:
        a = rng.choice(bag)
        b = names[(names.index(a) + 1) % len(names)]
        text = lines[len(out) % len(lines)].replace("{L}", a).replace("{M}", b)
        if text in out:
            text = rng.choice(lines).replace("{L}", a).replace("{M}", b)
        out[text] = {"text": text, "source": "pattern-letter", "group": "letter", "letters": [a, b] if b in re.findall(r"\b[A-Z]\b", text) else [a]}
    return list(out.values())


def tagged(rows: list[dict], rng: random.Random, count: int) -> list[dict]:
    """Plain sentences of the books with a tag of `ANY` at their end."""
    plain = [r for r in rows if re.fullmatch(r"[A-ZÁÉÍÓÚÑ][^,;:.!?…\"()—¿¡]+\.", r["text"]) and 3 <= len(WORD.findall(r["text"])) <= 9]
    rng.shuffle(plain)
    return [{**r, "text": f"{r['text'][:-1]}, {ANY[n % len(ANY)]}.", "source": "pattern-gutenberg-tag"} for n, r in enumerate(plain[:count])]


def sure(rows: list[dict], g2p: Path) -> list[bool]:
    """Whether the G2P reads each text with no doubt. For a text with letters: whether it reads them as their names."""
    from aula_voice.g2p.evaluate import answers
    from aula_voice.g2p.front import inputs
    from aula_voice.g2p.model import load_model

    parts = inputs([r["text"] for r in rows], "es")
    found = iter(answers(load_model(g2p), [p for sentence in parts for p in sentence]))
    out = []
    for row, sentence in zip(rows, parts, strict=True):
        mine = [next(found) for _ in sentence]
        said = [w.ipa for one in mine for w in one.words]
        out.append(all(LETTER_NAMES[x] in said for x in row["letters"]) if "letters" in row else not any(w.doubt for one in mine for w in one.words))
    return out


def own(path: Path) -> list[dict]:
    out, group = [], ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            group = line[3:]
        elif line and not line.startswith("#"):
            out.append({"text": line, "source": "pattern-own", "group": GROUPS.get(group, group)})
    return out


def variant(row: dict, pattern: str, rules) -> str:
    """What takes turns inside a pattern: the tag, the name or the title, or the length."""
    if pattern == "tag at the end":
        return next(filter(None, map(rules.tag, sentences(row["text"])[::-1])))
    if pattern == "name, title or please at the end":
        return next(m.group(0).strip(", .!?").lower() for s in sentences(row["text"])[::-1] if (m := rules.ADDRESS.search(s)))
    return str(len(WORD.findall(row["text"])) // 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("candidates", "base", "aula", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--language", choices=("en", "es"), default="en")
    parser.add_argument("--g2p", type=Path, help="for Spanish: a text with a word that this G2P doubts is left out")
    args = parser.parse_args()
    language, rng = LANGUAGES[args.language], random.Random(SEED)
    patterns, wanted, most = language.rules.patterns, language.wanted, language.most
    base = read(args.base)
    known = {normalize(t) for texts in base.values() for t in texts}
    far = [TestSet(base["validation"]), TestSet.from_aula(args.aula), TestSet(language.heard)]
    rows = [json.loads(line) for line in args.candidates.read_text().splitlines()]
    rows = [{**r, "source": "pattern-gutenberg"} for r in rows if not DIALECT.search(r["text"])]
    rng.shuffle(rows)
    rows = own(language.own) + (tagged(rows, rng, 900) + letters(language.own.with_name("letters.txt"), rng) if args.language == "es" else []) + rows[:ENOUGH]
    why, pool = Counter(), []
    for row in rows:
        key = normalize(row["text"])
        words = len(WORD.findall(row["text"]))
        reason = ("repeat" if key in known else "test" if any(t.match(row["text"]) for t in far) else "long" if words > 30 else None)
        why[reason] += 1
        if reason is None:
            known.add(key)
            pool.append({**row, "patterns": [k for k in KINDS if k in patterns(row["text"])]})
    read_whole = whole([r["text"] for r in pool], args.language)
    pool = [r for r, said in zip(pool, read_whole, strict=True) if said]
    why["not read whole"] = len(read_whole) - len(pool)
    if args.g2p:
        good = sure(pool, args.g2p)
        why["the G2P doubts"] = len(good) - sum(good)
        why["letters that the G2P does not read as letters"] = sum(not ok for r, ok in zip(pool, good) if "letters" in r)
        pool = [r for r, ok in zip(pool, good, strict=True) if ok]
    print(json.dumps({str(k): n for k, n in why.items()}))
    taken, chosen = set(), {}
    for pattern, (first, total) in wanted.items():
        queues = defaultdict(list)
        for n, row in enumerate(pool):
            if n in taken or row.get("group") == "letter":
                continue
            mine = row.get("group") == pattern or (pattern in row["patterns"] if "group" not in row else row["group"] not in KINDS and pattern in row["patterns"])
            if mine and (pattern in row["patterns"] or pattern == "technical"):
                queues["" if row["source"] == "pattern-own" else variant(row, pattern, language.rules) if pattern in row["patterns"] else ""].append(n)
        picked, used = queues.pop("", [])[:total], Counter()
        for n in picked if pattern in ("tag at the end", "name, title or please at the end") else []:
            used[variant(pool[n], pattern, language.rules)] += 1
        # A single sentence is most of what a listener hears: two of three texts have one.
        for queue in queues.values():
            queue.sort(key=lambda n: rng.random() + (0.45 if len(sentences(pool[n]["text"])) > 1 and pattern != "two or three sentences" else 0))
        named = pattern in ("tag at the end", "name, title or please at the end")
        for name in most if named else []:
            while queues.get(name) and used[name] < most[name]:
                picked.append(queues[name].pop(0))
                used[name] += 1
        while len(picked) < total and queues:
            for name in sorted(queues):
                if not queues[name] or named and used[name] >= max(EACH, most.get(name, 0)):
                    del queues[name]
                elif len(picked) < total:
                    picked.append(queues[name].pop(0))
                    used[name] += 1
        rng.shuffle(picked)
        taken.update(picked)
        chosen[pattern] = (picked[:first], picked[first:])
        print(json.dumps({"pattern": pattern, "wanted": total, "chosen": len(picked), "own": sum(pool[n]["source"] == "pattern-own" for n in picked),
                          "most used": used.most_common(12) if len(used) > 12 else None}))
    chosen["letter"] = ([n for n, r in enumerate(pool) if r.get("group") == "letter"], [])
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
