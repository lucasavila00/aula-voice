"""Paragraphs for the alignment (aula_voice.align --paragraphs): 30 to 60 words in 2 to 5 sentences, as open texts have them, in plain English.

    python scripts/paragraph_texts.py <open-texts> <out.jsonl> [--without <texts.jsonl>...]

Each text is a run of sentences that follow each other in one paragraph of a source. Only common words stay: no digit, sign, name, abbreviation or dash
between spaces, so aula reads each text whole.

| Source | License | Texts |
| --- | --- | ---: |
| Wikipedia | CC BY-SA 3.0 and GFDL | 6,000, or all that it has |
| Stack Exchange (Common Pile) | CC BY-SA 3.0 and 4.0 | 3,000, and those that Wikipedia does not have |
| Project Gutenberg (Common Pile) | public domain | 2,000 |

Wikipedia explains, in the present tense. The two others have the questions, the exclamations and the short sentences.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from g2p_reader import OPEN_TEXTS, documents
from pattern_candidates import REFUSED

from aula_voice.g2p.front import whole

SEED = 267
SOURCES = {"wikipedia": ("wikipedia-en-00001.parquet", "CC BY-SA 3.0 and GFDL", 6000), "stackexchange": ("stackexchange-0003.json.gz", "CC BY-SA 3.0 and 4.0", 3000),
           "gutenberg": ("gutenberg-0003.json.gz", "public domain", 2000)}
SHARES = {2: 0.2, 3: 0.35, 4: 0.28, 5: 0.17}   # the texts with so many sentences
WORDS = range(30, 61)
A_DOCUMENT = 2
COMMON = 400   # a word is in so many documents
SENTENCE = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")
GOOD = re.compile(r"[A-Z][A-Za-z',;:\- ]*[.?!]")
BAD = re.compile(r" -|- |--|\b[A-Z]{2,}|\b[B-HJ-Z]\b|[,;:]{2}|[,;:]\S| [,;:]|\b(?:Mr|Mrs|Dr|St|No|vs|etc|eg|ie|Fig|Jr|Sr)\b|(?i:\b(?:http|www|stub|edit|comment|upvote|downvote|answer above|this question|"
                 r"title|equation|formula|matri\w+|theorem|integral|derivative|molecul\w+|isotope|oxid\w+|acid|drug|sex\w*|kill\w*|dead|death|died|god|jesus|christ\w*|muslim\w*)\b)")
NAMES = {"I", "English", "European", "American", "French", "German", "Earth", "Moon", "Sun", "Europe", "Monday", "Friday", "Sunday", "January", "June", "October", "December"}
NOW = re.compile(r"\b(?:is|are|can|has|have|does|do|makes?|uses?|means|needs?|called|known|often|usually|when|if|because|which|so)\b", re.I)


def runs(text: str) -> list[list[str]]:
    """The runs of 2 to 5 sentences with the right number of words, of one document."""
    out = []
    text = text.translate(str.maketrans("“”’‘", "\"\"''"))
    for paragraph in re.split(r"\n\s*\n", text) if text.count("\n\n") > 3 else text.split("\n"):
        found = SENTENCE.split(" ".join(paragraph.split()))
        good = [bool(GOOD.fullmatch(s)) and 2 <= len(s.split()) <= 32 and not BAD.search(s) and not REFUSED.search(s)
                and all(w.strip(",;:.?!'").split("'")[0] in NAMES for w in s.split()[1:] if w[0].isupper()) for s in found]
        for at in range(len(found)):
            for n in SHARES:
                if at + n <= len(found) and all(good[at:at + n]) and sum(len(s.split()) for s in found[at:at + n]) in WORDS:
                    out.append(found[at:at + n])
    return out


def look(text: str):
    """(the words of a document, its runs)"""
    text = text[:200000]
    if len(re.findall(r"\bthe\b", text[:5000])) < 3:
        return set(), []
    return set(re.findall(r"[a-z]+(?:'[a-z]+)?", text)), runs(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("open_texts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--without", type=Path, nargs="*", default=[], help="JSON lines with a `text`: no sentence of these is in a text")
    args = p.parse_args()
    assert all(name in OPEN_TEXTS for name, *_ in SOURCES.values())
    plain = lambda s: " ".join(re.findall(r"[a-z']+", s.lower()))   # noqa: E731
    seen = {plain(s) for path in args.without for line in path.read_text(encoding="utf-8").splitlines() for s in SENTENCE.split(json.loads(line)["text"])}
    known, every = Counter(), {}
    with Pool(4) as pool:
        for source, (name, *_) in SOURCES.items():
            every[source] = []
            for number, (words, found) in enumerate(pool.imap(look, documents(args.open_texts, name), 50)):
                known.update(words)
                every[source] += [(number, run) for run in found]
    words = {w for w, n in known.items() if n >= COMMON}
    rng, rows, left = random.Random(SEED), [], Counter()
    for source, (_, license_, wanted) in SOURCES.items():
        found = every[source]
        rng.shuffle(found)
        if source == "wikipedia":   # the plain explaining texts first
            found.sort(key=lambda row: -min(5, len(NOW.findall(" ".join(row[1])))) + 3 * len(re.findall(r"\b(?:was|were|had|his|her|he|she)\b", " ".join(row[1]))))
        room, mine = {n: round(wanted * share) + left[n] for n, share in SHARES.items()}, Counter()
        for number, run in found:
            keys = [plain(s) for s in run]
            lower = [w for s in run for w in re.findall(r"[a-z]+(?:'[a-z]+)?", s[0].lower() + s[1:])]
            if not room[len(run)] or mine[number] >= A_DOCUMENT or any(k in seen for k in keys if k.count(" ") > 2) or not all(w in words or w.split("'")[0] in words for w in lower):
                continue
            room[len(run)] -= 1
            mine[number] += 1
            seen.update(keys)
            rows.append({"text": " ".join(run), "source": source, "license": license_})
        left = Counter(room)
        print(source, "runs", len(found), "left to find", room, flush=True)
    rows = [row for row, said in zip(rows, whole([row["text"] for row in rows], "en"), strict=True) if len(said) > 1]
    rng.shuffle(rows)
    args.out.write_text("".join(json.dumps({"id": f"paragraph-{i:05d}", **row}) + "\n" for i, row in enumerate(rows, 1)), encoding="utf-8")


if __name__ == "__main__":
    main()
