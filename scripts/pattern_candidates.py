"""Sentences of public-domain books that have the patterns of text_patterns.py: the first step of scripts/pattern_texts.py.

    python scripts/pattern_candidates.py <gutenberg-0003.json.gz of g2p_reader.OPEN_TEXTS> <out.jsonl>

Only plain modern English stays: each word must be in many of the books, with no digits, no abbreviations and no words of `REFUSED`.
"""

import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from text_patterns import KINDS, WORD, patterns, sentences

SEED = 148
BOOKS = 60  # a word must be in so many books
A_BOOK = 6  # texts of one pattern from one book
REFUSED = re.compile(r"\b(nigg\w*|negro\w*|dark(?:y|ey|ies|eys)|coloured|colored|squaw\w*|savages?|heathens?|jew\w*|gyps\w*|chinam[ae]n|japs?|injuns?|"
                     r"redskins?|slave\w*|whores?|harlots?|bitch\w*|bastards?|damn\w*|hell|rape\w*|naked|breasts?|suicide|hang(?:ed|ing)?|murder\w*|"
                     r"thee|thou|thy|thine|hath|doth|hast|dost|shalt|wilt|ye|'tis|'twas|'twere|'twill|o'er|e'er|ne'er|ere|nay|ay|aye|yea|verily|"
                     r"quoth|methinks|ain't|'em|o'|an'|th'|yer|wot|gutenberg|chapter|illustration|footnote|copyright|ejaculated)\b|\w'\s|\s'\w", re.I)
OPENS = re.compile(r"^[\"A-Z]")


def clean(paragraph: str) -> str | None:
    text = " ".join(paragraph.split()).translate(str.maketrans("“”’‘", "\"\"''"))
    text = re.sub(r"\s*--+\s*", " — ", text).replace("_", "")
    text = re.sub(r"\b(Mr|Mrs|Dr|Messrs)\.", r"\1", text)
    if re.search(r"[\d\[\]{}*|=<>&$%#@/\\~^+]|[^\x00-\x7f—éèêç]|\b[A-Z]{2,}\b|\b\w+\.\w|\b[A-Za-z]\.|\.\.|!!|\?\?|- ", text) or text.count('"') % 2:
        return None
    return text


def pieces(text: str) -> list[str]:
    """The texts that a paragraph can give: each sentence, two or three sentences together, and each sentence with its speaker."""
    out = []
    quotes = re.findall(r'"([^"]+)"', text)
    for part in [*quotes, *([text] if not quotes else [])]:
        found = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", part.strip()) if s]
        for n in range(len(found)):
            out += [" ".join(found[n : n + k]) for k in (1, 2, 3) if n + k <= len(found)]
    if quotes and len(text) < 220:
        out.append(text)
    if quotes:
        out += re.findall(r'"[^"]{4,110}[,?!—]" [^".?!]{5,60}[.,] "[^"]{4,110}[.?!]"', text) + re.findall(r'"[^"]{4,140}[,?!]" [^".?!]{5,60}\.', text)
    return out


def fits(text: str) -> bool:
    words = WORD.findall(text)
    return (1 <= len(words) <= 34 and bool(OPENS.match(text)) and text.rstrip('"')[-1] in ".?!" and text.count('"') % 2 == 0 and not text.startswith('" ')
            and not REFUSED.search(text) and " — " not in text[:3] and max(len(s.split()) for s in sentences(text) or [text]) <= 26
            and not re.search(r"\w-\s|[:;—]$|\s[,.;]", text) and not (text.count('"') == 2 and text[0] == text[-1] == '"'))


def books(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            book = json.loads(line)
            if book["metadata"].get("license") == "Public Domain" and len(re.findall(r"\bthe\b", book["text"][:50000])) > 200:
                yield book


def main() -> None:
    source, out = map(Path, sys.argv[1:3])
    known, count = Counter(), 0
    for book in books(source):
        known.update(set(re.findall(r"[a-z][a-z']*", book["text"][:400000])))
        count += 1
    known = {w for w, n in known.items() if n >= BOOKS}
    print(json.dumps({"books": count, "words": len(known)}), flush=True)
    names = {n.lower() for n in "Mr Mrs Dr I John James George Mary Tom Jack Harry Charles William Henry Robert Peter Alice Jane Anne Emma Helen Kate Lucy "
             "Edward Arthur Frank Fred Sam Ben Joe Bob Will Dick Paul Philip Richard Thomas David Martin Margaret Elizabeth Ellen Rose Grace Ruth "
             "Smith Brown Jones Clark White Hall Wood Walter Ralph Hugh Ned Bill Jim Nancy Susan Sarah Martha Anna Clara Fanny Julia Laura Max "
             "London Paris England France America Europe English French German Monday Tuesday Wednesday Thursday Friday Saturday Sunday January "
             "February March April May June July August September October November December Christmas York Boston Italy Rome Greece Spain".split()}
    rng, seen, counts = random.Random(SEED), set(), Counter()
    with out.open("w") as stream:
        for book in books(source):
            texts, mine = [], Counter()
            for paragraph in re.split(r"\n\s*\n", book["text"][2000:-2000]):
                text = clean(paragraph) if 4 <= len(paragraph) < 1500 else None
                texts += [t for t in pieces(text) if fits(t)] if text else []
            rng.shuffle(texts)
            for text in texts:
                key = " ".join(re.findall(r"[a-z']+", text.lower()))
                if key in seen:
                    continue
                found = patterns(text) - {"numbers", "technical", "two or three sentences"}
                if not found or min(mine[k] for k in found) >= A_BOOK:
                    continue
                words = re.findall(r"[A-Za-z][A-Za-z']*", text)
                if any(w.lower() not in names and (w.lower() not in known or (w[0].isupper() and n and w.lower() not in known)) for n, w in enumerate(words)):
                    continue
                if any(w[0].isupper() and w.lower() not in names and not re.search(rf"(?:^|[.?!:]\s|\")\"?{re.escape(w)}\b", text) and w not in
                       ("God", "Heaven", "Miss", "Sir", "Lady", "Uncle", "Aunt", "Captain", "Doctor", "Colonel", "Professor", "King", "Queen", "Lord")
                       for w in words):
                    continue
                seen.add(key)
                mine.update(found)
                counts.update(found)
                stream.write(json.dumps({"text": text, "patterns": [k for k in KINDS if k in patterns(text)], "book": book["metadata"]["url"].split("/")[-1].split(".")[0],
                                         "title": book["metadata"]["title"]}) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
