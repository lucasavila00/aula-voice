"""Sentences of Spanish public-domain books that have the patterns of text_patterns_es.py: the first step of `pattern_texts.py --language es`.

    python scripts/pattern_candidates_es.py <folder with the .txt files of Project Gutenberg> <frequency.json of the Spanish G2P> <out.jsonl>

The books are by writers who were born from 1830 to 1890: their Spanish is that of today, but for some accents ("fué", "á"), which `clean` corrects.
Only plain sentences stay: each word must be common (`KNOWN` times in the list of words of the G2P), with no digits and no words of `REFUSED`.
A Spanish book writes what a person says with dashes: "—Vete —dijo ella—, que va a llover." `quotes` makes it the quotation of a script:
"\\"Vete\\", dijo ella, \\"que va a llover\\"."
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from text_patterns import KINDS, sentences
from text_patterns_es import SAY, WORD, patterns

SEED, KNOWN, NAME, A_BOOK = 192, 12, 60, 14
PLAIN = "plain"   # a sentence with no pattern: `pattern_texts.tagged` puts a tag after it
REFUSED = re.compile(r"\b(negr[oa]s?|negrit\w*|indi[oa]s?|jud[ií]\w*|moros?|gitan\w*|esclav\w*|puta\w*|rameras?|zorras?|maldit\w*|demonios?|diablos?|infierno|"
                     r"mat(?:ar|ó|aron|ado|aré)\w*|muert[oa]s?|asesin\w*|sangre|cadáver\w*|suicid\w*|ahorc\w*|puñal\w*|desnud\w*|senos?|pechos?|virgen\w*|jesús|"
                     r"cristo|jesucristo|dios|señor mío jesucristo|santísim\w*|os|vosotr\w*|vuestr\w*|vos|vuesa\w*|usía|voacé|capítulo|gutenberg|nota|página|"
                     r"copyright|tomo|\w+(?:áis|éis|aos|eos))\b|\bCarajo\b", re.I)
OLD = {"á": "a", "é": "e", "ó": "o", "ú": "u", "Á": "A", "É": "E", "Ó": "O", "Ú": "U"}
OLD_WORDS = {"fué": "fue", "fuí": "fui", "dió": "dio", "vió": "vio", "vi\u0301": "vi", "sér": "ser", "dí": "di", "tí": "ti", "hácia": "hacia", "ménos": "menos",
             "entónces": "entonces", "miéntras": "mientras", "ántes": "antes", "léjos": "lejos", "jóven": "joven", "órden": "orden", "nó": "no", "ví": "vi"}
START = re.compile(r"^\"?[¿¡]*[A-ZÁÉÍÓÚÑ]")


def clean(paragraph: str) -> str | None:
    text = " ".join(paragraph.split()).translate(str.maketrans("“”«»’‘", "\"\"\"\"''"))
    text = re.sub(r"\s*(?:--+|―|–)\s*|\s*—\s*", "—", text).replace("_", "").replace("...", "…").replace("..", "…")
    text = re.sub(r"\w+", lambda m: OLD.get(m[0]) or OLD_WORDS.get(m[0], m[0]), text)
    if re.search(r"[\d\[\]{}*|=<>&$%#@/\\~^+']|[^\x00-\x7f—…áéíóúüñÁÉÍÓÚÜÑ¿¡]|\b[A-ZÁÉÍÓÚÑ]{2,}\b|\b[A-Za-z]\.|\b(?:Sr|Sra|Dr|Vd|Ud|Vds|Uds|etc)\b|!!|\?\?|\?!|!\?|\w-\s|- ", text):
        return None
    return text if text.count('"') % 2 == 0 and text.count("¿") == text.count("?") and text.count("¡") == text.count("!") else None


def quotes(text: str) -> list[str]:
    """The quotations with a speaker of a paragraph that starts with a dash."""
    if not text.startswith("—") or '"' in text:
        return []
    parts = [p.strip() for p in text[1:].split("—")]
    if len(parts) < 2 or not re.match(rf"(?:me |le |les |nos |se )?(?:{SAY})\b", parts[1]):
        return []
    last = [s for s in re.split(r"(?<=[.!?…])\s+(?=[¿¡A-ZÁÉÍÓÚÑ])", parts[0]) if s][-1]
    said = last.rstrip(" ,.;:")
    if not said or not said[0].isupper() and said[0] not in "¿¡":
        return []
    if len(parts) == 2:
        speaker = re.split(r"(?<=[.!?…])\s", parts[1])[0]
        return [f'"{said}", {speaker}'] if speaker.endswith(".") else []
    speaker, rest = parts[1].rstrip(" ,.;:"), parts[2]
    mark = (re.match(r"[,.;:]", rest) or re.search(r"[,.;:]$", parts[1]) or [","])[0]
    rest = rest.lstrip(" ,.;:")
    more = [s for s in re.split(r"(?<=[.!?…])\s+(?=[¿¡A-ZÁÉÍÓÚÑ])", rest) if s]
    if not more:
        return []
    second = more[0]
    second = f'"{second[:-1]}".' if second.endswith(".") else f'"{second}".' if second[-1] in "?!…" else None
    if second is None:
        return [f'"{said}", {speaker}.']
    mark = "." if mark in ".;:" and second[1] in "¿¡" or second[1].isupper() else ","
    return [f'"{said}", {speaker}{mark} {second}', f'"{said}", {speaker}.']


def pieces(text: str) -> list[str]:
    """The texts that a paragraph can give: each sentence, two or three sentences together, and each quotation with its speaker."""
    out = quotes(text)
    if text.startswith("—"):
        parts = [p.strip() for p in text[1:].split("—")]
        blocks = [parts[0]] if len(parts) > 1 else parts
    else:
        blocks = [re.sub(r"—", " — ", text)]
    for block in blocks:
        found = [s for s in re.split(r"(?<=[.!?…])\s+(?=[¿¡A-ZÁÉÍÓÚÑ])", block) if s]
        for n in range(len(found)):
            out += [" ".join(found[n : n + k]) for k in (1, 1, 2, 3) if n + k <= len(found)]
    return out


def fits(text: str) -> bool:
    words = WORD.findall(text)
    return (1 <= len(words) <= 30 and bool(START.match(text)) and text.rstrip('"')[-1] in ".?!" and text.count('"') % 2 == 0 and not REFUSED.search(text)
            and text.count("¿") == text.count("?") and text.count("¡") == text.count("!") and text.count(" — ") % 2 == 0 and text.count("(") == text.count(")")
            and max(len(s.split()) for s in sentences(text) or [text]) <= 24 and not re.search(r"\s[,.;?!]|[,;:]\"|…\.|^\W*$", text))


def main() -> None:
    folder, common, out = map(Path, sys.argv[1:4])
    known = json.loads(common.read_text(encoding="utf-8"))
    rng, seen, counts, used = random.Random(SEED), set(), Counter(), 0
    with out.open("w", encoding="utf-8") as stream:
        for path in sorted(folder.glob("[0-9]*.txt")):
            text = path.read_text(encoding="utf-8-sig", errors="replace").replace("\r", "")
            text = re.split(r"\*\*\* ?END OF TH", re.split(r"\*\*\* ?START OF TH[^\n]*\n", text)[-1])[0]
            texts, mine = [], Counter()
            for paragraph in re.split(r"\n\s*\n", text[2000:]):
                found = clean(paragraph) if 4 <= len(paragraph) < 1500 else None
                texts += [t for t in pieces(found) if fits(t)] if found else []
            rng.shuffle(texts)
            for t in texts:
                key = " ".join(re.findall(r"[a-záéíóúüñ]+", t.lower()))
                kinds = patterns(t) - {"two or three sentences"} or ({PLAIN} if len(sentences(t)) == 1 else set())
                if key in seen or not kinds or min(mine[k] for k in kinds) >= A_BOOK:
                    continue
                starts = {m.start(1) for m in re.finditer(r"(?:^|[.?!…:]\s|\"|[¿¡])[\"¿¡]*(\w)", t)}
                words = [(m.group(0), m.start()) for m in re.finditer(r"[^\W\d_]+", t)]
                if any(known.get(w, 0) < NAME if w[0].isupper() and at not in starts else known.get(w.lower(), 0) < KNOWN for w, at in words):
                    continue
                seen.add(key)
                mine.update(kinds)
                counts.update(kinds)
                stream.write(json.dumps({"text": t, "patterns": [k for k in KINDS if k in patterns(t)], "book": path.stem}, ensure_ascii=False) + "\n")
            used += bool(mine)
    print(json.dumps({"books": used, "texts": len(seen), **counts}, indent=1))


if __name__ == "__main__":
    main()
