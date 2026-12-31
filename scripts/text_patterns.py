"""The sentence patterns of a training text: its tags, asides, quotes, questions, lists and more.

    python scripts/text_patterns.py <set folder or .jsonl list>...     # the count of each pattern

`patterns(text)` gives each pattern that a text has. A text can have more than one. The rules read only the written text.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from text_kinds import AUX, WH

SAY = ("said|says|asked|asks|replied|cried|answered|exclaimed|remarked|whispered|observed|returned|added|continued|murmured|"
       "muttered|shouted|repeated|inquired|began|suggested|explained|called|declared|laughed|went on")
TAGS = ("you know", "you see", "I suppose", "I think", "I believe", "I fancy", "I guess", "I hope", "I'm afraid", "I am afraid", "I expect",
        "I imagine", "I mean", "I dare say", "I daresay", "I assure you", "I'm sure", "I am sure", "I tell you", "I must say", "I presume",
        "mind you", "of course", "indeed", "though", "then", "too", "either", "anyway", "anyhow", "after all", "at least", "at any rate",
        "at all events", "in any case", "in fact", "in a way", "so to speak", "as it were", "to be sure", "no doubt", "perhaps", "really",
        "you understand", "if you like", "if you please", "if you will", "if possible", "for example", "for instance", "that is",
        "it seems", "it appears", "however", "as usual", "as well", "as a rule", "in the end", "at first", "at last", "for once",
        "for now", "by the way", "more or less", "naturally", "certainly", "surely", "probably", "actually", "obviously", "apparently",
        "they say", "he says", "she says", "you must know", "don't you know", "to say the least", "all the same", "as you know",
        "as you see", "as I said", "believe me", "thank you", "thanks", "again", "once more", "in general", "on average", "in theory",
        "in practice", "most of the time", "as always", "I reckon", "or so")
TITLES = ("sir|madam|ma'am|miss|mister|doctor|professor|captain|colonel|father|mother|papa|mamma|mum|dad|uncle|aunt|my dear|dear|my friend|"
          "my boy|my child|my lord|my lady|my son|my girl|my darling|darling|old man|old boy|old fellow|old chap|boys|girls|gentlemen|ladies|"
          "friends|everyone|children|lads|lad|dear me|sister|brother|nurse|officer|grandfather|grandmother|your honour|my good man|please")
# Words that start with a capital after a comma and are no names.
NOT_NAMES = "I|I'm|I'll|I've|I'd|Mr|Mrs|English|French|German|God|Heaven|America|England|London|Paris|India|Europe|Africa|Italy|Rome"
MARKS = ("however|of course|I think|I suppose|I believe|I fancy|I am sure|I'm sure|I hope|you know|you see|for example|for instance|in fact|"
         "indeed|perhaps|therefore|moreover|after all|at least|at last|too|it seems|it is true|no doubt|as you know|in turn|in short|"
         "on the other hand|by the way|on the contrary|that is|to be sure|as usual|if possible|like|unlike|including|especially|"
         "such as|which|who|whose|where|when|if|as|with|without|in spite of|instead of|being|once|then|though|although|not")
NUMBER = (r"(?:\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
          r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|percent|half|third|quarter|zero)\b)")
TECHNICAL = re.compile(
    r"\b(algorithms?|arrays?|matrix|matrices|vectors?|functions?|variables?|servers?|clients?|databases?|quer(?:y|ies)|index|cache|memory|"
    r"compilers?|code|loops?|bytes?|bits?|network|packets?|graphs?|nodes?|edges?|gradients?|slopes?|axis|equations?|formulas?|average|median|"
    r"probability|samples?|variance|derivatives?|integral|voltage|current|circuit|electrons?|atoms?|molecules?|protein|cells?|orbit|gravity|"
    r"velocity|acceleration|frequency|wavelength|interest rate|inflation|loans?|tokens?|model|layers?|weights|threads?|process|commits?|"
    r"branch|browser|request|response|hash|keys?|tables?|rows?|columns?|files?|pixels?|triangle|angle|radius|circle|energy|pressure|"
    r"temperature|decimal|binary|input|output|parameter|stack|queue)\b", re.I)
WORD = re.compile(r"[\w'’-]+")
END = re.compile(r"(?<=[.!?…])[\"')]*\s+")
_tags = "|".join(sorted(map(re.escape, TAGS), key=len, reverse=True))
END_TAG = re.compile(rf"\w[\w'\s,-]*[\w'],\s(?P<tag>{_tags})[.!]$", re.I)
QUESTION_TAG = re.compile(rf",\s(?:(?:{AUX})(?:\snot)?\s(?:it|he|she|they|we|you|i|there|that|this|one)(?:\snot)?|right|eh|okay|you know|don't you think|"
                          r"wouldn't you say)\?$", re.I)
ADDRESS = re.compile(rf",\s(?:(?i:{TITLES})|(?:Mr|Mrs|Miss|Dr|Uncle|Aunt|Captain|Lady|Sir)\s[A-Z][a-z]+|(?!(?:{NOT_NAMES})\b)[A-Z][a-z]+)[.!?]$")
ASIDE = re.compile(rf"\w,\s(?:{MARKS})\b[^,.;:!?\"]{{0,60}},\s\w|\w,\s(?:a|an|the|my|his|her|our|their)\s[^,.;:!?\"]{{3,50}},\s(?!(?:and|or)\b)\w|"
                   r"\w\s?—\s?[^—.!?\"]{3,70}\s?—\s?\w|\w\s\([^()]{3,70}\)\s?[\w,]")
PERSON = r"(?:I|he|she|they|we|you|the\s\w+(?:\s\w+)?|(?:Mr|Mrs|Miss|Dr|Uncle|Aunt|Captain|Lady|Sir|my)?\s?\w+)"
SAID = rf"(?:{PERSON}\s(?:{SAY})|(?:{SAY})\s{PERSON})"
QUOTE_MIDDLE = re.compile(rf"\"[^\"]+[,?!—]\"\s{SAID}(?:\s[\w']+){{0,5}}[,.]\s\"[^\"]+[.?!,—]\"", re.I)
QUOTE_END = re.compile(rf"\"[^\"]+[,?!]\"\s{SAID}(?:[,\s]+[\w']+){{0,8}}\.$", re.I)
_item = r"[\w'-]+(?:\s[\w'-]+){0,3}"
LIST = re.compile(rf"(?:^|[\s\"])(?:{_item},\s){{1,4}}(?:{_item},?\s)(?:and|or)\s(?!(?:I|he|she|they|we|you|it|then|so|there)\b)[\w'-]+(?:\s[\w'-]+){{0,3}}[.,;:!?\"]", re.I)
CONTRAST = re.compile(r"\bnot\s[^.;:!?\"]{2,60}[,;]?\s\bbut\b|,\s(?:and\s)?not\s[^,.;:!?\"]{2,50}[.!]|\b(?:isn't|wasn't|aren't|weren't|is not|was not|"
                      r"are not|were not|don't|doesn't|didn't)\s[^.;:!?\"]{2,50}[,;.—]\s(?:it's|it is|it was|they're|they are|he's|she's|but)\s|"
                      r"\brather than\b|\binstead of\b", re.I)
KINDS = ("tag at the end", "name, title or please at the end", "aside", "quote, speaker in the middle", "quote, speaker at the end", "yes/no question",
         "wh- question", "tag question", "question of one or two words", "list of 3 to 5", "contrast", "1 to 4 words", "two or three sentences",
         "colon or semicolon", "numbers", "technical")


def sentences(text: str) -> list[str]:
    """The sentences of `text`, with no quotation marks at their ends."""
    return [s.strip("\"'“”‘’«»() ") for s in END.split(text.strip()) if WORD.search(s)]


def tag(text: str) -> str | None:
    """The tag at the end of a sentence ("you know"), in lower case."""
    found = END_TAG.search(text)
    return found and found["tag"].lower()


def patterns(text: str) -> set[str]:
    text = text.strip().translate(str.maketrans("“”’‘", "\"\"''"))
    parts, out = sentences(text), set()
    for s in parts:
        words = WORD.findall(s)
        if s.endswith("?"):
            first = [w.lower() for w in words[:2]]
            if len(words) <= 2:
                out.add("question of one or two words")
            elif QUESTION_TAG.search(s):
                out.add("tag question")
            else:
                out.add("wh- question" if WH.intersection(first[:1] if first[0] not in {"and", "but", "so", "then", "or"} else first) else "yes/no question")
        if tag(s):
            out.add("tag at the end")
        elif len(words) > 2 and ADDRESS.search(s):
            out.add("name, title or please at the end")
        if LIST.search(s):
            out.add("list of 3 to 5")
        elif ASIDE.search(s):
            out.add("aside")
        if CONTRAST.search(s):
            out.add("contrast")
        if re.search(r"[^\d\s][:;]\s", s):
            out.add("colon or semicolon")
    if QUOTE_MIDDLE.search(text):
        out.add("quote, speaker in the middle")
    elif QUOTE_END.search(text):
        out.add("quote, speaker at the end")
    if len(WORD.findall(text)) <= 4:
        out.add("1 to 4 words")
    if 2 <= len(parts) <= 3:
        out.add("two or three sentences")
    if re.search(NUMBER, text, re.I):
        out.add("numbers")
    if len(TECHNICAL.findall(text)) >= 2 or (re.search(NUMBER, text, re.I) and TECHNICAL.search(text)):
        out.add("technical")
    return out


def read(path: Path) -> dict[str, list[str]]:
    """The texts of a set (its kept clips), by split, or of a list."""
    if path.is_file():
        return {"all": [json.loads(line)["text"] for line in path.read_text().splitlines()]}
    out: dict[str, list[str]] = {}
    for name in json.loads((path / "manifest.json").read_text())["shard_dirs"]:
        for line in (path / name / "rows.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["kept"]:
                out.setdefault(row["split"], []).append(row["text"])
    return out


def main(patterns=patterns, tag=tag) -> None:
    columns = {f"{Path(p).name} {split}": texts for p in sys.argv[1:] for split, texts in read(Path(p)).items()}
    counts = [Counter(k for t in texts for k in patterns(t)) for texts in columns.values()]
    print("| Pattern | " + " | ".join(columns) + " |\n| --- |" + " ---: |" * len(columns))
    print("| Texts | " + " | ".join(str(len(t)) for t in columns.values()) + " |")
    for k in KINDS:
        print(f"| {k} | " + " | ".join(str(c[k]) for c in counts) + " |")
    tags = [Counter(filter(None, (tag(s) for t in texts for s in sentences(t)))) for texts in columns.values()]
    for name, found in zip(columns, tags):
        print(f"\nTags of {name}: " + ", ".join(f"{t} {n}" for t, n in found.most_common(60)))


if __name__ == "__main__":
    main()
