"""The kind of a training text (issue #183): what its intonation is, read from its last sentence.

The kinds are those of #183's table, plus "statement" (every other text). `kind(text)` gives one kind;
`scripts/training_texts.py` writes the count of each kind, and `scripts/pitch_kinds.py` gives the pitch
error of each kind on a validation set.
"""

import re

KINDS = ("yes/no question", "wh- question", "short question", "tag question", "exclamation", "short statement",
         "list", "statement")
WH = {"what", "where", "when", "why", "who", "whom", "whose", "which", "how"}
AUX = ("is|are|am|was|were|do|does|did|have|has|had|will|would|can|could|shall|should|may|might|must|"
       "isn't|aren't|wasn't|weren't|don't|doesn't|didn't|haven't|hasn't|hadn't|won't|wouldn't|can't|couldn't|"
       "shouldn't|mustn't|shan't")
TAG = re.compile(r",\s*(?:(?:" + AUX + r")(?:\s+not)?\s+(?:it|he|she|they|we|you|i|there|that|this|one)|right|"
                 r"yes|no|eh|okay|ok|you know|isn't that so|wouldn't you say|don't you think)\s*\?$", re.I)
WORD = re.compile(r"[A-Za-z0-9']+")
SENTENCE = re.compile(r"(?<=[.!?])[\"'”’)]*\s+")


def last_sentence(text: str) -> str:
    parts = [p for p in SENTENCE.split(text.strip()) if WORD.search(p)]
    return parts[-1] if parts else text.strip()


def kind(text: str) -> str:
    whole = text.strip()
    s = last_sentence(whole).strip().rstrip("\"'”’)").strip()
    words = WORD.findall(s)
    total = len(WORD.findall(whole))
    if s.endswith("?"):
        if total <= 3:
            return "short question"
        if TAG.search(s):
            return "tag question"
        first = words[0].lower() if words else ""
        return "wh- question" if first in WH or (len(words) > 1 and words[1].lower() in WH and first in {"and", "but", "so", "then", "or"}) else "yes/no question"
    if s.endswith("!"):
        return "exclamation"
    if total <= 4:
        return "short statement"
    if s.count(",") + s.count(";") >= 2 and re.search(r"\b(and|or|then)\b", s.split(",")[-1] + s.split(";")[-1]):
        return "list"
    return "statement"
