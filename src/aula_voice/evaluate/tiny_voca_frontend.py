"""tiny-voca's front end for a list of texts, as aula's tiny-voca narrator calls it
(`utterances` in aula's `packages/aula-narration/src/tiny-voca.ts`): the text gets a final mark, is
cut into sentences, and a sentence that is too long is cut at its clauses, then at its words.

This file runs in tiny-voca's own environment (it needs dizione), not in this project's:

    DIZIONE_DATA=<tiny-voca>/weights/phonemizer TINY_VOCA_FRONTEND=own \\
        <tiny-voca>/.venv/bin/python tiny_voca_frontend.py < texts.json > parts.json

Input: a JSON list of texts. Output: for each text, a list of model calls `{"ids", "stress"}`.
It imports nothing from aula_voice.
"""

import json
import re
import sys

from tiny_voca.infer import finished, sentences
from tiny_voca.text import NothingToPronounce, phonemize

# aula's MAX_TOKENS: tokens of one model call, with room to spare.
MAX_TOKENS = 512 - 12
CLAUSE = re.compile(r"(?<=[,;:—])\s+")


def fit(part):
    try:
        phones = phonemize(part)
    except NothingToPronounce:
        return []
    if len(phones.ids) <= MAX_TOKENS:
        return [{"ids": list(phones.ids), "stress": list(phones.stress)}]
    clauses = CLAUSE.split(part)
    if len(clauses) > 1:
        return [call for clause in clauses for call in fit(clause)]
    words = part.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return fit(" ".join(words[:half])) + fit(" ".join(words[half:]))


def utterances(text):
    return [call for sentence in sentences(finished(text)) for call in fit(sentence)]


if __name__ == "__main__":
    json.dump([utterances(text) for text in json.load(sys.stdin)], sys.stdout)
