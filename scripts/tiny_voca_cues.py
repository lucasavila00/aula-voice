"""tiny-voca's inputs for a list of cues: its sentences, phoneme ids and stress (dizione), as
aula's tiny-voca narrator makes them. Run it in tiny-voca's own environment:

    DIZIONE_DATA=<tiny-voca weights>/phonemizer TINY_VOCA_FRONTEND=own \
      <tiny-voca>/.venv/bin/python scripts/tiny_voca_cues.py cues.json out.json
"""

import json
import sys

from tiny_voca.infer import finished, sentences
from tiny_voca.text import phonemize

cues = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
for text in cues:
    parts = []
    for sentence in sentences(text):
        phones = phonemize(finished(sentence))
        parts.append({"text": sentence, "ids": list(phones.ids), "stress": list(phones.stress)})
    out.append({"text": text, "sentences": parts})
    print(len(parts), [len(p["ids"]) for p in parts])
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
