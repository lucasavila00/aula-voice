"""The phonemes of any text: the neural G2P, one sentence at a time.

The model also reads a text of two or three sentences, but it makes a few more errors than with one. So the text is cut first.
"""

import re

from .evaluate import outputs
from .sentences import clean


def cut(text: str) -> list[str]:
    """The sentences of `clean` text. A mark with a small letter after it does not end a sentence ("e.g. the"),
    and "No." with a number after it does not ("la figura No. 5")."""
    ends = [m for m in re.finditer(r"(?<=[.!?…])\s+(?=\S)", text) if not text[m.end()].islower() and not (text[m.end()].isdigit() and re.search(r"\bNo\.$", text[:m.start()]))]
    return [text[a:b] for a, b in zip([0, *(m.end() for m in ends)], [*(m.start() for m in ends), len(text)], strict=True)]


def read_texts(model, texts: list[str]) -> list[str]:
    """The phonemes of each text. Each different sentence is read once."""
    parts = [cut(clean(text)) for text in texts]
    different = sorted({part for sentences in parts for part in sentences})
    found = dict(zip(different, outputs(model, different), strict=True))
    return [" ".join(found[part] for part in sentences) for sentences in parts]
