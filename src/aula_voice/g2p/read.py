"""The phonemes of any text: the neural G2P, one sentence at a time.

The model also reads a text of two or three sentences, but it makes a few more errors than with one. So the text is cut first.
"""

import re

from .evaluate import outputs
from .sentences import clean


def cut(text: str) -> list[str]:
    """The sentences of `clean` text. A mark with a small letter after it does not end a sentence ("e.g. the")."""
    return re.split(r"(?<=[.!?…])\s+(?=[^\Wa-z]|[^\w\s])", text)


def read_texts(model, texts: list[str], batch: int = 64) -> list[str]:
    """The phonemes of each text. Each different sentence is read once."""
    parts = [cut(clean(text)) for text in texts]
    different = sorted({part for sentences in parts for part in sentences})
    found = dict(zip(different, outputs(model, different, batch), strict=True))
    return [" ".join(found[part] for part in sentences) for sentences in parts]
