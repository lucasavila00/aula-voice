"""hyphens.py <model>...: what each G2P gives for phrases with a hyphen, and for the same phrases with a space."""

import sys
from pathlib import Path

from aula_voice.g2p.choice import HYPHEN
from aula_voice.g2p.evaluate import read_texts
from aula_voice.g2p.model import load_model

PHRASES = """word-for-word;well-known;state-of-the-art;step-by-step;up-to-date;follow-up;mother-in-law;Wi-Fi;A-levels;twenty-five;json-yaml;long-term;
high-quality;open-source;real-time;self-hosted;built-in;read-only;end-to-end;trade-off;pre-built;co-author;ten-year-old;check-in;copy-paste""".replace("\n", "").split(";")
FRAME = "He says {} again."

for path in sys.argv[1:]:
    model = load_model(Path(path))
    texts = [FRAME.format(phrase) for phrase in PHRASES]
    joined, apart = (read_texts(model, given, "en") for given in (texts, [text.replace("-", " ") for text in texts]))
    print(path)
    for phrase, a, b in zip(PHRASES, joined, apart, strict=True):
        a, b = (ipa.removeprefix("hi sˈɛz ").removesuffix(" əɡˈɛn.") for ipa in (a, b))
        print(f"  {phrase:18} {a:32} {b:32} {'only the hyphen' if a != b and a.replace(HYPHEN, ' ') == b else 'the same' if a == b else 'OTHER SOUNDS'}")
    print(f"  {sum(a != b for a, b in zip(joined, apart, strict=True))} of {len(PHRASES)} differ")
