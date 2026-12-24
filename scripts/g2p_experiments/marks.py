"""marks.py <models…>: one letter alone, and one common word alone, with each mark. The mark must not change the sound.

CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/g2p_experiments/marks.py runs/<run>/g2p-with-list.safetensors"""

import re
import sys
from collections import Counter

from paths import ROOT

from aula_voice.g2p import words
from aula_voice.g2p.evaluate import read_texts
from aula_voice.g2p.model import load_model
from aula_voice.g2p.sentences import label
from set_78 import letter_rows, reader

if __name__ == "__main__":
    data = ROOT / "data/g2p-en-75"
    dictionary = words.load(data)
    letters = [row for row in letter_rows() if row["text"][-1] not in ":;"]
    count = Counter(
        word
        for row in reader.read(data / "en-GB/train.jsonl")
        if row["source"] != "word"
        for word in re.findall(r"(?<![\w'-])[a-z]+(?:'[a-z]+)?(?![\w'-])", row["text"])
    )
    common = [word for word, _ in count.most_common(1_600) if len(word) > 1][:1_500]
    texts = [word + mark for word in common for mark in ("", ".", "!", "?")]
    right = [label(text, dictionary).ipa for text in texts]
    for path in sys.argv[1:]:
        model = load_model(path)
        said = read_texts(model, [row["text"] for row in letters], "en")
        wrong = [(row["text"], one) for row, one in zip(letters, said, strict=True) if one != row["ipa"]]
        said = read_texts(model, texts, "en")
        places = range(0, len(texts), 4)
        moved = [said[n : n + 4] for n in places if len({one.rstrip(".!?") for one in said[n : n + 4]}) > 1]
        bad = [(text, one) for text, one, wanted in zip(texts, said, right, strict=True) if wanted and one != wanted]
        print(
            f"{path}: letters wrong {len(wrong)} of {len(letters)}; words that change with the mark {len(moved)} of {len(common)}; "
            f"texts of one word wrong {len(bad)} of {sum(r is not None for r in right)}"
        )
        print("  ", wrong[:12], "\n  ", moved[:12], "\n  ", bad[:12])
