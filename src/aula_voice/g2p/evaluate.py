"""The error of a G2P model on a labelled set.

    .venv/bin/python -m aula_voice.g2p.evaluate <run folder>/g2p.safetensors <set>.jsonl [--show 40]

A set with heteronyms (`heteronyms.jsonl`) also gives the accuracy of each heteronym, and the mixes: the words whose output
is none of their readings ("router" as /ɹˈauːtə/). `malformed` is the part of all words that no word can sound like: a
vowel or a consonant is lost or doubled. `doubts` says how many wrong words the model marks as `new` or `unsure` (choice.py).

A set with a text that aula does not give to the model is an error (front.py).

The phoneme error is the edits between the output and the label, divided by the symbols of the label (stress,
spaces and punctuation are symbols). The word error is the same with whole words, so a wrong stress is a wrong word.
"""

import argparse
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

from .choice import Answer, Shape, sounds_of
from .front import inputs, refuse
from .model import Codec, answer, load_model


def edits(a, b) -> int:
    """The edit distance of two sequences."""
    if a == b:
        return 0
    codes = {item: n for n, item in enumerate({*a, *b})}
    other = np.array([codes[item] for item in b], dtype=np.int64)
    steps = np.arange(len(b) + 1)
    row = steps.copy()
    for n, item in enumerate(a, 1):
        new = np.empty_like(row)
        new[0] = n
        new[1:] = np.minimum(row[1:] + 1, row[:-1] + (other != codes[item]))
        row = np.minimum.accumulate(new - steps) + steps  # an insertion costs one for each step to the right
    return int(row[-1])


def errors(pairs: list[tuple[str, str]], shape: Shape) -> dict[str, float]:
    """The errors of (output, label) pairs."""
    symbols = sum(len(label) for _, label in pairs)
    words = sum(len(sounds_of(label)) for _, label in pairs)
    return {
        "phoneme_error": sum(edits(out, label) for out, label in pairs) / symbols,
        "word_error": sum(edits(sounds_of(out), sounds_of(label)) for out, label in pairs) / words,
        "sentence_error": sum(out != label for out, label in pairs) / len(pairs),
        "malformed": sum(not shape.well_formed(w) for out, _ in pairs for w in sounds(out, shape)) / words,
    }


def sounds(ipa: str, shape: Shape) -> list[str]:
    """The words of `ipa` with no punctuation."""
    return [word for part in sounds_of(ipa) if (word := "".join(c for c in part if c in shape.sounds))]


def mixes(rows: list[dict], found: list[str], shape: Shape) -> int:
    """How many heteronyms have an output that is none of their readings."""
    count = 0
    for row, out in zip(rows, found, strict=True):
        label, words = sounds_of(row["ipa"]), sounds_of(out)
        blocks = SequenceMatcher(None, label, words, autojunk=False).get_opcodes()
        for _, _, place, options in row.get("heteronyms", []):
            for tag, a, b, c, d in blocks:
                if a <= place < b and tag != "equal":
                    word = words[c + place - a] if b - a == d - c else ""
                    count += "".join(s for s in word if s in shape.sounds) not in options
    return count


def heteronyms(rows: list[dict], found: list[str]) -> dict[str, tuple[int, int]]:
    """The right and all places of each "word reading". `row["heteronyms"]` has (word, reading,
    place in the label, all readings)."""
    right, total = Counter(), Counter()
    for row, out in zip(rows, found, strict=True):
        blocks = SequenceMatcher(None, sounds_of(row["ipa"]), sounds_of(out), autojunk=False).get_matching_blocks()
        for word, reading, place, _ in row.get("heteronyms", []):
            total[f"{word} {reading}"] += 1
            right[f"{word} {reading}"] += any(b.a <= place < b.a + b.size for b in blocks)
    return {name: (right[name], total[name]) for name in sorted(total)}


def doubts(rows: list[dict], found: list[Answer], shape: Shape) -> dict[str, int]:
    """How well the doubts of the words find the errors: the words, the ones with a doubt, the wrong words and the broken
    ones, and how many of these two have a doubt."""
    count = Counter()
    for row, one in zip(rows, found, strict=True):
        blocks = SequenceMatcher(None, sounds(row["ipa"], shape), [w.ipa for w in one.words], autojunk=False).get_matching_blocks()
        right = {n for b in blocks for n in range(b.b, b.b + b.size)}
        for n, word in enumerate(one.words):
            broken, wrong = not shape.right(word.ipa), n not in right
            count.update({"words": 1, "new": word.doubt == "new", "unsure": word.doubt == "unsure", "wrong": wrong, "broken": broken,
                          "wrong with a doubt": wrong and word.doubt is not None, "broken with a doubt": broken and word.doubt is not None})
    return dict(count)


@torch.inference_mode()
def answers(model, texts: list[str], batch: int = 64) -> list[Answer]:
    """The phonemes and the words of each text. Texts of about the same length are in one batch."""
    codec, device = Codec(model.config), model.slot_counts.device
    order = sorted(range(len(texts)), key=lambda n: len(texts[n]))
    out = [Answer("", [])] * len(texts)
    for at in range(0, len(order), batch):
        part = order[at : at + batch]
        codes = [torch.from_numpy(codec.encode(texts[n]).astype(np.int64)) for n in part]
        lengths = torch.tensor([len(c) for c in codes], device=device)
        logits, totals = model(torch.nn.utils.rnn.pad_sequence(codes, batch_first=True).to(device), lengths)
        for n, code, row, total in zip(part, codes, logits, totals.tolist(), strict=True):
            out[n] = answer(model, codec, texts[n], code.to(device), row[:total])
    return out


def outputs(model, texts: list[str]) -> list[str]:
    """The phonemes of each text."""
    return [found.ipa for found in answers(model, texts)]


def read_texts(model, texts: list[str], language: str) -> list[str]:
    """The phonemes of each text that a person wrote, as aula reads it: one sentence at a time. Each different sentence is read once."""
    parts = inputs(texts, language)
    different = sorted({part for sentences in parts for part in sentences})
    found = dict(zip(different, outputs(model, different), strict=True))
    return [" ".join(found[part] for part in sentences) for sentences in parts]


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("set", type=Path)
    parser.add_argument("--show", type=int, default=0, help="print this many wrong outputs")
    args = parser.parse_args(argv)
    rows = read(args.set)
    refuse((row["text"] for row in rows), json.loads((args.set.parent / "manifest.json").read_text(encoding="utf-8"))["language"])
    model = load_model(args.model)
    shape = Shape(model.config.symbols)
    full = answers(model, [row["text"] for row in rows])
    found = [one.ipa for one in full]
    wrong = [(row, out) for row, out in zip(rows, found, strict=True) if row["ipa"] != out]
    for row, out in wrong[: args.show]:
        print(f"{row['text']}\n  label  {row['ipa']}\n  model  {out}")
    places = heteronyms(rows, found)
    for name, (right, total) in places.items():
        print(f"{name}  {right}/{total}")
    if places:
        right, total = map(sum, zip(*places.values(), strict=True))
        print(f"all heteronyms  {right}/{total} = {right / total:.4f}, mixes {mixes(rows, found, shape)}")
    print(json.dumps({"rows": len(rows), **errors([(out, row["ipa"]) for row, out in zip(rows, found, strict=True)], shape),
                      "doubts": doubts(rows, full, shape)}))


if __name__ == "__main__":
    main()
