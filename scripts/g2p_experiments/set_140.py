"""set_140.py <base> <new>: the set data/<base> with the hyphen in the phonemes, in the place of the space between two spoken words
that the text joins with one. The rows and the tests are the same. The labels of a set that `data.py` makes have it already.

A row goes out when it is not known which words of the phonemes the hyphen joins."""

import json
import re
import sys
from collections import Counter

from paths import ROOT
from set_78 import reader

from aula_voice.g2p import words
from aula_voice.g2p.choice import HYPHEN
from aula_voice.g2p.sentences import label
from aula_voice.g2p.symbols import SOUNDS, SYMBOLS

SOUND = re.compile(f"[{SOUNDS}]+")


def joined(text: str, ipa: str, dictionary: dict) -> str | None:
    """The phonemes `ipa` of `text`, whose words have a space between them, with its hyphens. None: they do not have the words of the text."""
    tokens = label(text, dictionary).tokens
    count = [len(SOUND.findall(t.ipa)) if t.ipa else any(map(str.isalnum, t.text)) for t in tokens]
    found = list(SOUND.finditer(ipa))
    if sum(count) != len(found):
        return None
    out = list(ipa)
    for n, token in enumerate(tokens):
        if token.ipa == HYPHEN:
            place = sum(count[:n])
            start, end = found[place - 1].end(), found[place].start()
            if ipa[start:end] != " ":
                return None
            out[start] = HYPHEN
    return "".join(out)


def main() -> None:
    base, out = (ROOT / "data" / name for name in sys.argv[1:3])
    dictionary = words.load(base)
    target = out / "en-GB"
    target.mkdir(parents=True)
    counts = Counter()
    for file in sorted((base / "en-GB").glob("*.jsonl")):
        rows = []
        for row in reader.read(file):
            if HYPHEN in row["text"]:
                ipa = joined(row["text"], row["ipa"], dictionary)
                counts[f"{file.stem}: {'out' if ipa is None else 'a hyphen' if HYPHEN in ipa else 'no hyphen'}"] += 1
                if ipa is None:
                    if counts[f"{file.stem}: out"] <= 15:
                        print("out:", row["text"], "|", row["ipa"])
                    continue
                row = {**row, "ipa": ipa}
            rows.append(row)
        reader.write(target / file.name, rows)
    for name in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
        (out / name).symlink_to(f"../{base.name}/{name}")
    (target / "label").symlink_to("../../g2p-en-63/en-GB/label")
    manifest = json.loads((base / "en-GB/manifest.json").read_text())
    manifest["symbols"] = SYMBOLS
    manifest["files"] = {file.stem: words.file_sha256(file) for file in target.glob("*.jsonl")}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
