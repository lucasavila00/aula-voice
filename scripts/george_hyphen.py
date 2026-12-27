"""The set of a voice with the hyphen of the English G2P in its phonemes (issue #239).

    python scripts/george_hyphen.py <set folder> <g2p.safetensors> <new set folder>

The recordings, the pitch and the lengths stay: these files are hard links. Only the ids and the phonemes are new. Where the G2P
gives a hyphen between two words, the space between the same two words of the clip becomes a hyphen. The words of the clip keep
their phonemes, because the audio chose them (aula_voice.data.g2pset). So the number of tokens stays too.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from aula_voice.data.build import atomic_write, labels_sha256, npy_bytes, read_rows, sha256
from aula_voice.data.phonevoice import _link
from aula_voice.g2p.choice import HYPHEN
from aula_voice.g2p.evaluate import read_texts
from aula_voice.g2p.model import load_model
from aula_voice.g2p.symbols import SOUNDS
from aula_voice.text import tokenize

SOUND = re.compile(f"[{SOUNDS}]+")


def carry(old: str, new: str) -> str | None:
    """The phonemes `old` with the hyphens of `new`, or None when they do not have the same number of words, or no space there."""
    ours, theirs = list(SOUND.finditer(old)), list(SOUND.finditer(new))
    if len(ours) != len(theirs):
        return None
    out = list(old)
    for (a, b), (c, d) in zip(zip(ours, ours[1:]), zip(theirs, theirs[1:])):
        if new[c.end() : d.start()] == HYPHEN:
            if old[a.end() : b.start()] != " ":
                return None
            out[a.end()] = HYPHEN
    return "".join(out)


def main() -> None:
    source, g2p, out = map(Path, sys.argv[1:4])
    manifest = json.loads((source / "manifest.json").read_text())
    data = g2p.read_bytes()
    out.mkdir(parents=True)
    atomic_write(out / "g2p.safetensors", data)
    settings = {**manifest["settings"], "text": {**manifest["settings"]["text"], "g2p": sha256(data)}}
    shards = {name: read_rows(source / name) for name in manifest["shard_dirs"]}
    clips = [row for rows in shards.values() for row in rows if row["kept"]]
    found = dict(zip((row["id"] for row in clips), read_texts(load_model(g2p), [row["text"] for row in clips], "en"), strict=True))
    counts, hashes = Counter(), {}
    for name, rows in shards.items():
        ids, durations = (np.load(source / name / f"{part}.npy") for part in ("ids", "durations"))
        for row in rows:
            if not row["kept"]:
                continue
            old, new = row["phonemes"], found[row["id"]]
            counts["the new G2P gives other phonemes"] += new.replace(HYPHEN, " ") != old
            if HYPHEN not in new:
                continue
            wanted = carry(old, new)
            if wanted is None:
                counts["no place for the hyphen"] += 1
                print("no place:", row["id"], row["text"], old, new, sep="\n  ")
                continue
            counts[f"a hyphen, {row['split']}"] += 1
            counts["hyphens"] += wanted.count(HYPHEN)
            part = slice(*row["tokens"])
            changed = np.array([0, *tokenize(wanted), 0], np.int16)
            assert len(changed) == part.stop - part.start and changed[ids[part] != changed].tolist() == tokenize(HYPHEN) * wanted.count(HYPHEN)
            ids[part] = changed
            row["phonemes"], row["labels_sha256"] = wanted, labels_sha256(changed, durations[part])
        (out / name).mkdir(parents=True)
        done = json.loads((source / name / "done.json").read_text())
        files = {"ids.npy": npy_bytes(ids), "rows.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()}
        for file, content in files.items():
            atomic_write(out / name / file, content)
        for part in ("audio", "prosody", "durations"):
            _link(source / name / f"{part}.npy", out / name / f"{part}.npy")
        fresh = {**done, "settings": settings, "files": {**done["files"], **{file: sha256(content) for file, content in files.items()}}}
        atomic_write(out / name / "done.json", json.dumps(fresh, indent=1, ensure_ascii=False).encode())
        hashes[str(done["shard"])] = sha256(json.dumps(fresh["files"], sort_keys=True))
    result = {**manifest, "settings": settings, "shard_sha256": hashes, "hyphens_from": {"set": source.name, "shard_sha256": manifest["shard_sha256"]}}
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    print(json.dumps({"clips": len(clips), **counts}, indent=1))


if __name__ == "__main__":
    main()
