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
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

from aula_voice.data.build import atomic_write, labels_sha256, npy_bytes, read_rows, sha256
from aula_voice.data.phonevoice import _link
from aula_voice.g2p.choice import HYPHEN
from aula_voice.g2p.evaluate import read_texts
from aula_voice.g2p.model import load_model
from aula_voice.g2p.symbols import SOUNDS
from aula_voice.text import tokenize

SOUND = re.compile(f"[{SOUNDS}]+")


def carry(old: str, new: str) -> tuple[str, int]:
    """The phonemes `old` with the hyphens of `new`, and how many of these have no space between the same two words of `old`: there, the
    clip has one word ("oil-can" as /ˈɔɪlkæn/)."""
    ours, theirs = list(SOUND.finditer(old)), list(SOUND.finditer(new))
    place = {n: n for n in range(len(ours))} if len(ours) == len(theirs) else {}
    for kind, a, b, c, d in SequenceMatcher(None, [m.group() for m in ours], [m.group() for m in theirs], autojunk=False).get_opcodes():
        if len(ours) != len(theirs) and b - a == d - c:
            place |= {c + n: a + n for n in range(b - a)}
    out, lost = list(old), 0
    for n, (first, second) in enumerate(zip(theirs, theirs[1:])):
        if new[first.end() : second.start()] == HYPHEN:
            a, b = place.get(n), place.get(n + 1)
            if a is not None and b == a + 1 and old[ours[a].end() : ours[b].start()] == " ":
                out[ours[a].end()] = HYPHEN
            else:
                lost += 1
    return "".join(out), lost


def main() -> None:
    source, g2p, out = map(Path, sys.argv[1:4])
    manifest = json.loads((source / "manifest.json").read_text())
    data = g2p.read_bytes()
    out.mkdir(parents=True)
    atomic_write(out / "g2p.safetensors", data)
    settings = {**manifest["settings"], "text": {**manifest["settings"]["text"], "g2p": sha256(data)}}
    shards = {name: read_rows(source / name) for name in manifest["shard_dirs"]}
    clips = [row for rows in shards.values() for row in rows if row["kept"]]
    found = dict(zip((row["id"] for row in clips), read_texts(load_model(g2p).to("cuda" if torch.cuda.is_available() else "cpu"), [row["text"] for row in clips], "en"), strict=True))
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
            wanted, lost = carry(old, new)
            if lost:
                counts["hyphens with no space in the clip"] += lost
                print("no space:", row["id"], row["text"], old, new, sep="\n  ")
            if wanted == old:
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
