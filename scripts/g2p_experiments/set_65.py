"""The set of run 65: the set of run 63 and the words of run 64."""

import json
import random
import shutil
from aula_voice.g2p import words
from paths import ROOT

B = ROOT / "data"
out = B / "g2p-en-65/en-GB"
out.mkdir(parents=True, exist_ok=True)
old = {json.loads(line)["text"] for line in open(B / "g2p-en-60/en-GB/train.jsonl")}
L = open(B / "g2p-en-63/en-GB/train.jsonl").read().splitlines()
n = len(L)
L += [
    line for line in open(B / "g2p-en-64/en-GB/train.jsonl").read().splitlines() if json.loads(line)["text"] not in old
]
random.Random(65).shuffle(L)
(out / "train.jsonl").write_text("\n".join(L) + "\n")
for f in (B / "g2p-en-63/en-GB").glob("*.jsonl"):
    if f.name != "train.jsonl":
        shutil.copy(f, out / f.name)
for a in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
    (out.parent / a).symlink_to("../g2p-en-63/" + a)
(out / "label").symlink_to("../../g2p-en-56/en-GB/label")
m = json.load(open(B / "g2p-en-63/en-GB/manifest.json"))
m["files"]["train"] = words.file_sha256(out / "train.jsonl")
(out / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
print(n, "+", len(L) - n)
