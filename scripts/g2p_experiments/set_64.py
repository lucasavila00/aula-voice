"""set_64.py <base> <new>: the set data/<base> and the words of misaki's lists that our dictionary does not have, one row each."""

import json
import random
import shutil
import sys
from aula_voice.g2p import words, data
from aula_voice.g2p.symbols import one_main_stress, right_shape
from aula_voice.g2p.model import fits
from paths import ROOT

B = ROOT / "data"
D = B / sys.argv[1]
out = B / sys.argv[2] / "en-GB"
out.mkdir(parents=True, exist_ok=True)
d = words.load(D)
m = words.read_misaki(D)
man = json.load(open(D / "en-GB/manifest.json"))
C = set(man["characters"])
held = {
    data.family(json.loads(line)["text"].lower())
    for n in ("words", "names", "new_words", "new_names")
    for line in open(D / f"en-GB/{n}.jsonl")
}
rows = []
for w, v in sorted(m.items()):
    if w in d or w.lower() in d or not w.isalpha() or len(w) < 3 or w.isupper():
        continue
    v = one_main_stress(v)
    if not right_shape(v) or not fits(w, v) or not C.issuperset(w) or not held.isdisjoint(data.stems(w)):
        continue
    rows.append({"text": w, "ipa": v, "source": "word"})
L = open(D / "en-GB/train.jsonl").read().splitlines() + [json.dumps(r, ensure_ascii=False) for r in rows]
random.Random(64).shuffle(L)
(out / "train.jsonl").write_text("\n".join(L) + "\n")
for f in (D / "en-GB").glob("*.jsonl"):
    if f.name not in ("train.jsonl", "unsure.jsonl"):
        shutil.copy(f, out / f.name)
for name in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
    if not (out.parent / name).exists():
        (out.parent / name).symlink_to(f"../{D.name}/{name}")
man["files"]["train"] = words.file_sha256(out / "train.jsonl")
(out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
print(len(rows), "rows more")
