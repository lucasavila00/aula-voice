"""The listening page: George (v0.0.4-george) reads each text with each G2P. On the CPU:
    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/g2p_experiments/page.py [<short name of a column>…]
It writes the page in runs/60-listen/wav/ again, and the sounds of the given columns (of all, with no name). columns.json there has the models. The texts are chosen one time, by the rule on the page, and
stay in texts.json (page_texts.json here is a copy)."""

import html
import json
import sys
from difflib import SequenceMatcher
import torch
from aula_voice.config import Config
from aula_voice.g2p.front import inputs
from aula_voice.g2p.model import load_model
from aula_voice.g2p.evaluate import read_texts
from aula_voice.model import Student
from aula_voice.text import tokenize
from aula_voice.pretrain import write_wav
from paths import ROOT

torch.set_num_threads(4)
R = ROOT / "runs"
H = R / "60-listen"
W = H / "wav"
D = R.parent / "data/g2p-en-63/en-GB"
COLUMNS = json.loads((H / "columns.json").read_text())  # [[name, short name, model file under runs/]]
MAKE = sys.argv[1:] or [short for _, short, _ in COLUMNS]
WORDS = ("read", "lead", "bass", "live", "export", "record")
FRAME = "She wrote about {} in her letter."


def rows(name):
    return [json.loads(line) for line in (D / f"{name}.jsonl").open(encoding="utf-8")]


def bare(ipa):
    return ipa.split()


def wrong(right, said):
    """The places of the words of `said` that are not the right ones, and those of `right`."""
    a, b = bare(right), bare(said)
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return {j for j in range(len(b))} - {m.b + k for m in blocks for k in range(m.size)}, {i for i in range(len(a))} - {
        m.a + k for m in blocks for k in range(m.size)
    }


def choose(models):
    out, used = [], set()

    def take(kind, group, ok, limit):
        n = 0
        for r in group:
            if n < limit and r["text"] not in used and ok(r):
                used.add(r["text"])
                out.append({"kind": kind, "text": r["text"], "ipa": r["ipa"]})
                n += 1

    def say(group):
        said = [read_texts(m, [r["text"] for r in group], "en") for m in models]
        return [{**r, "said": [s[n] for s in said]} for n, r in enumerate(group)]

    def differ(r):
        return len(set(r["said"])) > 1

    def good(r):
        return [s == r["ipa"] for s in r["said"]]

    het = say([r for r in rows("heteronyms") if len(r["text"]) < 110])
    for word in WORDS:

        def apart(r):  # the models do not agree on this word
            places = [place for w, _, place, *_ in r["heteronyms"] if w.lower() == word]
            return any(len({p in wrong(r["ipa"], s)[1] for s in r["said"]}) > 1 for p in places)

        take(f"“{word}”", het, apart, 1)
    take("v0.0.3 is right, a new model is wrong", het, lambda r: good(r)[0] and not all(good(r)[1:]), 3)
    base = read_texts(models[0], [FRAME.format("X")], "en")[0]
    for name, kind in (("new_words", "Rare word"), ("new_names", "Rare name")):
        framed = [{"text": FRAME.format(r["text"]), "ipa": base.replace("ˈɛks", r["ipa"])} for r in rows(name)[:150]]
        framed = say(framed)
        take(kind, framed, differ, 3)
        take(f"{kind}: v0.0.3 is right, a new model is wrong", framed, lambda r: good(r)[0] and not all(good(r)[1:]), 1)
    take("Tool name", say(rows("technical")), differ, 2)
    take("Must stay the same", say(rows("sentences")[:60]), lambda r: all(good(r)), 3)
    return out


if __name__ == "__main__":
    models = [load_model(R / path) for *_, path in COLUMNS]
    if not (H / "texts.json").exists():
        (H / "texts.json").write_text(json.dumps(choose(models), ensure_ascii=False, indent=1))
    texts = json.loads((H / "texts.json").read_text())
    given = [" ".join(found) for found in inputs([t["text"] for t in texts], "en")]  # as aula gives them to the G2P
    said = [read_texts(m, given, "en") for m in models]
    state = torch.load(R / "53-listen/voices/44-george-new-g2p.pt", map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"] | {"breath_noise": True})
    voice = Student(config).eval()
    voice.load_state_dict(state["model"])
    body = ""
    for n, t in enumerate(texts):
        cells = ""
        for (name, short, _), lines in zip(COLUMNS, said):
            ids = tokenize(lines[n])
            row = torch.tensor([[0, *ids, 0]])
            file = f"en-{n + 1:02d}--{short}.wav"
            if short in MAKE:
                with torch.inference_mode():
                    wave = voice.synthesize(row, torch.tensor([row.shape[1]]), torch.tensor([0]))[0][0]
                write_wav(W / file, wave.numpy(), config.sample_rate)
            bad, _ = wrong(t["ipa"], lines[n])
            shown = " ".join(
                f"<b>{html.escape(w)}</b>" if k in bad else html.escape(w) for k, w in enumerate(bare(lines[n]))
            )
            cells += f'<td><audio controls preload=metadata src="{file}"></audio><br><code>{shown}</code></td>'
            print(
                n + 1,
                t["kind"],
                "|",
                t["text"],
                "|",
                short,
                "|",
                "right" if not bad else "wrong",
            )
        body += f"<tr><td class=k>{html.escape(t['kind'])}</td><td class=t>{html.escape(given[n])}<br><code>{html.escape(t['ipa'])}</code></td>{cells}</tr>"
    head = "".join(f"<th>{html.escape(name)}</th>" for name, *_ in COLUMNS)
    (
        W / "index.html"
    ).write_text(f"""<!doctype html><html lang=en><meta charset=utf-8><title>English G2P: v0.0.3, the release candidate and the big model</title>
<style>body{{font:16px sans-serif;margin:2em}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #ddd;vertical-align:middle}}
.t{{max-width:380px}}.k{{color:#555;max-width:150px}}audio{{width:260px}}code{{color:#777;font-size:13px}}code b{{color:#c00}}</style>
<h1>English G2P: v0.0.3, the release candidate and the big model</h1>
<p><strong>The big model did not get the last training. The new small model did.</strong></p>
<p>George (v0.0.4-george) reads each text. Only the G2P changes. The right phonemes are under the text. A word in red has other phonemes than the right ones.</p>
<p>The texts are in the form that aula gives to the G2P. A text and its phonemes can be learned rows: the rare words and names, and the texts of one letter or one word.</p>
<p>The groups "Fault of #196 or #213" are the texts of those issues. "New technical text" has texts that were written for this page.</p>
<table><tr><th></th><th>Text</th>{head}</tr>{body}</table></html>""")
