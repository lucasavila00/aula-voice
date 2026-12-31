"""What a text model of its language knows of each word of the clips of a voice: an input for the text part of the reading (Config.text_states). A step of the pretraining.

    python -m aula_voice.meaning <model folder> <out folder> <g2p.safetensors> <set folder:split>... [--layers 6,12]

The model is an encoder of the Hugging Face transformers library: George has ELECTRA-small, and for Spanish there is SELECTRA small. It reads the whole text of a clip, as
aula gives it to the G2P ("84" is "eighty four"). aula's engine makes the same states, with the model of aula_voice.text_model.

The slots of the G2P say which letter gave each symbol, so each word of the phonemes has its word of the text, also where the
G2P adds a word ("hundred and"). From the phonemes of the G2P the states go to those of the clip as in aula_voice.g2p.states:

- A word: each of its tokens has the mean of the model's pieces of the word. The parts of a hyphenated word are words.
- Words that do not pair one to one: the mean of all the words of that place.
- A mark or a hyphen: the piece of the model that has it.
- A space, the two ends of a text, and a word that the G2P does not have: 0.

Each number is scaled to the mean 0 and the standard deviation 1 of the tokens of the training clips. The files are
<out>/<split>.pt: {clip id: (states [N, C] in fp16, the row of each token in them)}. The tokens of a word share one row.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch

from .data.build import read_rows
from .data.g2pset import _WORD
from .g2p.choice import HYPHEN
from .g2p.front import MARKS, inputs
from .g2p.model import load_model
from .g2p.states import carry, outputs
from .text import VOCAB
from .pretrain import atomic_save

BREAKS = MARKS + HYPHEN + " "
BATCH = 32
_TEXT_WORD = re.compile("[^" + re.escape(BREAKS) + "]+")


def rows_of(folder, split):
    """The clips of a split that the training reads."""
    manifest = json.loads((folder / "manifest.json").read_text())
    excluded = set(manifest["excluded_ids"])
    return [row for name in manifest["shard_dirs"] for row in read_rows(folder / name) if row["kept"] and row["split"] == split and row["id"] not in excluded]


def places(text, symbols, runs, owner, count):
    """(the phonemes of a sentence, for each of their characters the characters (start, end) of the text that gave it, or None)."""
    ipa = "".join(s for s, _ in symbols)
    letters = [[] for _ in range(int(runs[-1]) + 1)]
    for run, letter in zip(runs.tolist(), owner.tolist()):
        letters[run].append(letter)
    letters = [letters[n] for s, n in symbols for _ in s]
    spans = [m.span() for m in _TEXT_WORD.finditer(text)]
    word = {i: span for span in spans for i in range(*span)}
    out, used = [None] * len(ipa), set()
    for m in _WORD.finditer(ipa):
        votes = Counter(word[i] for at in range(*m.span()) for i in letters[at] if i in word)
        count["words of the G2P"] += 1
        if not votes:
            count["words of the G2P with no word of the text"] += 1
            continue
        best, n = votes.most_common(1)[0]
        count["words of the G2P with letters of two words"] += n < 0.8 * votes.total()
        used.add(best)
        out[m.start():m.end()] = [best] * (m.end() - m.start())
    for at, s in enumerate(ipa):
        if s in MARKS + HYPHEN:
            near = [i for i in range(max(0, letters[at][0] - 2), min(len(text), letters[at][-1] + 3)) if text[i] == s]
            out[at] = (near[0], near[0] + 1) if near else None
            count["marks with no mark of the text"] += not near
    count["words of the text with no word of the G2P"] += len(set(spans) - used)
    return ipa, out


@torch.inference_mode()
def states(model, tokenizer, texts, layers, device):
    """[(the characters (start, end) of each piece, the states of each piece [pieces, C])] of the texts."""
    out, order = [None] * len(texts), sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for at in range(0, len(order), BATCH):
        part = order[at:at + BATCH]
        batch = tokenizer([texts[i] for i in part], return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = batch.pop("offset_mapping")
        hidden = model(**batch.to(device), output_hidden_states=True).hidden_states
        hidden = torch.cat([hidden[n] for n in layers], dim=-1).float().cpu()
        for row, i in enumerate(part):
            real = offsets[row, :, 1] > offsets[row, :, 0]
            out[i] = offsets[row][real].tolist(), hidden[row][real].clone()
    return out


def of_span(span, offsets, values, count):
    """The mean of the pieces that share a character with `span`."""
    found = [n for n, (a, b) in enumerate(offsets) if a < span[1] and b > span[0]]
    if not found:
        count["places with no piece of the model"] += 1
        return torch.zeros(values.shape[1])
    return values[found].mean(0)


def of_clips(model, tokenizer, g2p, rows, layers, device, language="en"):
    """({clip id: (states [N, C], the row of each token in them)}, the counts, some clips that do not map exactly)."""
    texts, count, clips, examples, found = inputs([row["text"] for row in rows], language), Counter(), {}, [], {}
    for text, symbols, runs, owner, _ in outputs(g2p, [sentence for text in texts for sentence in text]):
        one = Counter()
        found[text] = *places(text, symbols, runs, owner, one), one
    known = states(model, tokenizer, [" ".join(text) for text in texts], layers, device)
    for row, text, (offsets, values) in zip(rows, texts, known, strict=True):
        ipa, spans, at, own, empty = "", [], 0, Counter(), torch.zeros(1, values.shape[1])
        for sentence in text:
            part, where, one = found[sentence]
            own.update(one)
            ipa += " " * bool(spans) + part
            spans += [None] * bool(spans) + [span and (span[0] + at, span[1] + at) for span in where]
            at += len(sentence) + 1
        means = {span: of_span(span, offsets, values, own) for span in {span for span in spans if span}}
        theirs = torch.stack([means[span] if span else empty[0] for span in spans])
        said = "".join(c for c in row["phonemes"] if c in VOCAB)   # the voice has no token for "¿" and "¡"
        if row["tokens"][1] - row["tokens"][0] != len(said) + 2:
            raise SystemExit(f"{row['id']}: a character is not one token")
        value = torch.cat((empty, carry(ipa, theirs, said, own), empty))
        clips[row["id"]] = value.unique_consecutive(dim=0, return_inverse=True)
        count.update(own)
        count["clips"] += 1
        wrong = sorted(k for k in own if own[k] and (k.startswith("words that") or "no word" in k or "two words" in k or "no piece" in k))
        count["clips where a word does not map exactly"] += bool(wrong)
        if wrong and len(examples) < 12:
            examples.append((wrong, " ".join(text), row["phonemes"]))
    return clips, count, examples


def load(folder, device):
    """(the model, its tokenizer)"""
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa")
    return model.to(device).eval(), AutoTokenizer.from_pretrained(folder, local_files_only=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("g2p", type=Path)
    p.add_argument("sets", nargs="+", help="<set folder>:<split>. The file has the name of the split. The first one gives the scale")
    p.add_argument("--layers", type=lambda s: [int(n) for n in s.split(",")], default=[-1], help="The hidden states, side by side. 0 is the table, and -1 the last layer")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    torch.set_num_threads(6)
    model, tokenizer = load(args.model, args.device)
    g2p = load_model(args.g2p)
    args.out.mkdir(parents=True, exist_ok=True)
    mean = scale = None
    for name in args.sets:
        folder, split = name.rsplit(":", 1)
        language = json.loads((Path(folder) / "manifest.json").read_text())["settings"].get("language", "en")[:2]
        clips, count, examples = of_clips(model, tokenizer, g2p, rows_of(Path(folder), split), args.layers, args.device, language)
        if mean is None:
            every = torch.cat([few[index[::4]] for few, index in clips.values()])
            every = every[every.any(-1)]
            mean, scale = every.mean(0), every.std(0).clamp_min(1e-6)
        clips = {k: (torch.where(few.any(-1, keepdim=True), (few - mean) / scale, 0.0).half(), index) for k, (few, index) in clips.items()}
        atomic_save(clips, args.out / f"{split}.pt")
        print(json.dumps({"set": name, "numbers": len(mean), **dict(sorted(count.items()))}, indent=1), flush=True)
        for example in examples:
            print(*example, sep="\n  ", flush=True)
    atomic_save({"mean": mean, "scale": scale, "layers": args.layers}, args.out / "scale.pt")


if __name__ == "__main__":
    main()
