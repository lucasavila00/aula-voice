"""What the G2P knows of each token of the clips of a voice: an input for the text part of the reading (Config.text_states). A step of the pretraining.

    python -m aula_voice.g2p.states <set folder> <g2p.safetensors> <out folder>

The G2P reads each clip's text as aula gives it. For each symbol of its output there are two states of 192 numbers: that of the
encoder at the letter that gave the symbol, and that of the last layer at its slots (the mean of the slots of one symbol). They
go to the tokens of the clip:

- A word with the same phonemes: each token has the states of its own symbol.
- A word with other phonemes (the audio of a clip chooses them, `aula_voice.data.g2pset`, or `choice.choose`): each token has the mean of the word.
- Words that do not pair one to one: each token has the mean of all the words of that place.
- A space or a mark: its own symbol, when both sides have the same ones between the same words. Else 0.
- The two ends of a text, and a word that the G2P does not have: 0.

The program prints how many of each there are. Each number is scaled to the mean 0 and the standard deviation 1 of the training
tokens. The files are <out>/<split>.pt: {clip id: [tokens, 384] in fp16}.
"""

import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

from ..data.build import read_rows
from ..data.g2pset import _WORD
from ..text import VOCAB, tokenize
from ..pretrain import atomic_save
from .choice import HYPHEN
from .front import inputs
from .model import BLANK, Codec, load_model
from .symbols import STRESS, VOWELS

BATCH = 32


@torch.inference_mode()
def outputs(model, sentences):
    """For each different sentence: (the sentence, [(symbol, its run)], the run of each slot, the character of each slot, the states
    of each slot [slots, 2 * channels]). A run is the slots one after the other with the same best symbol, or with no symbol."""
    codec, kept = Codec(model.config), {}
    hooks = [getattr(model, name).register_forward_hook(lambda _, __, value, name=name: kept.__setitem__(name, value)) for name in ("encoder", "decoder")]
    order = sorted(set(sentences), key=len)
    for at in range(0, len(order), BATCH):
        part = order[at:at + BATCH]
        codes = [torch.from_numpy(codec.encode(text).astype(np.int64)) for text in part]
        logits, totals = model(torch.nn.utils.rnn.pad_sequence(codes, batch_first=True), torch.tensor([len(c) for c in codes]))
        for row, (text, code) in enumerate(zip(part, codes)):
            best = logits[row, :totals[row]].argmax(-1)
            owner = torch.repeat_interleave(torch.arange(len(code)), model.slot_counts[code])
            states = torch.cat((kept["encoder"][row][owner], kept["decoder"][row, :totals[row]]), dim=-1)
            values, runs = best.unique_consecutive(return_inverse=True)
            yield text, [(codec.symbols[value - 1], n) for n, value in enumerate(values.tolist()) if value != BLANK], runs, owner, states
    for hook in hooks:
        hook.remove()


@torch.inference_mode()
def read(model, sentences):
    """{sentence: (its phonemes from the best symbol of each slot, the states [characters of the phonemes, 2 * channels])}"""
    out = {}
    for text, symbols, runs, _, states in outputs(model, sentences):
        count = runs.bincount()
        means = torch.zeros(len(count), states.shape[1]).index_add_(0, runs, states) / count[:, None]
        out[text] = "".join(s for s, _ in symbols), means[[n for s, n in symbols for _ in s]]
    return out


def key(word):
    """The same for words that sound alike, so the two lists of words line up."""
    return re.sub("[" + VOWELS + STRESS + "ː]+", "ə", word)


def carry(old, states, new, count):
    """The states [characters of `new`, C] of the phonemes `new` of a clip, from those of the G2P's phonemes `old`."""
    # The voice has no token for "¿" and "¡", so they are not in `new`. With them, "¿la" and "la" are two different words.
    heard = [at for at, symbol in enumerate(old) if symbol in VOCAB]
    old, states = "".join(old[at] for at in heard), states[heard]
    ours, theirs = [m.span() for m in _WORD.finditer(new)], [m.span() for m in _WORD.finditer(old)]
    out = torch.zeros(len(new), states.shape[1])
    pairs = [((0, 0), (0, 0))]   # (words of the clip, words of the G2P) that stand for each other; the start and the end too
    words = [[text[a:b] for a, b in spans] for text, spans in ((new, ours), (old, theirs))]
    for kind, a, b, c, d in SequenceMatcher(None, *([key(w) for w in side] for side in words), autojunk=False).get_opcodes():
        if b - a == d - c:
            pairs += [((a + n, a + n + 1), (c + n, c + n + 1)) for n in range(b - a)]
        elif a < b:
            pairs.append(((a, b), (c, d)))
    for (a, b), (c, d) in pairs[1:]:
        x, y = slice(ours[a][0], ours[b - 1][1]), slice(theirs[c][0], theirs[d - 1][1]) if c < d else None
        if y is None:
            count["words that the G2P does not have"] += b - a
        elif new[x] == old[y]:
            out[x] = states[y]
            count["words with the same phonemes"] += b - a
        else:
            out[x] = states[y].mean(0)
            count["words with other phonemes" if b - a == d - c else "words that do not pair one to one"] += b - a
    pairs.append(((len(ours),) * 2, (len(theirs),) * 2))
    for ((_, a), (_, c)), ((b, _), (d, _)) in zip(pairs, pairs[1:]):
        x, y = (slice(spans[i - 1][1] if i else 0, spans[j][0] if j < len(spans) else len(text))
                for i, j, spans, text in ((a, b, ours, new), (c, d, theirs, old)))
        if a == b and c == d and new[x].replace(HYPHEN, " ") == old[y].replace(HYPHEN, " "):
            out[x] = states[y]
            count["spaces and marks that are the same"] += x.stop - x.start
        else:
            count["spaces and marks with 0"] += x.stop - x.start if a == b else 0
    return out


def main(argv=None):
    source, g2p, out = map(Path, argv or sys.argv[1:4])
    torch.set_num_threads(6)
    manifest = json.loads((source / "manifest.json").read_text())
    rows = [row for name in manifest["shard_dirs"] for row in read_rows(source / name) if row["kept"] and row["id"] not in set(manifest["excluded_ids"])]
    texts = inputs([row["text"] for row in rows], "en")
    known = read(load_model(g2p), [sentence for text in texts for sentence in text])
    print(json.dumps({"clips": len(rows), "sentences": len(known)}), flush=True)
    found, counts = {"train": {}, "validation": {}}, {"train": Counter(), "validation": Counter()}
    for row, text in zip(rows, texts, strict=True):
        parts, count, ipa = [known[sentence] for sentence in text], Counter(), row["phonemes"]
        if tokenize(ipa) != [i for c in ipa for i in tokenize(c)] or len(tokenize(ipa)) != len(ipa) or row["tokens"][1] - row["tokens"][0] != len(ipa) + 2:
            raise SystemExit(f"{row['id']}: a character is not one token")
        width = parts[0][1].shape[1]
        space = torch.zeros(1, width)   # between two sentences, as read_texts joins them
        states = torch.cat([x for _, one in parts for x in (one, space)][:-1])
        value = carry(" ".join(one for one, _ in parts), states, ipa, count)
        found[row["split"]][row["id"]] = torch.cat((space, value, space))
        total = counts[row["split"]]
        total.update(count)
        total["clips"] += 1
        total["clips with only the same phonemes and marks"] += not any(count[name] for name in count if "same" not in name)
        total["clips where words do not pair one to one, or are not there"] += bool(count["words that do not pair one to one"] or count["words that the G2P does not have"])
    every = torch.cat(list(found["train"].values()))
    every = every[every.any(-1)]
    mean, scale = every.mean(0), every.std(0).clamp_min(1e-6)
    out.mkdir(parents=True, exist_ok=True)
    for split, clips in found.items():
        print(json.dumps({"split": split, **dict(sorted(counts[split].items()))}, indent=1), flush=True)
        atomic_save({name: torch.where(value.any(-1, keepdim=True), (value - mean) / scale, 0.0).half() for name, value in clips.items()}, out / f"{split}.pt")
    atomic_save({"mean": mean, "scale": scale}, out / "scale.pt")


if __name__ == "__main__":
    main()
