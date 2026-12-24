#!/usr/bin/env python3
"""Trains the encoder of the English G2P on raw text, before it sees phonemes: it fills in hidden characters and words.

    P=".venv/bin/python scripts/g2p_pretrain.py"; W=<work folder>
    $P texts --work $W --data <data folder> --open <folder>   # the sentences of OPEN_TEXTS (g2p_reader.py), as characters
    $P train --work $W --data <data folder>                   # on the GPU: pretrained-<steps>.pt
    .venv/bin/python -m aula_voice.g2p.train --start $W/pretrained-00040000.pt ...

A sentence that is close to a test sentence is not in the text, and no sentence with a word of the held-out families. The
other layers of the G2P (the slots and the output) start as in a run without this step.
"""

import argparse
import dataclasses
import functools
import hashlib
import json
import multiprocessing
import time
from collections import Counter
from pathlib import Path

import numpy as np
from g2p_reader import OPEN_TEXTS, batches, cut, load_tests, read

from aula_voice.g2p.data import family, spoken_words
from aula_voice.g2p.front import WORDS, inputs

HELD = ("words", "names", "new_words", "new_names")
SENTENCES = 3_000_000  # of each source
WORD_PART, LETTER_PART = 0.15, 0.05  # the part of the words, and of the other characters, that is hidden

_tests: list = []
_held: set[str] = set()
_code: dict[str, int] = {}
_family = functools.lru_cache(500_000)(family)


def _found(texts: list[str]) -> tuple[list[bytes], int]:
    good, out = [], 0
    for sentence in (text for found in inputs(cut(texts), "en") for text in found):  # as aula gives them to the model
        if WORDS.fullmatch(sentence) and _code.keys() >= set(sentence) and not any(_family(w.lower()) in _held for w in spoken_words(sentence)) and not _tests[0].match(sentence):
            good.append(bytes(_code[c] for c in sentence))
        else:
            out += 1
    return good, out


def texts(args) -> None:
    folder = args.data / "en-GB"
    _tests.append(load_tests(args.data))
    _held.update(family(row["text"].lower()) for name in HELD for row in read(folder / f"{name}.jsonl"))
    characters = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["characters"]
    _code.update({c: n + 1 for n, c in enumerate(characters)})
    args.work.mkdir(parents=True, exist_ok=True)
    seen, rows = set(), []
    for name in OPEN_TEXTS:
        counts = Counter()
        with multiprocessing.get_context("fork").Pool(10) as pool:
            for good, out in pool.imap(_found, batches(args.open, name)):
                counts["not used"] += out
                for row in good:
                    key = hashlib.blake2b(row, digest_size=8).digest()
                    if key not in seen:
                        seen.add(key)
                        rows.append(row)
                        counts["sentences"] += 1
                if counts["sentences"] >= SENTENCES:
                    pool.terminate()
                    break
        print(name, dict(counts), flush=True)
    np.save(args.work / "characters.npy", np.frombuffer(b"".join(rows), dtype=np.uint8))
    np.save(args.work / "lengths.npy", np.array([len(row) for row in rows], dtype=np.int32))


def hide(codes, spaces, generator):
    """The characters to hide: whole words, and single characters. `codes` is [B, N], with 0 after the end."""
    import torch

    word = torch.cumsum(spaces, 1)
    chosen = torch.rand((codes.shape[0], codes.shape[1] + 1), device=codes.device, generator=generator) < WORD_PART
    single = torch.rand(codes.shape, device=codes.device, generator=generator) < LETTER_PART
    return (chosen.gather(1, word) & ~spaces | single) & (codes > 0)


def train(args) -> None:
    import torch
    from torch.nn import functional as F

    from aula_voice.g2p.model import G2P, Config, length_mask
    from aula_voice.g2p.train import learning_rate

    manifest = json.loads((args.data / "en-GB" / "manifest.json").read_text(encoding="utf-8"))
    config = Config(characters=manifest["characters"], symbols=manifest["symbols"], channels=args.channels,
                    feedforward=4 * args.channels, layers=args.layers, loops=args.loops)
    torch.manual_seed(1)
    model = G2P(config).cuda()
    hidden_one = torch.nn.Parameter(torch.randn(config.channels, device="cuda") * 0.02)
    out = torch.nn.Linear(config.channels, len(config.characters) + 1).cuda()
    trained = [*model.characters.parameters(), *model.encoder.parameters(), *([model.passes] if config.loops > 1 else []), hidden_one, *out.parameters()]
    optimizer = torch.optim.AdamW(trained, lr=args.learning_rate, betas=(0.9, 0.98), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step, 1_000, args.steps // 3))
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator("cuda").manual_seed(2)
    text, lengths = np.load(args.work / "characters.npy"), np.load(args.work / "lengths.npy")
    starts, rng = np.concatenate(([0], np.cumsum(lengths[:-1], dtype=np.int64))), np.random.default_rng(3)
    space = config.characters.index(" ") + 1
    order = np.argsort(lengths, kind="stable")
    cuts, at = [0], 0
    while at < len(order):  # each batch has rows of one length, about
        size = max(1, args.budget // int(lengths[order[min(len(order) - 1, at + args.budget // int(lengths[order[at]]))]]))
        at = min(len(order), at + size)
        cuts.append(at)
    batches, step, losses, right, began = [], 0, [], [], time.monotonic()
    model.train()
    while step < args.steps:
        if not batches:
            batches = list(rng.permutation(len(cuts) - 1))
        n = batches.pop()
        rows = order[cuts[n] : cuts[n + 1]]
        codes = np.zeros((len(rows), int(lengths[rows].max())), dtype=np.int64)
        for k, row in enumerate(rows):
            codes[k, : lengths[row]] = text[starts[row] : starts[row] + lengths[row]]
        codes = torch.from_numpy(codes).cuda(non_blocking=True)
        away = hide(codes, codes == space, generator)
        with torch.autocast("cuda", dtype=torch.float16):
            given = torch.where(away[..., None], hidden_one, model.characters(codes))
            logits = out(model.encode(given, length_mask(torch.from_numpy(lengths[rows]).cuda(), codes.shape[1]))[away])
        loss = F.cross_entropy(logits.float(), codes[away])
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        step += 1
        if step % 50 == 0:
            losses.append(loss.item())
            right.append((logits.argmax(-1) == codes[away]).float().mean().item())
        if step % 1_000 == 0:
            print(json.dumps({"step": step, "loss": round(float(np.mean(losses)), 4), "right": round(float(np.mean(right)), 4),
                              "steps_per_second": round(1_000 / (time.monotonic() - began), 2)}), flush=True)
            losses, right, began = [], [], time.monotonic()
    torch.save({"config": dataclasses.asdict(config), "model": model.state_dict()}, args.work / f"pretrained-{step:08d}.pt")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("texts", "train"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--open", type=Path, help="the folder with the files of OPEN_TEXTS")
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--budget", type=int, default=24_000, help="the characters of a batch, with the padding")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=192)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--loops", type=int, default=1)
    args = parser.parse_args(argv)
    {"texts": texts, "train": train}[args.step](args)


if __name__ == "__main__":
    main()
