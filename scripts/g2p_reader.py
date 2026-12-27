#!/usr/bin/env python3
"""A pretrained encoder that picks the pronunciation of a word from its sentence. It labels sentences for the English G2P.

    R=".venv/bin/python scripts/g2p_reader.py"; W=<work folder>
    $R rows --data <data folder> --work $W                       # the questions with an answer, from the training set
    $R train --work $W --encoder <folder of the encoder>         # on the GPU
    $R measure --work $W --data <data folder>                    # the held-out tests, and the chance from which a word is right
    $R relabel --work $W --data <data folder> --out <data folder> # the training set and the tests, with the words of LIKE again
    $R correct --work $W --data <data folder> --out <data folder> # the training labels that the encoder is sure are wrong
    $R texts --work $W --data <data folder> --open <folder>      # new sentences from OPEN_TEXTS, with a heteronym
    $R label --work $W --data <data folder> --out <reader.jsonl> # the new sentences with their labels

It is a tool for the data: aula does not get it. The encoder never writes phonemes. It gives a chance to each pronunciation
that the dictionary or the rules (sentences.py) allow for a word, for the words with more than one meaning ("lead"), and
for the small words that are weak or strong ("that"). It learns from the labels of the training set.

A sentence that is too close to a test sentence is in no step (`TestSet`). Of the other sentences, 1 in 40 is held out: they
give each word the lowest chance from which its answers are right often enough (`PRECISION`).
"""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import multiprocessing
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from aula_voice.data.pins import file_sha256
from aula_voice.data.testset import TestSet
from aula_voice.g2p import words
from aula_voice.g2p.choice import sounds_of
from aula_voice.g2p.front import inputs
from aula_voice.g2p.sentences import WORDS, label
from aula_voice.g2p.symbols import SOUNDS

SMALL = {"that", "have", "has", "had", "do", "does", "did", "who", "which", "when", "where", "whose"}
SOURCES = {"tatoeba", "common-voice", "libritts-r", "llm-write", "llm-written", "llm-invent", "corrected", "aula-style"}
DEV = 40
EACH = 3_000  # the rows of each pronunciation; a small word gets five times this
PRECISION = 0.99
NEW = 2_000  # new rows of a pronunciation
MORE = 4
CANDIDATES = 9_000  # the new sentences of a word, from each source
OPEN_TEXTS = {  # (address, SHA-256, license)
    "wikipedia-en-00001.parquet": (
        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/"
        "20231101.en/train-00001-of-00041.parquet",
        "6cd57a5825312ca966313d4a1b614690b5c4fb53cee9b124bc0e999977eb36cf", "CC BY-SA 3.0 and GFDL (Wikipedia)"),
    "stackexchange-0003.json.gz": (
        "https://huggingface.co/datasets/common-pile/stackexchange_filtered/resolve/c0ac7373830c688a43fc12d1988c4b19ccd884ab/"
        "stackexchange-dolma-0003.json.gz",
        "124c3c96f23f6265e2a4b48d7fe846282b445dbdb99a46b18d720678975963cb", "CC BY-SA 3.0 and 4.0 (Stack Exchange)"),
    "gutenberg-0003.json.gz": (
        "https://huggingface.co/datasets/common-pile/project_gutenberg_filtered/resolve/3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7/"
        "project_gutenberg-dolma-0003.json.gz",
        "b06aecef29b9277fd58008a7c16821eac3bf113fdc0faa8848d3925aab9127e0", "public domain (Project Gutenberg)"),
}
ROWS = 48  # of a batch: DeBERTa needs memory for each row
_NOUN_VERB, _ADJECTIVE_VERB = ("export", "ˈɛkspˌɔːt", "ɪkspˈɔːt"), ("separate", "sˈɛpəɹət", "sˈɛpəɹˌeɪt")
LIKE = {  # words that the training set has with one pronunciation: the class of another word answers (noun or adjective, verb)
    "increases": ("increase", "ˈɪnkɹˌiːs", "ɪnkɹˈiːs"), "deserts": ("desert", "dˈɛzət", "dɪzˈɜːt"),
    "combines": ("combine", "kˈɒmbaɪn", "kəmbˈaɪn"), "confines": ("confine", "kˈɒnfaɪn", "kənfˈaɪn"),
    "overlaps": ("overlap", "ˈəʊvəlˌæp", "ˌəʊvəlˈæp"), "replays": ("replay", "ɹˈiːpleɪ", "ɹiːplˈeɪ"),
    "resets": ("reset", "ɹˈiːsɛt", "ɹɪsˈɛt"), "recounts": ("recount", "ɹˈiːkaʊnt", "ɹɪkˈaʊnt"),
    "transplants": ("transplant", "tɹˈɑːnzplɑːnt", "tɹɑːnzplˈɑːnt"), "bows": ("bow", "bˈəʊ", "bˈaʊ"),
    "abuses": ("abuse", "əbjˈuːs", "əbjˈuːz"), "advocates": ("advocate", "ˈædvəkɪt", "ˈædvəkˌeɪt"),
    **dict.fromkeys(("decrease", "decreases", "refund", "refunds", "protest", "protests", "incline", "inclines", "intrigue",
                     "intrigues", "analyses"), _NOUN_VERB),
    **dict.fromkeys(("associate", "associates", "aggregate", "aggregates", "deliberate"), _ADJECTIVE_VERB),
}
LIKE_CHANCE = 0.98
ONLY = {"invalid": "ɪnvˈælɪd", "learned": "lˈɜːnd"}  # the encoder gives the other one too often ("the weights are learned")
TESTS = ("heteronyms", "sentences", "technical", "hard", "corrections", "letters", "aula")

_dictionary: dict = {}
_tests: list = []
_wanted: set[str] = set()


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def options(word: str, opens: bool, dictionary: dict) -> list[str]:
    """The pronunciations of a heteronym that a sentence can have."""
    entry = dictionary.get(word.lower()) if opens or word.islower() else dictionary.get(word) or dictionary.get(word.lower())
    if not entry or not entry["sure"]:
        return []
    found = list(dict.fromkeys(r["ipa"] for r in entry["readings"]))
    return found + ["jˈuːst"] * (word.lower() == "used")


def questions(text: str, dictionary: dict):
    """(label, questions) of a sentence. A question is a word that can have more than one pronunciation: {"n", "start", "end", "word",
    "options", "asked"}. `asked` is true when the rules do not decide it. None for a sentence with another uncertain word."""
    found = label(text, dictionary)
    reasons = {n: (kind, given) for kind, n, given in found.reasons}
    if any(kind not in ("reading", "stress") for kind, _ in reasons.values()):
        return None
    out, at = [], 0
    first = next((n for n, t in enumerate(found.tokens) if t.kind in WORDS), None)
    for n, token in enumerate(found.tokens):
        small = token.text.lower()
        if n in reasons or token.kind == "word" and small in SMALL and token.ipa:
            out.append({"n": n, "start": at, "end": at + len(token.text), "word": small, "options": reasons.get(n, ("", []))[1], "asked": n in reasons})
        elif token.kind == "word" and len(small) > 1 and small not in ("is", "his", "he", "be", "as", "with", "us"):
            can = options(token.text, n == first, dictionary)
            if len(can) > 1 and token.ipa in can:
                out.append({"n": n, "start": at, "end": at + len(token.text), "word": small, "options": can, "asked": False})
        at += len(token.text)
    return found, out


def places(found, asked: list[dict]) -> tuple[dict[int, int], int]:
    """The place of each question in the words of the phonemes, and how many words these have."""
    text, out, wanted = "", {}, {q["n"] for q in asked}
    for n, token in enumerate(found.tokens):
        if n in wanted:
            out[n] = len(sounds_of(text + "x")) - 1
        text += token.ipa or ("" if token.ipa == "" else "x")
    return out, len(sounds_of(text))


def parts(ipa: str) -> list[str]:
    """The words of the phonemes, and the space or the hyphen between two of them."""
    return re.split("([ -])", ipa)


def solved(row: dict) -> dict | None:
    """The questions of a labelled row with their answers."""
    if not (result := questions(row["text"], _dictionary)):
        return None
    found, asked = result
    if not asked:
        return None
    ipa = sounds_of(row["ipa"])
    where, size = places(found, asked)
    if size != len(ipa):
        return None
    for q in asked:
        q["answer"] = "".join(c for c in ipa[where[q["n"]]] if c in SOUNDS)
        q["place"] = where[q["n"]]
    return {"text": row["text"], "source": row["source"], "questions": asked}


def _solved(row: dict) -> dict | None:
    return None if _tests[0].match(row["text"]) else solved(row)


def held(text: str) -> bool:
    return int.from_bytes(hashlib.sha256(("dev " + text.lower()).encode()).digest()[:8], "big") % DEV == 0


def load_tests(data: Path) -> TestSet:
    return TestSet([row["text"] for name in TESTS for row in read(data / "en-GB" / f"{name}.jsonl")])


def rows(args) -> None:
    _dictionary.update(words.load(args.data))
    _tests.append(load_tests(args.data))
    given = {row["text"]: row for row in read(args.data / "en-GB" / "train.jsonl") if row["source"] in SOURCES}
    with multiprocessing.get_context("fork").Pool(10) as pool:
        found = [row for row in pool.imap_unordered(_solved, given.values(), 2_000) if row]
    random.Random(1).shuffle(sorted(found, key=lambda row: row["text"]))
    found.sort(key=lambda row: hashlib.sha256(row["text"].encode()).digest())
    dev = [row for row in found if held(row["text"]) and any(q["asked"] for q in row["questions"])]
    train, taken = [], Counter()
    for only_asked in (True, False):  # the answers that no rule gives come first
        for row in found:
            keys = {(q["word"], q["answer"]) for q in row["questions"] if q["asked"] == only_asked}
            if held(row["text"]) or row.get("used") or not any(taken[k] < EACH * (5 if k[0] in SMALL else 1) for k in keys):
                continue
            row["used"] = True
            taken.update((q["word"], q["answer"]) for q in row["questions"])
            train.append(row)
    args.work.mkdir(parents=True, exist_ok=True)
    write(args.work / "train.jsonl", train)
    write(args.work / "dev.jsonl", dev)
    print(json.dumps({"sentences": len(found), "train": len(train), "dev": len(dev), "pronunciations": len(taken),
                      "of heteronyms": sum(k[0] not in SMALL for k in taken)}))


def documents(folder: Path, name: str):
    if file_sha256(folder / name) != OPEN_TEXTS[name][1]:
        raise SystemExit(f"{folder / name} is not the pinned file")
    if name.endswith(".parquet"):
        import pyarrow.parquet

        for part in pyarrow.parquet.ParquetFile(folder / name).iter_batches(500, columns=["text"]):
            yield from part.column(0).to_pylist()
    else:
        with gzip.open(folder / name, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)["text"]


def batches(folder: Path, name: str):
    """The documents in lists of 500."""
    found = documents(folder, name)
    return iter(lambda: list(itertools.islice(found, 500)), [])


def cut(texts: list[str]) -> list[str]:
    """The full sentences of some documents, as aula gives them to the G2P."""
    parts = [" ".join(part.split()) for text in texts for part in (re.split(r"\n\s*\n", text) if text.count("\n\n") > 3 else text.split("\n"))]
    return [sentence for found in inputs(parts, "en") for sentence in found
            if SENTENCE.fullmatch(sentence) and 4 <= sentence.count(" ") + 1 <= 32 and sentence.count('"') % 2 == 0 and not SHORT.search(sentence)]


SENTENCE = re.compile(r"[A-Z\"][A-Za-z ,;:'\"—-]{12,200}[a-z\"][.!?]\"?")
SHORT = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Prof|Rev|Gen|Col|Capt|Lt|Sgt|Jr|Sr|vs|etc|Co|Inc|Ltd|No|Vol|Fig|pp|ca|approx|[A-Za-z])\.$")


def _found(texts: list[str]) -> list[dict]:
    """The sentences of some documents with a word of `_wanted` and no word that the dictionary does not have."""
    out = []
    for sentence in cut(texts):
        if not _wanted.isdisjoint(re.findall("[a-z]+", sentence.lower())) and (result := questions(sentence, _dictionary)):
            asked = [q for q in result[1] if q["asked"]]
            if any(q["word"] in _wanted for q in asked) and not _tests[0].match(sentence):
                out.append({"text": sentence, "questions": asked})
    return out


def texts(args) -> None:
    _dictionary.update(words.load(args.data))
    _tests.append(load_tests(args.data))
    count = Counter((q["word"], q["answer"]) for row in read(args.work / "train.jsonl") for q in row["questions"] if q["word"] not in SMALL)
    _wanted.update(LIKE, (word for word, n in Counter(word for word, _ in count).items() if n > 1))
    seen = {row["text"] for row in read(args.data / "en-GB" / "train.jsonl")}
    with (args.work / "texts.jsonl").open("w", encoding="utf-8") as stream:
        for name in OPEN_TEXTS:
            taken = Counter()
            with multiprocessing.get_context("fork").Pool(10) as pool:
                for rows_ in pool.imap(_found, batches(args.open, name)):
                    for row in rows_:
                        keys = {q["word"] for q in row["questions"]} & _wanted
                        if row["text"] not in seen and any(taken[key] < CANDIDATES for key in keys):
                            seen.add(row["text"])
                            taken.update(keys)
                            stream.write(json.dumps({**row, "source": name.split("-")[0]}, ensure_ascii=False) + "\n")
            print(name, len(taken), "words", taken.most_common(3), "with under 300:", sum(n < 300 for n in taken.values()), flush=True)


# --- the model -------------------------------------------------------------------------------------------


def network(encoder: Path, classes: list[str]):
    import torch
    from transformers import AutoModel

    class Reader(torch.nn.Module):
        """The encoder, and one line of weights for each pronunciation of each word."""

        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(encoder, dtype=torch.float32)
            size = self.encoder.config.hidden_size
            self.mix = torch.nn.Sequential(torch.nn.Linear(2 * size, size), torch.nn.GELU(), torch.nn.LayerNorm(size), torch.nn.Dropout(0.1))
            self.out = torch.nn.Linear(size, len(classes))

        def forward(self, ids, mask, row, first, last):
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            return self.out(self.mix(torch.cat((hidden[row, first], hidden[row, last]), -1).float()))

    return Reader()


class Batches:
    def __init__(self, encoder: Path, classes: list[str]):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(encoder)
        self.classes = {name: n for n, name in enumerate(classes)}

    def lines(self, q: dict) -> dict[str, int]:
        """The class of each pronunciation of a question."""
        if q["word"] in LIKE and len(q["options"]) == 2:
            word, *like = LIKE[q["word"]]
            return {ipa: self.classes[f"{word} {name}"] for ipa, name in zip(q["options"], like, strict=True)}
        return {ipa: self.classes[name] for ipa in q["options"] if (name := f"{q['word']} {ipa}") in self.classes}

    def prepare(self, rows: list[dict]) -> list[dict]:
        out = []
        for at in range(0, len(rows), 10_000):
            part = rows[at : at + 10_000]
            coded = self.tokenizer([row["text"] for row in part], return_offsets_mapping=True)
            for row, ids, spans in zip(part, coded["input_ids"], coded["offset_mapping"], strict=True):
                asked = []
                for q in row["questions"]:
                    inside = [n for n, (a, b) in enumerate(spans) if a < q["end"] and b > q["start"] and b > a]
                    can = self.lines(q)
                    if inside and can:
                        asked.append((inside[0], inside[-1], list(can.values()), list(can), q))
                if asked:
                    out.append({"ids": ids, "asked": asked, "row": row})
        return out

    def groups(self, items: list[dict], budget: int, rng: random.Random | None) -> list[list[dict]]:
        order = sorted(items, key=lambda item: len(item["ids"]) * (rng.uniform(0.9, 1.1) if rng else 1))
        out, start = [], 0
        for n, item in enumerate(order):
            if n > start and ((n - start + 1) * len(item["ids"]) > budget or n - start == ROWS):
                out.append(order[start:n])
                start = n
        out.append(order[start:])
        if rng:
            rng.shuffle(out)
        return out

    def tensors(self, group: list[dict], device):
        import torch

        size = max(len(item["ids"]) for item in group)
        ids = torch.full((len(group), size), self.tokenizer.pad_token_id or 0)
        mask = torch.zeros((len(group), size), dtype=torch.long)
        for n, item in enumerate(group):
            ids[n, : len(item["ids"])] = torch.tensor(item["ids"])
            mask[n, : len(item["ids"])] = 1
        asked = [(n, *q) for n, item in enumerate(group) for q in item["asked"]]
        closed = torch.ones((len(asked), len(self.classes)), dtype=torch.bool)
        for n, q in enumerate(asked):
            closed[n, q[3]] = False
        row, first, last = (torch.tensor([q[k] for q in asked]) for k in range(3))
        return asked, [t.to(device) for t in (ids, mask, row, first, last, closed)]


def train(args) -> None:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(1)
    given = read(args.work / "train.jsonl")
    count = Counter(f"{q['word']} {q['answer']}" for row in given for q in row["questions"])
    can = defaultdict(set)
    for name in count:
        can[name.split(" ")[0]].add(name)
    classes = sorted(name for name in count if len(can[name.split(" ")[0]]) > 1)
    for row in given:  # each pronunciation that the word has in the labels is an option
        for q in row["questions"]:
            q["options"] = [name.split(" ")[1] for name in sorted(can[q["word"]])]
    batches = Batches(args.encoder, classes)
    items = batches.prepare(given)
    most = {word: max(count[name] for name in names) for word, names in can.items()}
    weight = torch.tensor([min(4.0, math.sqrt(most[name.split(" ")[0]] / count[name])) for name in classes], device="cuda")
    model = network(args.encoder, classes).to("cuda")
    model.encoder.get_input_embeddings().requires_grad_(False)  # over half of the weights, and each word is known already
    if args.checkpointing:
        model.encoder.gradient_checkpointing_enable()
    groups = [{"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": args.learning_rate}, {"params": [*model.mix.parameters(), *model.out.parameters()], "lr": 1e-3}]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    total = args.epochs * len(batches.groups(items, args.budget, random.Random(0)))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / 500, max(0.0, 1.02 - step / total)))
    scaler = torch.amp.GradScaler("cuda")
    print(json.dumps({"sentences": len(items), "classes": len(classes), "steps": total}), flush=True)
    step, losses, began = 0, [], time.monotonic()
    for epoch in range(args.epochs):
        for group in batches.groups(items, args.budget, random.Random(epoch)):
            asked, (ids, mask, row, first, last, closed) = batches.tensors(group, "cuda")
            goal = torch.tensor([batches.classes[f"{q[5]['word']} {q[5]['answer']}"] for q in asked], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                scores = model(ids, mask, row, first, last)
            loss = (F.cross_entropy(scores.float().masked_fill(closed, -1e9), goal, reduction="none", label_smoothing=0.0) * weight[goal]).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.detach())
            step += 1
            if step % 200 == 0:
                print(json.dumps({"step": step, "loss": round(float(torch.stack(losses).mean()), 4), "steps_per_second": round(200 / (time.monotonic() - began), 2),
                                  "memory_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}), flush=True)
                losses, began = [], time.monotonic()
        torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, "classes": classes,
                    "encoder": str(args.encoder)}, args.work / "reader.pt")


class Reader:
    def __init__(self, work: Path, device: str):
        import torch

        self.device = device
        state = torch.load(work / "reader.pt", map_location="cpu", weights_only=True)
        self.batches = Batches(Path(state["encoder"]), state["classes"])
        self.model = network(Path(state["encoder"]), state["classes"])
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state["model"].items()})
        self.model.to(device).eval()

    def answer(self, rows: list[dict], budget: int = 4_000) -> None:
        """Gives each question "best" and "chance". A question with no known pronunciation gets none."""
        import torch

        for group in self.batches.groups(items, budget, None) if (items := self.batches.prepare(rows)) else []:
            asked, (ids, mask, row, first, last, closed) = self.batches.tensors(group, self.device)
            with torch.inference_mode(), torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
                scores = self.model(ids, mask, row, first, last)
            chances = scores.float().masked_fill(closed, -1e9).softmax(-1).cpu()
            for one, (*_, numbers, can, q) in zip(chances, asked, strict=True):
                picked = one[numbers]
                q["best"], q["chance"] = can[int(picked.argmax())], round(float(picked.max()), 5)


def tested(data: Path) -> list[dict]:
    """The questions of the test of heteronyms, with the options of the test."""
    out = []
    for row in read(data / "en-GB" / "heteronyms.jsonl"):
        done = solved(row)
        wanted = {place: (word, reading, can) for word, reading, place, can in row["heteronyms"]}
        asked = []
        for q in done["questions"] if done else []:
            if q["place"] in wanted:
                word, reading, can = wanted[q["place"]]
                q.update(answer=reading, options=list(dict.fromkeys([*can, *q["options"], reading])), test=True)
            asked.append(q)
        out.append({"text": row["text"], "source": row["source"], "ipa": row["ipa"], "questions": asked, "places": len(wanted)})
    return out


def limits(rows: list[dict]) -> dict[str, float]:
    """The lowest chance of each word from which its held-out answers are right often enough. With few of them, that of all words."""
    given = defaultdict(list)
    for row in rows:
        for q in row["questions"]:
            if q["asked"] and "best" in q:
                kind = "small" if q["word"] in SMALL else "other"
                for key in (q["word"], f"all {kind}"):
                    given[key].append((q["chance"], q["best"] == q["answer"]))
    out = {}
    for key, pairs in given.items():
        pairs.sort(reverse=True)
        right, best = 0, 1.01
        for n, (chance, good) in enumerate(pairs, 1):
            right += good
            if right / n >= PRECISION:
                best = chance
        out[key] = max(best, 0.9)
        if len(pairs) < 100:
            out[key + " few"] = len(pairs)
    return out


def measure(args) -> None:
    _dictionary.update(words.load(args.data))
    reader = Reader(args.work, args.device)
    test, dev = tested(args.data), read(args.work / "dev.jsonl")
    reader.answer(test)
    reader.answer(dev)
    chosen = limits(dev)
    result, wrong = Counter(), []
    for name, rows_ in (("test", test), ("dev", dev)):
        for row in rows_:
            for q in row["questions"]:
                kind = "small" if q["word"] in SMALL else "heteronym"
                if name == "test" and kind == "heteronym" and not q.get("test") or name == "dev" and not q["asked"] or name == "test" and kind == "small" and not q["asked"]:
                    continue
                key = f"{name} {kind}"
                good, sure = q.get("best") == q["answer"], q.get("chance", 0) >= chosen.get(q["word"], chosen[f"all {'small' if kind == 'small' else 'other'}"])
                result.update({key: 1, f"{key}: right": good, f"{key}: sure": sure, f"{key}: sure and right": sure and good})
                if not good and name == "test":
                    wrong.append({"text": row["text"], "word": q["word"], "place": q["place"], "label": q["answer"], "best": q.get("best"), "chance": q.get("chance")})
        if name == "test":
            result["test places of the file"] = sum(row["places"] for row in rows_)
    (args.work / "limits.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1))
    write(args.work / "wrong.jsonl", wrong)
    write(args.work / "test.jsonl", test)
    write(args.work / "dev-answers.jsonl", dev)
    print(json.dumps(result, indent=1))


def relabel(args) -> None:
    """Gives the words of LIKE, and "conserve", their label again. A training row where the encoder is not sure goes out."""
    dictionary, reader = words.load(args.data), Reader(args.work, args.device)
    find = re.compile(rf"\b(?:{'|'.join([*LIKE, 'conserve'])})\b", re.IGNORECASE)
    for name in ("train", *TESTS):
        path = args.data / "en-GB" / f"{name}.jsonl"
        given, asked = read(path), []
        for n, row in enumerate(given):
            if not find.search(row["text"]) or " " not in row["text"]:
                continue
            at = [m.start() for m in find.finditer(row["text"])]
            found = label(row["text"], dictionary)
            start, chosen = 0, []
            for k, token in enumerate(found.tokens):
                if start in at:
                    can = [ipa for kind, m, given_ in found.reasons if m == k for ipa in given_] or [(token.ipa or "").strip()]
                    chosen.append({"n": k, "start": start, "end": start + len(token.text), "word": token.text.lower(), "options": can})
                start += len(token.text)
            asked.append({"row": n, "text": row["text"], "questions": chosen, "places": places(found, chosen)})
        reader.answer([row for row in asked if any(len(q["options"]) > 1 for q in row["questions"])])
        out, counts = set(), Counter()
        for one in asked:
            row, (where, size) = given[one["row"]], one["places"]
            ipa = parts(row["ipa"])
            for q in one["questions"]:
                best = q["options"][0] if len(q["options"]) == 1 else q.get("best")  # no pronunciation: "BOWS"
                if 2 * size - 1 != len(ipa) or not best or q.get("chance", 1) < LIKE_CHANCE:
                    counts["not sure"] += 1
                    out.add(one["row"])
                    continue
                old = "".join(c for c in ipa[2 * where[q["n"]]] if c in SOUNDS)
                counts["changed" if old != best else "same"] += 1
                if old != best and name != "train":
                    print(name, q["word"], old, best, q.get("chance"), row["text"])
                ipa[2 * where[q["n"]]] = ipa[2 * where[q["n"]]].replace(old, best)
            if one["row"] not in out:
                row["ipa"] = "".join(ipa)
        write(args.out / "en-GB" / f"{name}.jsonl", [row for n, row in enumerate(given) if name != "train" or n not in out])
        print(name, dict(counts), flush=True)


def correct(args) -> None:
    """Changes the label of a heteronym in the training set where the encoder is sure of another pronunciation, although it
    learned from this label. The words of LIKE and ONLY and the small words stay."""
    _dictionary.update(words.load(args.data))
    path = args.data / "en-GB" / "train.jsonl"
    given = read(path)
    with multiprocessing.get_context("fork").Pool(10) as pool:
        found = [(n, row) for n, row in enumerate(pool.imap(solved, given, 2_000)) if row and " " in row["text"]]
    for _, row in found:
        row["questions"] = [q for q in row["questions"] if q["word"] not in SMALL and q["word"] not in LIKE and q["word"] not in ONLY]
    found = [(n, row) for n, row in found if row["questions"]]
    Reader(args.work, args.device).answer([row for _, row in found])
    changed = []
    for n, row in found:
        ipa = parts(given[n]["ipa"])
        for q in row["questions"]:
            if q.get("chance", 0) >= LIKE_CHANCE and q["best"] != q["answer"]:
                changed.append({"word": q["word"], "old": q["answer"], "new": q["best"], "chance": q["chance"], "text": row["text"]})
                ipa[2 * q["place"]] = ipa[2 * q["place"]].replace(q["answer"], q["best"])
        given[n]["ipa"] = "".join(ipa)
    write(args.out / "en-GB" / "train.jsonl", given)
    write(args.work / "changed.jsonl", changed)
    print(json.dumps({"rows with a heteronym": len(found), "changed": len(changed), "words": Counter(c["word"] for c in changed).most_common(40)}))


def new_rows(args) -> None:
    """The new sentences where each open question has an answer that is sure, with the rare pronunciations first. A common
    pronunciation of a word gets at most MORE times the sentences of its rarest one."""
    dictionary = words.load(args.data)
    chosen = json.loads((args.work / "limits.json").read_text())
    reader, given = Reader(args.work, args.device), read(args.work / "texts.jsonl")
    reader.answer(given)
    sure, counts = [], Counter()
    for row in given:
        asked = row["questions"]
        good = all("best" in q and ONLY.get(q["word"], q["best"]) == q["best"] and q["chance"] >= chosen.get(q["word"], chosen["all small" if q["word"] in SMALL else "all other"]) for q in asked)
        counts["sure" if good else "not sure"] += 1
        if good:
            sure.append((row, {(q["word"], q["best"]) for q in asked if q["word"] not in SMALL}))
    there = Counter(key for _, keys in sure for key in keys)
    old = Counter((q["word"], q["answer"]) for row in read(args.work / "train.jsonl") for q in row["questions"])
    least = defaultdict(lambda: EACH)
    for word, ipa in there.keys() | old.keys():
        least[word] = min(least[word], there[word, ipa] + old[word, ipa])
    limit = {key: min(NEW, MORE * max(100, least[key[0]])) for key in there}
    taken, out = Counter(), []
    for row, keys in sorted(sure, key=lambda pair: (min(there[key] for key in pair[1]), hashlib.sha256(pair[0]["text"].encode()).digest())):
        if any(taken[key] < limit[key] for key in keys):
            taken.update(keys)
            found = label(row["text"], dictionary)
            settled = found.settle({q["n"]: q["best"] for q in row["questions"]})
            out.append({"text": row["text"], "ipa": settled.ipa, "source": f"reader-{row['source']}"})
    write(args.out, out)
    print(json.dumps({**counts, "rows": len(out), "from": Counter(row["source"] for row in out), "pronunciations": len(taken),
                      "with 100 or more": sum(n >= 100 for n in taken.values())}, indent=1))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("rows", "train", "measure", "relabel", "correct", "texts", "label"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--open", type=Path, help="the folder with the files of OPEN_TEXTS")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--device", default="cuda", help="where the encoder answers")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--budget", type=int, default=2_400, help="the tokens of a batch, with the padding")
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--checkpointing", action="store_true")
    args = parser.parse_args(argv)
    {"rows": rows, "train": train, "measure": measure, "relabel": relabel, "correct": correct,
     "texts": texts, "label": new_rows}[args.step](args)


if __name__ == "__main__":
    main()
