"""LLM labels for the sentences that the dictionary does not decide (`unsure.jsonl` of aula_voice.g2p.data).

    .venv/bin/python scripts/g2p_label.py plan   --data <data>/g2p
    .venv/bin/python scripts/g2p_label.py ask    --data <data>/g2p --url http://127.0.0.1:8080/v1 --model <name>
    .venv/bin/python scripts/g2p_label.py accept --data <data>/g2p

The LLM never writes the phonemes of a sentence. It answers one small question for each uncertain word:

- `choice`: which of the known pronunciations a word has here ("read", or a stressed "that"). The answer is a letter.
- `written`: the words that a number or an abbreviation is read as ("3.5 GB"). The dictionary then gives the
  phonemes, and an answer with a word that it does not know is refused.
- `word`: the phonemes of a word that the dictionary does not have, once for each word. These never go to the
  training set by themselves: they go to `review-words.tsv`.

One question in `CONTROL_EVERY` has an answer that is already certain. `accept` compares it with the LLM. A kind of
question (one word, or all numbers) with too many wrong controls is refused, and every disagreement is in
`review.jsonl`. `plan` writes `batches.jsonl`, `ask` adds to `answers.jsonl` and goes on after a stop, `accept` writes
`labelled.jsonl`, which the next `python -m aula_voice.g2p.data` puts in the training set.

`ask` talks to a chat-completions server, for example llama.cpp's `llama-server` on this machine.
"""

import argparse
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from aula_voice.g2p import words
from aula_voice.g2p.sentences import label
from aula_voice.g2p.symbols import SOUNDS, normalize_ipa

BATCH = 20
CONTROL_EVERY = 10
CONTROL_ACCURACY = 0.97
FEW_CONTROLS = 10
FEW = "words with few controls"
# Enough examples of each question. More of the same word teaches little.
PER_WORD = 300
PER_STRESS = 3_000
WRITTEN = 15_000
UNKNOWN_WORD_COUNT = 20

SYSTEM = {
    "choice": "You mark how a word is spoken by a careful British narrator. Each line has a number, a sentence with one "
              "word in [brackets], and the choices. Answer with one line for each number: the number, a space, and the "
              "letter. Write nothing else.",
    "written": "You write out text as a British narrator reads it aloud. Each line has a number and a sentence with one "
               "part in [brackets]. Answer with one line for each number: the number, a space, and only that part in "
               "plain English words, with no digits, symbols or abbreviations. Letters that are read by name are single "
               "capital letters with spaces (\"C P U\"). Write nothing else.",
    "word": "You give British (Received Pronunciation) phonemes in IPA. Each line has a number and a word. Answer with "
            f"one line for each number: the number, a space, and the phonemes, only with these symbols: {SOUNDS} . "
            "The stress mark is directly before the stressed vowel. Write nothing else.",
}


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def marked(text: str, dictionary: dict, position: int) -> str:
    return "".join(f"[{t.text}]" if n == position else t.text for n, t in enumerate(label(text, dictionary).tokens))


def meaning(word: str, ipa: str, dictionary: dict) -> str:
    entry = dictionary.get(word) or dictionary.get(word.lower())
    for reading in entry["readings"] if entry else []:
        if reading["ipa"] == ipa and reading["gloss"]:
            return f"{ipa} ({'/'.join(reading['pos'])}: {reading['gloss'][:60]})"
    return f"{ipa} ({'stressed' if 'ˈ' in ipa else 'not stressed'})"


def questions(rows: list[dict], dictionary: dict, rng: random.Random) -> list[dict]:
    """The questions of the sentences, with a limit for each word."""
    out, taken = [], Counter()
    for row in rows:
        kinds = {kind for kind, *_ in row["reasons"]}
        if "word" in kinds:
            continue
        tokens = label(row["text"], dictionary).tokens
        if not all(re.search(r"\w", tokens[n].text) for _, n, _ in row["reasons"]):
            continue  # a mark that is not a word, for example the ' of "the bands' tours"
        keys = [("written" if kind == "spoken" else tokens[n].text.lower()) for kind, n, _ in row["reasons"]]
        limits = [WRITTEN if key == "written" else PER_STRESS if kind == "stress" else PER_WORD
                  for key, (kind, *_) in zip(keys, row["reasons"], strict=True)]
        if any(taken[key] >= limit for key, limit in zip(keys, limits, strict=True)):
            continue
        taken.update(keys)
        for key, (kind, n, options) in zip(keys, row["reasons"], strict=True):
            options = list(dict.fromkeys(options))
            rng.shuffle(options)  # the letter must not give the answer away
            out.append({"kind": "written" if kind == "spoken" else "choice", "key": key, "text": row["text"],
                        "position": n, "options": options})
    return out


def controls(rows: list[dict], wanted: Counter, dictionary: dict, rng: random.Random) -> list[dict]:
    """Questions with a certain answer: a word of `wanted` in a sentence of the training set, or a number there."""
    out, left = [], Counter({key: n // CONTROL_EVERY + 1 for key, n in wanted.items()})
    options = defaultdict(set)
    found = []
    for row in rows:
        if row["source"] == "digits":
            if left["written"] > 0 and len(reasons := label(row["text"], dictionary).reasons) == 1:
                left["written"] -= 1
                out.append({"kind": "written", "key": "written", "text": row["text"], "position": reasons[0][1],
                            "certain": row["ipa"]})
            continue
        if row["source"] == "word":
            continue
        certain = label(row["text"], dictionary)
        for n, token in enumerate(certain.tokens):
            key = token.text.lower()
            if key in left and token.kind == "word" and token.ipa:
                options[key].add(token.ipa)
                if left[key] > 0:
                    left[key] -= 1
                    found.append((key, row["text"], n, token.ipa))
    for key, text, n, ipa in found:
        entry = dictionary.get(key)
        choices = sorted(options[key] | {r["ipa"] for r in (entry["readings"] if entry else []) if len(entry["readings"]) > 1})
        if len(choices) > 1:
            rng.shuffle(choices)
            out.append({"kind": "choice", "key": key, "text": text, "position": n, "options": choices, "certain": ipa})
    return out


def shown(question: dict, dictionary: dict) -> str:
    """The line of a question in the prompt, without its number."""
    if question["kind"] == "word":
        return question["key"]
    text = marked(question["text"], dictionary, question["position"])
    if question["kind"] == "written":
        return text
    word = label(question["text"], dictionary).tokens[question["position"]].text
    return text + " | " + "; ".join(f"{chr(65 + n)} = {meaning(word, ipa, dictionary)}"
                                    for n, ipa in enumerate(question["options"]))


def plan(folder: Path, dictionary: dict) -> None:
    rng = random.Random(189)
    unsure = read(folder / "unsure.jsonl")
    counts = Counter("+".join(sorted({kind for kind, *_ in row["reasons"]})) for row in unsure)
    rng.shuffle(unsure)
    unsure.sort(key=lambda row: row["source"] not in ("aula-style", "libritts-r"))
    asked = questions(unsure, dictionary, rng)
    asked += controls(read(folder / "train.jsonl"), Counter(q["key"] for q in asked), dictionary, rng)
    unknown = Counter()
    for row in unsure:
        tokens = label(row["text"], dictionary).tokens
        unknown.update(re.sub("'s$", "", tokens[n].text) for kind, n, _ in row["reasons"] if kind == "word")
    new = [word for word, n in unknown.items() if n >= UNKNOWN_WORD_COUNT and word.isalpha() and len(word) > 2]
    asked += [{"kind": "word", "key": word} for word in new]
    known = sorted(w for w, e in dictionary.items() if e["sure"] and len(e["readings"]) == 1 and not e["derived"] and w.isalpha())
    asked += [{"kind": "word", "key": word, "certain": dictionary[word]["readings"][0]["ipa"]}
              for word in rng.sample(known, len(new) // CONTROL_EVERY)]
    rng.shuffle(asked)
    batches = []
    for kind in SYSTEM:
        part = [q for q in asked if q["kind"] == kind]
        batches += [{"id": f"{kind}-{at // BATCH:05d}", "kind": kind, "questions": part[at : at + BATCH]}
                    for at in range(0, len(part), BATCH)]
    for batch in batches:
        batch["prompt"] = "\n".join(f"{n}. {shown(q, dictionary)}" for n, q in enumerate(batch["questions"], 1))
    (folder / "label").mkdir(exist_ok=True)
    write(folder / "label" / "batches.jsonl", batches)
    sentences = {q["text"] for q in asked if "text" in q and "certain" not in q}
    prompts = sum(len(b["prompt"]) + len(SYSTEM[b["kind"]]) for b in batches)
    print(json.dumps({"sentences that are not certain": dict(counts.most_common()), "sentences to ask about": len(sentences),
                      "questions": dict(Counter(q["kind"] for q in asked)),
                      "controls": dict(Counter(q["kind"] for q in asked if "certain" in q)),
                      "batches": len(batches), "prompt characters": prompts}, indent=1))


def parse(answer: str, size: int) -> dict[int, str]:
    """The answer of each number. A line in another form, a repeated number or an unknown number is dropped."""
    out, twice = {}, set()
    for line in answer.splitlines():
        match = re.fullmatch(r"\s*(\d+)[.):]?\s+(.+?)\s*", line)
        if match and 1 <= (n := int(match.group(1))) <= size:
            twice |= {n} & out.keys()
            out[n] = match.group(2)
    return {n: text for n, text in out.items() if n not in twice}


def ask(folder: Path, url: str, model: str) -> None:
    path = folder / "label" / "answers.jsonl"
    done = {row["id"] for row in read(path)}
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("G2P_LLM_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    with path.open("a", encoding="utf-8") as stream:
        for batch in read(folder / "label" / "batches.jsonl"):
            if batch["id"] in done:
                continue
            body = {"model": model, "temperature": 0, "max_tokens": 40 * BATCH,
                    "chat_template_kwargs": {"enable_thinking": False},  # llama-server: the answers are one letter
                    "messages": [{"role": "system", "content": SYSTEM[batch["kind"]]},
                                 {"role": "user", "content": batch["prompt"]}]}
            request = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", json.dumps(body).encode(), headers)
            with urllib.request.urlopen(request, timeout=600) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
            stream.write(json.dumps({"id": batch["id"], "model": model, "answer": answer}, ensure_ascii=False) + "\n")
            stream.flush()


def read_answer(question: dict, answer: str, dictionary: dict) -> str | None:
    """The phonemes that an answer gives, or None when it is not valid."""
    if question["kind"] == "choice":
        place = ord(answer) - 65 if re.fullmatch("[A-Z]", answer) else -1
        return question["options"][place] if 0 <= place < len(question["options"]) else None
    if question["kind"] == "word":
        return normalize_ipa(f"/{answer.strip('/')}/")
    if re.search(r"\d", answer):
        return None
    written = label(answer, dictionary)
    return written.ipa if all(t.kind in ("word", "space", "hyphen") for t in written.tokens) else None


def accept(folder: Path, dictionary: dict) -> None:
    answers = {row["id"]: row["answer"] for row in read(folder / "label" / "answers.jsonl")}
    given, review, right, total = [], [], Counter(), Counter()
    for batch in read(folder / "label" / "batches.jsonl"):
        if batch["id"] not in answers:
            continue
        lines = parse(answers[batch["id"]], len(batch["questions"]))
        for n, question in enumerate(batch["questions"], 1):
            ipa = read_answer(question, lines[n], dictionary) if n in lines else None
            given.append((question, ipa))
            if "certain" in question:
                if ipa and question["kind"] == "written":  # its certain answer is the whole sentence
                    agrees = label(question["text"], dictionary).settle({question["position"]: ipa}).ipa == question["certain"]
                else:
                    agrees = ipa == question["certain"]
                key = question["key"] if question["kind"] == "choice" else question["kind"]
                total[key] += 1
                right[key] += agrees
            if ipa is None or "certain" in question and not agrees:
                review.append({**question, "answer": lines.get(n), "phonemes": ipa})
    few = [key for key in total if total[key] < FEW_CONTROLS]  # these words have one result together
    total[FEW], right[FEW] = sum(total[key] for key in few), sum(right[key] for key in few)

    def good(key: str) -> bool:
        key = key if total[key] >= FEW_CONTROLS else FEW
        return total[key] > 0 and right[key] / total[key] >= CONTROL_ACCURACY

    by_text = defaultdict(dict)
    refused = Counter()
    new_words = []
    for question, ipa in given:
        if question["kind"] == "word":
            new_words.append((question["key"], ipa or "", question.get("certain", "")))
        elif "certain" not in question:
            if not good(question["key"]):
                refused[question["key"]] += 1
                ipa = None
            by_text[question["text"]][question["position"]] = ipa
    labelled = []
    for text, found in by_text.items():
        sentence = label(text, dictionary)
        if all(found.get(n) for _, n, _ in sentence.reasons):
            labelled.append({"text": text, "ipa": sentence.settle(found).ipa})
    write(folder / "label" / "labelled.jsonl", labelled)
    write(folder / "label" / "review.jsonl", review)
    (folder / "label" / "review-words.tsv").write_text(
        "word\tLLM\tdictionary\n" + "".join("\t".join(row) + "\n" for row in sorted(new_words)), encoding="utf-8")
    print(json.dumps({"labelled": len(labelled), "to review": len(review), "words to review": len(new_words),
                      "controls right": {key: f"{right[key]}/{total[key]}" for key in sorted(total)},
                      "refused, controls not good": dict(refused)}, indent=1, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("plan", "ask", "accept"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--url")
    parser.add_argument("--model")
    args = parser.parse_args(argv)
    folder = args.data / "en-GB"
    if args.step == "ask":
        if not (args.url and args.model):
            sys.exit("ask needs --url and --model")
        ask(folder, args.url, args.model)
    else:
        {"plan": plan, "accept": accept}[args.step](folder, words.load(args.data))


if __name__ == "__main__":
    main()
