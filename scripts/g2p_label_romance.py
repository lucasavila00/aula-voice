"""Claude labels for the Portuguese and Spanish G2P: the questions that the spelling, the word list and the rules leave open.

    P=".venv/bin/python scripts/g2p_label_romance.py --language pt-BR --data <data folder>"
    $P plan   --group G     # the requests of a group and their cost, with no cost
    $P ask    --group G     # send them, wait, and keep the answers
    $P accept               # check the answers, write `labelled.jsonl`

It sends and keeps requests as scripts/g2p_label.py does. The model never writes phonemes. The groups:

| Group | Question |
| --- | --- |
| `pilot` | a few questions of each type, most of them with a known answer |
| `reading` | Which pronunciation has "jogo" in this sentence? |
| `write` | Write sentences where "colher" is the spoon |
| `check` | The `reading` question for each written sentence, with no sign of the wanted answer |
| `frame` | Write technical sentences with slots (romance/frames.py) |

Questions with a known answer (controls) are among the others. A word with less than 97% of right controls gives no labels.
"""

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from aula_voice.g2p.choice import WORD
from aula_voice.g2p.romance.data import read_rows, write_rows
from aula_voice.g2p.romance.sentences import Language, clean, label, load, settle

_spec = importlib.util.spec_from_file_location("g2p_label", Path(__file__).with_name("g2p_label.py"))
api = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(api)

LIMIT_USD = {"pt-BR": 60, "es-419": 30}
OWN = "aula-style"  # our own texts are never sent
CONTROLS = 60  # sentences with a known answer for each word
WRITTEN = 300  # sentences for each pronunciation of a word
FRAMES = 40  # sentences for each topic and style
NAMES = {"pt-BR": "Brazilian Portuguese", "es-419": "Latin American Spanish"}

SYSTEMS = {
    "reading": "You decide which pronunciation a word of {name} has. You get the word, its pronunciations with a letter, their part of speech and "
               "meaning, and sentences with the word in [brackets]. Answer with one line for each sentence: its number, a space, and the letter. Write X when "
               "the sentence does not show which one is right, or when none is right. Write nothing else.",
    "write": "You write natural sentences in {name} to teach the pronunciation of words with more than one. Each sentence has the word one time, in exactly "
             "the given form, and the other words make the meaning clear. Make them as different as you can: 4 to 22 words, statements and questions, everyday "
             "talk, stories, news, science and technology, the word at the start, in the middle and at the end, different grammar and different words next to it. "
             "No digits, no abbreviations and few names. Write one sentence on each line, with no number and no other text. If the word is not used in this way "
             "today, write only X.",
    "frame": "You write natural sentences in {name} for the voice of technical videos, as a developer from {place} says them, with the usual English words of "
             "the field. Each sentence is a frame: it has one to three slots in braces, and a program fills them. The slots: {{tool}} (a program, a language or a library), "
             "{{file}} (a file name), {{site}} (a web address), {{version}} (a version number, such as 2.15.0), {{decimal}} (a number with a decimal comma), {{count}} (a whole "
             "number; put a noun directly after it), {{size}} (such as 12 KB), {{rate}} (such as 44,1 kHz), {{duration}} (such as 20 ms), {{letters}} (an abbreviation that is read "
             "letter by letter, such as CDN), {{percent}} (such as 12,5%), {{money}} (an amount with its sign), {{time}} (such as 14:30), {{date}} (such as 5 de março), "
             "{{year}}. A slot is one whole item: put no letter, sign or other digit on it. Each sentence must be right with each value that can stand in its "
             "slot, so avoid an article whose gender depends on the value. Use no other digits, abbreviations or file names. Make the sentences as different as you can: "
             "4 to 22 words, the slot at the start, in the middle and at the end, statements, commands and questions. Write one frame on each line, with no "
             "number and no other text.",
}
TOPICS = ["files and folders", "web addresses", "versions and updates", "measurements and results", "sizes and memory", "sound and pictures", "speed and time",
          "tools and languages", "packages and builds", "abbreviations of computing", "bugs and fixes", "servers and networks", "a lesson for beginners", "tests and checks",
          "a talk between two engineers", "video production", "machine learning", "data, tables and percentages", "money, prices and plans", "dates, times and schedules",
          "history of computing", "git, commits and reviews", "databases and queries", "browsers and web pages", "security and passwords"]


def system(code: str) -> dict[str, str]:
    return {kind: text.format(name=NAMES[code], place="Brazil" if code == "pt-BR" else "Mexico") for kind, text in SYSTEMS.items()}


def said(text: str, language: Language):
    """The label of a sentence, with its numbers in words, or None."""
    spoken = language.read(text)
    return None if spoken is None else label(spoken, language)


def marked(found, n: int) -> str:
    return "".join(f"[{t.text}]" if k == n else t.text for k, t in enumerate(found.tokens))


def asked_words(language: Language) -> list[str]:
    """The words with more than one pronunciation, without the small words, which the rules decide."""
    return sorted(w for w, e in language.words.items() if len(e["readings"]) > 1 and w not in language.module.WEAK and w not in language.module.HALF)


def questions(rows: list[dict], language: Language) -> list[dict]:
    """The `reading` questions of the sentences whose only open words have more than one pronunciation."""
    out = []
    for row in rows:
        if row["source"] == OWN or {kind for kind, *_ in row["reasons"]} != {"reading"}:
            continue
        found = said(row["text"], language)
        if found is None or any(kind != "reading" for kind, *_ in found.reasons):
            continue
        out += [{"text": row["text"], "source": row["source"], "marked": marked(found, n), "n": n, "word": found.tokens[n].text.lower()} for _, n, _ in found.reasons]
    return out


def controls(folder: Path, language: Language, rng: random.Random) -> dict[str, list[dict]]:
    """Sentences where the rules decide the pronunciation, for each word with more than one."""
    several = set(asked_words(language))
    rows = [row for row in read_rows(folder / "train.jsonl") if row["source"] in ("tatoeba", "common-voice")
            and any(w.lower() in several for w in WORD.findall(row["text"]))]
    rng.shuffle(rows)
    out = defaultdict(list)
    for row in rows:
        words = {w.lower() for w in WORD.findall(row["text"])} & several
        if all(len(out[w]) >= CONTROLS for w in words) or not (found := said(row["text"], language)) or found.ipa is None:
            continue
        for n, token in enumerate(found.tokens):
            word = token.text.lower()
            if word in several and len(out[word]) < CONTROLS:
                options = [r["ipa"] for r in language.words[word]["readings"]]
                sure = next((o for o in options if language.module.join(o, "a") == language.module.join(token.ipa, "a")), None)
                if sure:
                    out[word].append({"text": row["text"], "marked": marked(found, n), "n": n, "word": word, "certain": sure})
    return out


def reading_requests(group: str, asked: list[dict], language: Language, rng: random.Random) -> list[dict]:
    by_word = defaultdict(list)
    for question in asked:
        by_word[question["word"]].append(question)
    out = []
    for word, items in sorted(by_word.items()):
        rng.shuffle(items)
        for at in range(0, len(items), api.BATCH):
            part, options = items[at : at + api.BATCH], list(language.words[word]["readings"])
            rng.shuffle(options)
            head = [f"Word: {word}"] + [f"{chr(65 + n)} = {r['ipa']} — {'/'.join(r['pos'])}: {r['gloss'][:140]}" for n, r in enumerate(options)]
            lines = [f"{n}. {q['marked']}" for n, q in enumerate(part, 1)]
            out.append({"id": f"{group}-{len(out):06d}", "type": "reading", "key": word, "options": [o["ipa"] for o in options], "prompt": "\n".join(head + lines),
                        "questions": part})
    return out


def write_requests(group: str, wanted: list[tuple[str, dict, int]], language: Language) -> list[dict]:
    out = []
    for word, reading, count in wanted:
        others = "; ".join(f"{'/'.join(r['pos'])}: {r['gloss'][:140]}" for r in language.words[word]["readings"] if r is not reading)
        for n in range(-(-count // api.BATCH)):
            text = (f"Word: {word}\nWanted: {'/'.join(reading['pos'])}: {reading['gloss'][:140]}\nNot wanted: {others}\n"
                    f"Style of most sentences: {api.STYLES[(n * 7 + len(out)) % len(api.STYLES)]}.\nWrite {api.BATCH} sentences.")
            out.append({"id": f"{group}-{len(out):06d}", "type": "write", "key": word, "options": [reading["ipa"]], "prompt": text, "questions": []})
    return out


def frame_requests(group: str, topics: list[str], times: int) -> list[dict]:
    pairs = [(topic, n) for n in range(times) for topic in topics]
    return [{"id": f"{group}-{k:06d}", "type": "frame", "key": topic, "options": [], "questions": [],
             "prompt": f"Topic: {topic}.\nStyle: {api.STYLES[(k * 11 + n) % len(api.STYLES)]}.\nWrite {FRAMES} frames."} for k, (topic, n) in enumerate(pairs)]


def written(folder: Path, language: Language) -> list[dict]:
    """The written sentences that have their word one time and no other open word."""
    out, seen = [], set()
    known = {r["id"]: r for r in read_rows(folder / "label" / "write.requests.jsonl")}
    for answer in read_rows(folder / "label" / "write.answers.jsonl"):
        request = known[answer["id"]]
        for line in answer["answer"].splitlines():
            text = clean(line)
            if len(text) < 8 or text in seen or [w.lower() for w in WORD.findall(text)].count(request["key"]) != 1:
                continue
            seen.add(text)
            found = said(text, language)
            places = [n for n, t in enumerate(found.tokens) if t.text.lower() == request["key"]] if found else []
            if len(places) == 1 and all(kind == "reading" and n == places[0] for kind, n, _ in found.reasons):
                out.append({"text": text, "source": "llm-write", "marked": marked(found, places[0]), "n": places[0], "word": request["key"], "wanted": request["options"][0]})
    return out


def common(language: Language) -> list[tuple[str, dict, int]]:
    """(word, pronunciation, sentences) for the words of `texts/g2p/readings_<language>.tsv`."""
    return [(w, reading, WRITTEN) for w in asked_words(language) if language.words[w].get("hand") for reading in language.words[w]["readings"]]


def plan(data: Path, code: str, group: str) -> None:
    folder, language, rng = data / code, load(data, code), random.Random(group)
    out = folder / "label"
    out.mkdir(exist_ok=True)
    if any(row["group"] == group for row in read_rows(out / "batches.jsonl")):
        sys.exit(f"{group} is sent already: it does not change")
    if group == "pilot":
        requests = frame_requests("pilot-frame", rng.sample(TOPICS, 2), 1)
        if code == "pt-BR":
            known = [q for items in controls(folder, language, rng).values() for q in items[:8]]
            asked = questions(read_rows(folder / "unsure.jsonl"), language)
            wanted = [w for w in common(language) if w[0] in ("colher", "sede", "molho", "corte")]
            requests += reading_requests("pilot-reading", rng.sample(asked, 150) + known, language, rng)
            requests += write_requests("pilot-write", [(w, r, 25) for w, r, _ in wanted], language)
    elif group == "reading":
        known = [q for items in controls(folder, language, rng).values() for q in items]
        requests = reading_requests(group, questions(read_rows(folder / "unsure.jsonl"), language) + known, language, rng)
    elif group == "write":
        requests = write_requests(group, common(language), language)
    elif group == "check":
        known = [q for items in controls(folder, language, rng).values() for q in items[:10]]
        requests = reading_requests(group, written(folder, language) + known, language, rng)
    elif group == "frame":
        requests = frame_requests(group, TOPICS, 6)
    else:
        sys.exit(f"no group {group!r}")
    write_rows(out / f"{group}.requests.jsonl", requests)
    count = sum(len(r["questions"]) for r in requests)
    print(json.dumps({"group": group, "requests": Counter(r["type"] for r in requests), "questions": count,
                      "with a known answer": sum("certain" in q for r in requests for q in r["questions"]),
                      "usd": round(api.estimate(out, requests, system(code)), 2), "spent": round(api.spent(out), 2)}))


def chosen(request: dict, question: dict, answer: str | None) -> str | None:
    place = ord(answer) - 65 if answer and re.fullmatch("[A-W]", answer) else -1
    return request["options"][place] if 0 <= place < len(request["options"]) else None


def accept(data: Path, code: str) -> None:
    folder, language = data / code, load(data, code)
    out = folder / "label"
    right, total, answers, review = Counter(), Counter(), {}, []
    for group in ("pilot", "reading", "check"):
        for request, question, answer in api.answered(out, group):
            if request["type"] != "reading":
                continue
            given = chosen(request, question, answer)
            if "certain" in question:
                for name in ("all", request["key"]):
                    total[name] += given is not None
                    right[name] += given == question["certain"]
                if given and given != question["certain"]:
                    review.append({"text": question["marked"], "rules": question["certain"], "claude": given})
            elif given and question.get("wanted", given) == given:
                answers.setdefault(question["text"], {"source": question["source"], "places": {}})["places"][question["n"]] = given

    def good(name: str) -> bool:
        return total[name] < api.FEW or right[name] / total[name] >= api.ACCURACY

    refused = sorted(name for name in total if not good(name))
    labelled = []
    for text, row in answers.items() if good("all") else ():
        found = said(text, language)
        open_places = {n for _, n, _ in found.reasons} | row["places"].keys()
        words = {n: found.tokens[n].text.lower() for n in open_places}
        if open_places != row["places"].keys() or any(w in refused for w in words.values()):
            continue
        found.reasons = [("reading", n, []) for n in sorted(open_places)]
        ipa = settle(found, dict(row["places"]), language.module).ipa
        sounds = [n for n, t in enumerate(found.tokens) if t.kind in ("word", "name", "spelled")]
        parts = [p for p in ipa.split() if re.search(r"\w", p)]
        if len(parts) != len(sounds):
            continue
        heteronyms = [[w, found.tokens[n].ipa, _place(ipa, sounds.index(n)),
                       list(dict.fromkeys(f for r in language.words[w]["readings"] for f in (r["ipa"], language.module.join(r["ipa"], "a"))))]
                      for n, w in sorted(words.items())]
        labelled.append({"text": text, "ipa": ipa, "source": "claude" if row["source"] != "llm-write" else "llm-write", "heteronyms": heteronyms})
    write_rows(out / "labelled.jsonl", labelled)
    write_rows(out / "review.jsonl", review)
    readings = Counter((w, ipa) for row in labelled for w, ipa, *_ in row["heteronyms"])
    print(json.dumps({"labelled": Counter(row["source"] for row in labelled), "readings": len(readings),
                      "controls": {k: f"{right[k]}/{total[k]} = {right[k] / max(1, total[k]):.3f}" for k in ("all", *refused) if total[k]},
                      "refused": refused, "usd": round(api.spent(out), 2)}, indent=1, ensure_ascii=False))


def _place(ipa: str, word: int) -> int:
    """The place among the parts of `ipa` between spaces of the word with this number: a mark alone ("—") is a part too."""
    return [n for n, part in enumerate(ipa.split()) if re.search(r"\w", part)][word]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("plan", "ask", "accept"))
    parser.add_argument("--language", choices=NAMES, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--group")
    args = parser.parse_args(argv)
    if args.step == "accept":
        accept(args.data, args.language)
    elif not args.group:
        sys.exit(f"{args.step} needs --group")
    elif args.step == "plan":
        plan(args.data, args.language, args.group)
    else:
        api.ask(args.data / args.language, args.group, api.connect(), system=system(args.language), limit=LIMIT_USD[args.language])


if __name__ == "__main__":
    main()
