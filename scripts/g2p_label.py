"""Claude labels for the sentences that the dictionary does not decide (`unsure.jsonl` of aula_voice.g2p.data).

    P=.venv/bin/python; D=<data>/g2p
    $P scripts/g2p_label.py collect --data $D             # the open questions of each sentence, with no cost
    $P scripts/g2p_label.py plan    --data $D --group G   # the requests of a group, with no cost
    $P scripts/g2p_label.py ask     --data $D --group G   # send them, wait, and keep the answers
    $P scripts/g2p_label.py accept  --data $D             # check all answers, write `labelled.jsonl`

The model never writes phonemes for the training set. It answers small questions:

| Type | Question |
| --- | --- |
| `reading` | Which pronunciation of the dictionary has "read" here? |
| `stress` | Is "that" or "have" weak or strong here? |
| `written` | How is this sentence with numbers and abbreviations read aloud, in words? |
| `write` | Write sentences where "bass" is the fish. A blind `reading` question must then agree. |
| `invent` | Write sentences with times, dates and units, and how they are read. |
| `word` | The phonemes of a word that the dictionary does not have. |

Some questions are controls: their answer is certain already. The words at the end of a phrase (`stress final`) have no
controls: a person read a sample. A type, or a word, with too many wrong controls is
refused. A second group with the same questions in another order (`reading-2`) removes each label that is not the
same in both. The dictionary gives the phonemes of each accepted answer.

The certain sentences of each heteronym are controls too, and `wrong.jsonl` has the ones where Claude does not agree
with the rules. aula_voice.g2p.data keeps those out of the training set.

The groups are `pilot`, `written`, `invent`, `reading`, `write`, `check`, `stress`, `word`, and each one with `-2`.
The files are in `<data>/en-GB/label/`. `batches.jsonl` has each batch before and after it is sent, so a stop never
sends the same questions twice. The key is in `~/.config/aula-voice/anthropic.key`, and nothing prints it.
It needs `uv sync --locked --no-default-groups --group gpu --group dev --group label`.
"""

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from aula_voice.g2p import numbers, words
from aula_voice.g2p.inflect import add_s
from aula_voice.g2p.sentences import WEAK, Label, Token, _join, _lookup, clean, label
from aula_voice.g2p.symbols import SOUNDS, normalize_ipa

MODEL = "claude-sonnet-5-6"
KEY = Path.home() / ".config" / "aula-voice" / "anthropic.key"
USD_IN, USD_OUT = 1e-6, 5e-6  # the Batches API, for a token
LIMIT_USD = 150
BATCH = 25
CONTROLS = 0.08  # controls for each question
ACCURACY = 0.97
WEAK_READING = 1_000  # sentences for each reading of `weak.tsv`
WRITE = ("write", "write-weak")
FEW = 10  # a word with fewer controls has only the result of its type
OWN = "aula-style"  # our own texts are never sent
STRESS_LIMIT = 40_000  # sentences for each family of words with a weak form
COMMON = 20  # new sentences are written for the words with this many sentences
RARE = 200  # a reading with fewer sentences gets written ones
MANY = 600  # the same for the words of FIRST
FIRST = set("read lead tear wind live lives close bass bow row wound minute desert record content increase use house".split())
# Words where the rules give a wrong reading ("to row a boat"), from a person who read the differences.
RULES_WRONG = {"row", "bass", "minute", "allied", "batman", "macon", "conflicts"}
AGAIN = {"do", "that"}  # the weak forms that need two equal answers
FUNCTION = set("a is he his with be as do has doing does id o".split())  # no heteronyms, in spite of the dictionary
STYLES = ["news", "talk between friends", "a technical manual", "a school lesson", "a story", "an advertisement", "a history book",
          "a work email", "sport", "travel", "cooking", "health", "a science video", "money advice", "a film review", "gardening",
          "music", "a diary", "nature", "an interview", "law and police", "a children's book", "art", "engineering", "family life",
          "politics", "the sea and ships", "computers", "farming", "a letter"]

LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "ˈeɪ bˈiː sˈiː dˈiː ˈiː ˈɛf ʤˈiː ˈeɪʧ ˈaɪ ʤˈeɪ kˈeɪ ˈɛl ˈɛm ˈɛn ˈəʊ pˈiː kjˈuː ˈɑː ˈɛs tˈiː jˈuː vˈiː dˈʌbəljuː "
    "ˈɛks wˈaɪ zˈɛd").split(), strict=True))
ABBREVIATIONS = set("dr st mt vs etc ltd inc jr sr prof gen capt lt sgt rev approx dept km kg cm mm ml mg hz khz mhz ghz kb "
                    "mb gb tb ft lb lbs oz mph kw kwh ms".split())
FAMILIES = {"that": "that", "have": "have", "has": "have", "had": "have", "do": "do", "does": "do", "did": "do",
            "who": "wh", "which": "wh", "when": "wh", "where": "wh", "whose": "wh"}

VOICE = "for a careful British narrator (modern Received Pronunciation) who reads one sentence at a time"
LINES = ("Answer with one line for each sentence: its number, a space, and the letter. Write X when the sentence does not "
         "show which one is right, or when none is right. Write nothing else.")
STRESS_RULES = {
    "that": "weak: it joins a clause (\"I know that he left\", \"so big that it broke\", \"the man that I saw\"). strong: it "
            "points at something, alone or before a noun (\"that is wrong\", \"I like that car\", \"after that\"), or it means "
            "\"so\" (\"not that big\").",
    "have": "weak: it helps another verb in the perfect (\"I have often seen it\", \"Has Tom left?\"). strong: it is the main verb "
            "(\"I have blue eyes\", \"they had to go\", \"I had my hair cut\", \"does he have time\").",
    "do": "weak: it only helps another verb in a question (\"What do they want?\", \"Does Tom know?\") or comes before \"not\" "
          "with a verb after it (\"I do not know\", \"Do not go\"). strong: it is the "
          "main verb (\"I do my best\", \"they did well\"), it stands for a verb (\"he runs faster than I do\"), or it adds force "
          "to another verb (\"I do like it\").",
    "wh": "strong: it asks the question of the sentence (\"And where did you go?\"). weak: it joins a clause, also inside a "
          "question (\"Do you know where he is?\", \"Is she the one who called?\").",
    "final": "The word is at the end of a phrase. strong: it is an adverb or a part of the verb (\"come in\", \"turn it on\"), or it is "
             "\"be\", \"have\", \"do\" or a verb like \"can\" with the rest left out (\"yes, I can\", \"I know what it was\"). weak: it is a "
             "preposition whose noun is earlier in the sentence (\"what are you looking for\", \"the man I talked to\"), or a "
             "word that joins the next phrase, after a break in the sentence.",
}
WRITTEN = (
    f"You write sentences out in words, {VOICE}. Change only the numbers, symbols, units, titles and abbreviations. Keep "
    "every other word, its spelling and every other mark. Rules: \"and\" after hundred (three hundred and five). A year is "
    "read as a year (nineteen eighty-four, nineteen oh five, two thousand and five; from 2010 on twenty nineteen, twenty thirty). "
    "Put no comma inside a number (ten thousand three hundred and five). The digits after a "
    "decimal point are read one by one (three point one four), and 0 is \"zero\". \"14 July\" is \"the fourteenth of July\", "
    "\"July 14\" is \"July the fourteenth\". \"10:30\" is \"ten thirty\", "
    "\"09:00\" is \"nine o'clock\". A telephone number is read digit by digit. "
    "\"$5 million\" is \"five million dollars\". \"8 GB\" is \"eight gigabytes\". \"%\" is \"percent\". "
    "A version with two points or more, with a v, or after the word version or release is read as whole numbers "
    "(\"version 3.12\" is \"version three point twelve\", but \"Python 3.12\" is \"Python three point one two\"). "
    "Letters that are read by name are single capital letters with spaces (\"the C P U\", \"two G P Us\"); an abbreviation "
    "that people say as a word stays as it is (NASA). An abbreviation loses its full stop (\"Dr. Lee\" is \"Doctor Lee\"). Use no "
    "digits. Answer with one line for each sentence: its number, a space, and the full sentence in words. Write only X "
    "after the number when you are not sure how it is read. Write nothing else.")
SYSTEM = {
    "reading": f"You decide which pronunciation a word has, {VOICE}. You get the word, its pronunciations with a letter, and "
               f"sentences with the word in [brackets]. {LINES}",
    "stress": f"You decide if a small word is weak or strong, {VOICE}, with no special emphasis. The word is in [brackets]. {LINES}",
    "written": WRITTEN,
    "write": "You write natural English sentences to teach the pronunciation of words with more than one. Each sentence has "
             "the word one time, in exactly the given form, and the other words of the sentence make the meaning clear. Make "
             "them as different as you can: 4 to 25 words, statements and questions, everyday talk, stories, news, science and "
             "technology, the word at the start, in the middle and at the end, different grammar and different words next to it. Use "
             "British spelling, no digits, no abbreviations and few names. Write one sentence on each line, with no number and "
             "no other text. If the word is not used in this way in modern English, write only X.",
    "invent": "You write natural English sentences to teach how numbers and abbreviations are read aloud. For each sentence give "
              "two versions on one line: the normal written form, then \" ||| \", then the same sentence in words. The second "
              "version follows these rules. " + WRITTEN.split("Rules: ")[1].split("Answer with")[0] +
              "Make the sentences as different as you can: 4 to 25 words, different values, contexts and places in the "
              "sentence, British spelling, few names. Write one pair on each line, with no number and no other text.",
    "word": f"You give the phonemes of names and words, {VOICE}. Use only these symbols: {SOUNDS} . ˈ and ˌ stand directly "
            "before the vowel of the syllable, not before its consonants (əbˈaʊt, ˌɪnfəmˈeɪʃən). Every word has one ˈ. No r "
            "where no vowel follows. ə and a consonant for a weak syllable (bˈɒtəl). i at the end of \"city\". The vowels are æ ɑː ɒ ɔː "
            "ə ɛ ɜː ɪ iː ʊ uː ʌ eɪ aɪ ɔɪ aʊ əʊ ɪə ɛə ʊə. tʃ is ʧ and dʒ is ʤ. A foreign name has the form that British newsreaders use. "
            "Answer with one line for each word: its number, a space, and the phonemes. "
            "Write X when you are not sure how British people say it. Write nothing else.",
}
SYSTEM["same"] = (
    f"You clean a pronunciation dictionary, {VOICE}. You get words with two or more pronunciations, each with a letter, its "
    "part of speech and its meaning. Decide which pronunciations the narrator needs for books, news and technical videos. "
    "Keep two only when a careful speaker says them for different meanings or parts of speech, and both meanings are in "
    "normal modern text (\"lead\" the metal and to lead, \"record\" noun and verb). When speakers use them for the same meaning, "
    "keep the most usual one in modern British speech. Drop a pronunciation whose meaning is archaic, obscure or very rare, or that is "
    "wrong for its meaning. Answer with one line for each word: its number, a space, and the letters to keep, the most "
    "common first (\"3 A\", \"4 BA\"). Write nothing else.")
SYSTEM["frame"] = (
    "You write natural English sentences for the voice of technical videos. Each sentence is a frame: it has one to three "
    "slots in braces, and a program fills them. The slots are {tool} (a program, a language or a library), {file} (a file name), "
    "{site} (a web address), {package} (a package name), {version} (a version number), {decimal} (a number with a decimal "
    "point), {size} (an amount such as 12 KB), {rate} (a frequency such as 44.1 kHz), {duration} (such as 20 ms), {letters} (an "
    "abbreviation that is read letter by letter, such as CDN), {plural} (the plural of one, such as GPUs). A slot is one whole word or amount: put "
    "no letter, hyphen, apostrophe or other digit on it. Write \"a/an\" before a slot when the article depends on it. Each "
    "sentence must be good English with each value that can stand in its slot. Use no other digits, abbreviations, file names "
    "or product names. Make the sentences as different as you can: 4 to 20 words, the slot at the start, in the middle and at "
    "the end, statements, commands and questions, British spelling. Write one frame on each line, with no number and no other text.")
FRAMES = ["files and folders", "web addresses", "versions and updates", "measurements and results", "sizes and memory", "sound and pictures",
          "speed and time", "tools and languages", "packages and builds", "abbreviations at the start", "abbreviations after a, an or the",
          "abbreviations and tools", "bugs and fixes", "servers and networks", "a lesson for beginners", "tests and checks", "a talk between two "
          "engineers", "video production", "machine learning", "data and tables"]
INVENTED = [
    "times of the day (10:30, 7.15 pm, 18:45, 9 a.m., 6 o'clock)", "dates (14 July 1789, March 3rd, 21/06/2021, the 1990s, 5 May)",
    "years and spans of years (in 1066, 1939-1945, 2008, 2023)", "version numbers of software (version 2.15.0, Python 3.12, v1.4)",
    "computer units (8 GB, 512 MB, 2 TB, 100 Mbps, 3.6 GHz, 44.1 kHz, 20 ms)",
    "units of science (5 kg, 12 km, 30 cm, 250 ml, 9.8 m/s, 230 V, 60 Hz, 25 °C)", "money (£3.50, $20 note, €1,200, $5 million, 99p)",
    "abbreviations of computing that are letters (GPU, CPU, API, HTTP, URL, SQL, HTML, PDF, USB, CSS)",
    "abbreviations of daily life that are letters (BBC, UK, USA, TV, DVD, GP, HR, ID, FAQ, ATM)",
    "abbreviations that are said as words (NASA, NATO, RAM, JSON, PIN, UNESCO, JPEG, GIF)",
    "titles and short forms (Dr. Lee, St. Paul's, Prof. Jones, vs., etc., e.g., i.e., No. 5)",
    "percentages, fractions and ratios (12.5%, 1/2, 3/4, 3:1, 2.5 times)", "telephone numbers and codes (020 7946 0958, room 101, flight BA 249)",
    "large numbers (1,250,000, 3.2 billion, 45,300, 1 million)", "scores, ages, sizes and ordinals (3-1, a 6-year-old, 20 x 30, the 21st, 3rd place)",
    "simple mathematics (2 + 2 = 4, 7 × 8, x = 5, 10 - 3, 5²)", "file names and web addresses (index.ts, main.py, example.com, report.pdf)",
    "numbers with letters (MP3, 4K, 5G, A4 paper, H2O, M25, F1, B2B)",
]


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def append(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


# --- the questions of a sentence -------------------------------------------------------------------------


def analyse(spoken: str, dictionary: dict, text: str = "") -> tuple[Label, list[dict]] | None:
    """The label of a sentence in words, and its open questions, or None when a word is not known. `text` is the sentence as
    it is written: "A USB fan" and "ASIC chips" are both "A" and more letters in `spoken`."""
    found = label(spoken, dictionary)
    tokens, places = [], []  # each letter is a token here: the places in the stored answers count them so
    for token in found.tokens:
        places.append(len(tokens))
        tokens += [Token(c, "space" if c == " " else "word", c) for c in token.text] if token.kind == "spelled" else [token]
    reasons = {places[n]: (kind, options) for kind, n, options in found.reasons}
    found.tokens = tokens
    if tokens[0].text == "A" and re.match(r"A\d", text):  # "A4 paper"
        tokens[0].ipa = LETTERS["A"]
    at = 0
    while at < len(tokens):  # letters that are read by name: "G P U", "G P Us"
        end = at
        while end < len(tokens) and re.fullmatch("[A-Z]", tokens[end].text) and end + 2 < len(tokens) \
                and tokens[end + 1].text == " " and re.fullmatch("[A-Z]s?", tokens[end + 2].text):
            end += 2
        if end > at and reasons.get(at, ("",))[0] == "letter":
            group = "".join(t.text[0] for t in tokens[at : end + 1 : 2])
            if group not in text:
                # "A USB fan", "A T-shirt". But "A V Jennings" can be a name, so it is not certain.
                if not re.search(rf"\b{group[0]} {group[1:]}" + "(?! )" * (len(group) == 2), text):
                    return None
                tokens[at].ipa = WEAK[group[0].lower()]
                del reasons[at]
                at += 2
        letters = tokens[at : end + 1 : 2]
        if end > at or re.fullmatch("[B-HJ-Z]", tokens[at].text):
            for n, token in enumerate(letters):
                name = LETTERS[token.text[0]]
                token.ipa = add_s(name) if len(token.text) > 1 else name
                if n < len(letters) - 1:
                    token.ipa = token.ipa.replace("ˈ", "ˌ")
                    tokens[at + 2 * n + 1].kind, tokens[at + 2 * n + 1].ipa = "joined", ""
                reasons.pop(at + 2 * n, None)
        at = end + 1
    questions = []
    for n, (kind, options) in sorted(reasons.items()):
        token, word = tokens[n], tokens[n].text.lower()
        if token.text == "'" and n and tokens[n - 1].text[-1:] in "sxz":  # "the bands' tours"
            token.ipa = ""
            del reasons[n]
            continue
        if kind not in ("reading", "stress"):
            return None
        if kind == "stress":
            final = n + 1 == len(tokens) or all(t.kind != "word" for t in tokens[n + 1 : n + 3])
            family = "final" if final else FAMILIES.get(word, "final")
            questions.append({"type": "stress", "key": family, "word": word, "n": n, "options": options})
        else:
            questions.append({"type": "reading", "key": word, "word": token.text, "n": n, "options": options})
    found.reasons = [(kind, n, options) for n, (kind, options) in sorted(reasons.items())]
    _join(tokens)
    return found, questions


def needs_words(found: Label) -> bool:
    """True when the sentence has numbers or abbreviations and no other unknown word."""
    spoken = False
    for kind, n, _ in found.reasons:
        text = found.tokens[n].text
        if kind == "spoken" and text != "'" or kind == "word" and text.lower() in ABBREVIATIONS:
            spoken = True
        elif kind == "word":
            return False
    return spoken


def collect(folder: Path, dictionary: dict) -> None:
    """`questions.jsonl` (each sentence with its questions), `numbers.jsonl` and `unknown.jsonl`."""
    asked, numbers, unknown = [], [], Counter()
    for row in read(folder / "unsure.jsonl"):
        if row["source"] == OWN or re.search("%[0-9A-F]{2}", row["text"]) or row["text"].isupper():
            continue
        found = label(row["text"], dictionary)
        if needs_words(found):
            numbers.append({"text": row["text"], "source": row["source"]})
        elif result := analyse(row["text"], dictionary):
            asked.append({"text": row["text"], "source": row["source"], "questions": result[1]})
        else:
            unknown.update({re.sub("'s$", "", found.tokens[n].text) for kind, n, _ in found.reasons if kind == "word"})
    out = folder / "label"
    out.mkdir(exist_ok=True)
    write(out / "questions.jsonl", asked)
    write(out / "numbers.jsonl", numbers)
    write(out / "unknown.jsonl", [{"word": w, "count": n} for w, n in unknown.most_common() if n > 1 and w.isalpha()])
    types = Counter(q["type"] + (" " + q["key"] if q["type"] == "stress" else "") for row in asked for q in row["questions"])
    print(json.dumps({"sentences": len(asked), "questions": types, "with numbers": len(numbers), "unknown words": len(unknown)},
                     indent=1))


# --- the requests of a group -----------------------------------------------------------------------------


def readings(word: str, dictionary: dict) -> list[dict]:
    """The pronunciations of a heteronym, each with its meanings."""
    out = [dict(r) for r in _lookup(word, True, dictionary) or [] if r["ipa"]]
    if word.lower() == "used":
        out.append({"ipa": "jˈuːst", "pos": ["verb"], "gloss": 'in "used to" for a habit in the past, or "be used to" (accustomed)'})
    return out


def marked(text: str, dictionary: dict, position: int) -> str:
    return "".join(f"[{t.text}]" if n == position else t.text for n, t in enumerate(label(text, dictionary).tokens))


def controls(folder: Path, dictionary: dict, rng: random.Random) -> dict[tuple[str, str], list[dict]]:
    """Questions with a certain answer from the training set, for each (type, key)."""
    out = defaultdict(list)
    rows = [row for row in read(folder / "train.jsonl") if row["source"] not in (OWN, "word") and row["source"][:3] != "llm"]
    rng.shuffle(rows)
    for row in rows:
        if row["source"] == "digits":
            if len(out["written", ""]) < 3_000:
                out["written", ""].append({"text": row["text"], "certain": row["ipa"]})
            continue
        found = label(row["text"], dictionary)
        if found.ipa is None:
            continue
        for n, token in enumerate(found.tokens):
            word = token.text.lower()
            if token.kind != "word":
                continue
            following = found.tokens[n + 1 : n + 3]
            if word in FAMILIES and any(t.kind == "word" for t in following):
                strong = "ˈ" in token.ipa
                key = ("stress", FAMILIES[word])
                if sum(("ˈ" in q["certain"]) == strong for q in out[key]) < 1_500:
                    out[key].append({"text": row["text"], "n": n, "word": word, "certain": token.ipa,
                                     "options": [token.ipa]})
            elif (entry := dictionary.get(word)) and entry["sure"] and len(entry["readings"]) > 1 and word not in FUNCTION:
                out["reading", word].append({"text": row["text"], "n": n, "word": token.text, "certain": token.ipa})
    names = [w for w, e in dictionary.items() if w[0].isupper() and w[1:].islower() and len(w) > 3 and e["sure"]
             and len(e["readings"]) == 1 and not e["derived"] and e["readings"][0]["pos"] == ["name"]]
    out["word", ""] = [{"word": w, "certain": dictionary[w]["readings"][0]["ipa"]} for w in rng.sample(names, min(len(names), 2_000))]
    return out


def prompt(kind: str, key: str, questions: list[dict], dictionary: dict, options: list[dict]) -> str:
    if kind == "reading":
        head = [f"Word: {key}"] + [f"{chr(65 + n)} = {r['ipa']} — {'/'.join(r['pos'])}: {r['gloss'][:140]}" for n, r in enumerate(options)]
    elif kind == "stress":
        head = [f"{chr(65 + n)} = {name}" for n, name in enumerate(options)] + [STRESS_RULES[key]]
    else:
        head = []
    if kind == "word":
        lines = [q["word"] for q in questions]
    elif kind == "written":
        lines = [q["text"] for q in questions]
    else:
        lines = [marked(q["text"], dictionary, q["n"]) for q in questions]
    return "\n".join(head + [""] * bool(head) + [f"{n}. {line}" for n, line in enumerate(lines, 1)])


def pack(group: str, questions: dict[tuple[str, str], list[dict]], certain: dict, dictionary: dict,
         rng: random.Random) -> list[dict]:
    """The requests: up to BATCH questions of one key, with some controls among them."""
    out = []
    for (kind, key), asked in questions.items():
        known = certain.get((kind, key), [])
        size = len(known) if kind == "reading" else round(len(asked) * CONTROLS) + 1  # each certain heteronym is checked
        asked = asked + rng.sample(known, min(len(known), size))
        rng.shuffle(asked)
        for at in range(0, len(asked), BATCH):
            part = asked[at : at + BATCH]
            options = readings(key, dictionary) if kind == "reading" else ["weak", "strong"] if kind == "stress" else []
            rng.shuffle(options)
            out.append({"id": f"{group}-{len(out):06d}", "type": kind, "key": key,
                        "options": [o["ipa"] if isinstance(o, dict) else o for o in options],
                        "prompt": prompt(kind, key, part, dictionary, options), "questions": part})
    return out


def rule_is_wrong(question: dict) -> bool:
    """True for a control where the rules are wrong: "the idea that one can", and the end of "you knew, did you?"."""
    if "text" not in question:
        return False
    after = question["text"].split(question["word"])[-1] if "certain" in question else ""
    return "certain" in question and (
        question["word"] == "that" and re.search(r"\bthat (one|way)\b", question["text"], re.IGNORECASE) is not None
        or question["word"] in FAMILIES and re.fullmatch(r" (I|you|he|she|it|we|they)\?\W*", after) is not None)


def by_key(rows: list[dict], kind: str) -> dict[tuple[str, str], list[dict]]:
    out = defaultdict(list)
    for row in rows:
        for q in row["questions"]:
            if q["type"] == kind:
                out[kind, q["key"]].append({"text": row.get("spoken", row["text"]), "n": q["n"], "word": q["word"], "options": q["options"]})
    return out


def write_requests(group: str, wanted: list[tuple[str, dict, int]]) -> list[dict]:
    """Requests for `count` sentences with each (word, reading)."""
    out, times = [], Counter()
    for word, reading, count in wanted:
        style = STYLES[times[word, reading["ipa"]] % len(STYLES)]
        times[word, reading["ipa"]] += 1
        others = "; ".join(f"{r['ipa']} ({'/'.join(r['pos'])}: {r['gloss'][:140]})" for r in reading["others"])
        text = (f"Word: {word}\nWanted: {reading['ipa']} — {'/'.join(reading['pos'])}: {reading['gloss'][:140]}\n"
                f"Not wanted: {others}\nStyle of most sentences: {style}.\nWrite {count} sentences.")
        out.append({"id": f"{group}-{len(out):06d}", "type": "write", "key": word, "options": [reading["ipa"]], "prompt": text,
                    "questions": []})
    return out


def invent_requests(group: str, each: int, start: int) -> list[dict]:
    return [{"id": f"{group}-{start + n:06d}", "type": "invent", "key": topic, "options": [],
             "prompt": f"Topic: {topic}. The examples show the form only: use other values.\nStyle: {STYLES[k % len(STYLES)]}.\nWrite 40 pairs.",
             "questions": []} for n, (topic, k) in enumerate((t, k) for t in INVENTED for k in range(each))]


def plan(folder: Path, dictionary: dict, group: str) -> None:
    out = folder / "label"
    path = out / f"{group}.requests.jsonl"
    if any(row["group"] == group for row in read(out / "batches.jsonl")):
        sys.exit(f"{group} is sent already: its requests cannot change")
    rng = random.Random(group)
    base = group.removesuffix("-2").removesuffix("-weak")
    if group.endswith("-2") and base != "same":  # the same questions, in another order and in other company
        questions = defaultdict(list)
        for request in read(out / f"{base}.requests.jsonl"):
            if request["type"] != "stress" or request["key"] in AGAIN:
                questions[request["type"], request["key"]] += [q for q in request["questions"] if not rule_is_wrong(q)]
        if base == "name":  # a word where another source agrees needs no second answer
            votes = name_votes(folder, dictionary)
            questions["word", ""] = [q for q in questions["word", ""] if "certain" in q or not agreed(votes[q["word"]])]
        requests = pack(group, questions, {}, dictionary, rng)
    elif base == "invent":
        requests = invent_requests(group, 30, 0)
    elif group == "write-weak":
        requests = write_requests(group, weak_readings(folder, dictionary))
    elif base == "write":
        requests = write_requests(group, rare_readings(folder, dictionary))
    elif base == "name":
        counts = {row["word"]: row["count"] for row in read(out / "unknown.jsonl")}
        votes = name_votes(folder, dictionary)
        asked = [{"word": w} for w, n in counts.items() if n >= 4 and not agreed(votes[w])]
        misaki = words.read_misaki(folder.parent)
        both = [w for w in misaki if w.isalpha() and (ipa := words.one_reading(w, dictionary)) and ipa == misaki[w]
                and not dictionary[w]["derived"]]
        known = [w for part in ([w for w in both if w[0].isupper()], [w for w in both if w.islower() and len(w) > 7])
                 for w in rng.sample(part, min(len(part), 1_000))]
        requests = pack(group, {("word", ""): asked}, {("word", ""): [{"word": w, "certain": misaki[w]} for w in known]}, dictionary, rng)
    elif base == "frame":
        requests = [{"id": f"{group}-{n:06d}", "type": "frame", "key": topic, "options": [], "questions": [],
                     "prompt": f"Topic: {topic}. Style: {STYLES[n % len(STYLES)]}.\nWrite 40 frames."}
                    for n, topic in enumerate(FRAMES * 7)]
    elif base == "same":
        seen = {q["key"] for row in read(out / "questions.jsonl") for q in row["questions"] if q["type"] == "reading"}
        words_ = [w for w in sorted(seen) if len(readings(w, dictionary)) > 1 and w != "used"]
        rng.shuffle(words_)
        requests = []
        for at in range(0, len(words_), BATCH):
            lines = [f"{n}. {w}: " + " | ".join(f"{chr(65 + k)} {r['ipa']} ({'/'.join(r['pos'])}: {r['gloss'][:90]})"
                                                for k, r in enumerate(readings(w, dictionary)))
                     for n, w in enumerate(words_[at : at + BATCH], 1)]
            requests.append({"id": f"{group}-{at // BATCH:06d}", "type": "same", "key": "", "options": [], "prompt": "\n".join(lines),
                             "questions": [{"word": w} for w in words_[at : at + BATCH]]})
    else:
        certain = {} if base == "check" else controls(folder, dictionary, rng)
        rows = read(out / "questions.jsonl")
        rng.shuffle(rows)
        open_numbers = [{"text": row["text"]} for row in read(out / "numbers.jsonl")]
        rng.shuffle(open_numbers)
        unknown = [{"word": row["word"]} for row in read(out / "unknown.jsonl")]
        if base == "pilot":
            reading = by_key(rows, "reading")
            common = "read lead live lives close wind bass bow row minute record used use house".split()
            tail = rng.sample(sorted(k for _, k in reading if k not in common and len(reading["reading", k]) > 5), 20)
            questions = {("reading", k): reading["reading", k][: 20 if k in common else 5] for k in common + tail}
            questions |= {key: asked[:60] for key, asked in by_key(rows, "stress").items()}
            questions |= {("written", ""): open_numbers[:150], ("word", ""): unknown[:100]}
            certain = {key: known[: 150 if key[0] in ("word", "written") else 3 if key[0] == "reading" else 20]
                       for key, known in certain.items()}
            requests = []
            for key, asked in questions.items():
                known = certain.get(key, [])
                requests += pack(group, {key: asked + known}, {}, dictionary, rng)
            wanted = [(w, reading_of(w, k, dictionary), 40) for w, k in (("bass", 1), ("tear", 1), ("minute", 1), ("wind", 1))]
            requests += write_requests(group, wanted) + invent_requests(group, 1, 0)[::3]
            for n, request in enumerate(requests):
                request["id"] = f"{group}-{n:06d}"
        elif base == "written":
            requests = pack(group, {("written", ""): open_numbers}, certain, dictionary, rng)
        elif base == "word":
            requests = pack(group, {("word", ""): unknown}, certain, dictionary, rng)
        else:
            if base == "check":
                asked_ = {q["text"] for path in out.glob("check*.requests.jsonl") if path.name != f"{group}.requests.jsonl"
                          for request in read(path) for q in request["questions"]}
                rows = [row for row in written_rows(folder, dictionary) if row["source"] == "llm-write" and row["text"] not in asked_]
            elif base in ("reading", "stress"):
                rows += [row for row in written_rows(folder, dictionary) if row["source"] != "llm-write"]
            if base == "check":
                questions = by_key(rows, "reading") | by_key(rows, "stress")
            else:
                questions = by_key(limited(rows) if base == "stress" else rows, base)
                if group == "reading-weak":  # the words that had one pronunciation in the first round
                    old = {request["key"] for request in read(out / "reading.requests.jsonl")}
                    questions = {key: asked for key, asked in questions.items() if key[1] not in old}
            requests = pack(group, questions, certain, dictionary, rng)
    write(path, requests)
    size = sum(len(r["prompt"]) + len(SYSTEM[r["type"]]) for r in requests)
    print(json.dumps({"requests": len(requests), "questions": Counter(r["type"] for r in requests for _ in r["questions"]),
                      "controls": Counter(r["type"] for r in requests for q in r["questions"] if "certain" in q),
                      "characters": size, "estimate in USD": round(estimate(out, requests), 2), "spent in USD": round(spent(out), 2)},
                     indent=1))


def reading_of(word: str, n: int, dictionary: dict) -> dict:
    options = readings(word, dictionary)
    return {**options[n], "others": [r for r in options if r is not options[n]]}


def limited(rows: list[dict]) -> list[dict]:
    """A part of the sentences with a weak or strong word: there are more than the model needs."""
    taken, out = Counter(), []
    for row in sorted(rows, key=lambda row: all(q["type"] == "stress" for q in row["questions"])):  # with a heteronym first
        keys = {q["key"] for q in row["questions"] if q["type"] == "stress"}
        if keys and all(taken[key] < STRESS_LIMIT for key in keys):
            taken.update(keys)
            out.append(row)
    return out


# --- the API ---------------------------------------------------------------------------------------------


def usd(usage: dict) -> float:
    return usage["in"] * USD_IN + usage["out"] * USD_OUT


def spent(out: Path) -> float:
    return sum(usd(row) for path in out.glob("*.answers.jsonl") for row in read(path))


def estimate(out: Path, requests: list[dict], system: dict[str, str] = SYSTEM) -> float:
    """The cost of `requests` from the real use of each type until now."""
    known = {r["id"]: r for path in out.glob("*.requests.jsonl") for r in read(path)}
    sent, characters, asked, answered = Counter(), Counter(), Counter(), Counter()
    for path in out.glob("*.answers.jsonl"):
        for row in read(path):
            request = known[row["id"]]
            sent[request["type"]] += row["in"]
            characters[request["type"]] += len(request["prompt"]) + len(system[request["type"]])
            asked[request["type"]] += max(len(request["questions"]), 1)
            answered[request["type"]] += row["out"]
    total = 0.0
    for r in requests:
        kind = r["type"]
        rate, tokens = (sent[kind] / characters[kind], answered[kind] / asked[kind]) if asked[kind] else (0.5, 80)
        total += (len(r["prompt"]) + len(system[kind])) * rate * USD_IN + max(len(r["questions"]), 1) * tokens * USD_OUT
    return total


def connect():
    import anthropic

    return anthropic.Anthropic(api_key=KEY.read_text(encoding="utf-8").strip())


def ask(folder: Path, group: str, client, wait=time.sleep, system: dict[str, str] = SYSTEM, limit: float | None = None) -> None:
    """Send the requests of a group that have no answer, wait for the batch, and keep the answers."""
    limit = LIMIT_USD if limit is None else limit
    out = folder / "label"
    ledger, path = out / "batches.jsonl", out / f"{group}.answers.jsonl"
    requests = read(out / f"{group}.requests.jsonl")
    if not requests:
        sys.exit(f"no requests for {group}: run plan first")
    events = read(ledger)
    mine = [row for row in events if row["group"] == group]
    batch_id = None
    if mine and mine[-1]["event"] == "sent":
        batch_id = mine[-1]["id"]
    elif mine and mine[-1]["event"] == "intent":  # a stop came between the send and the note of its id
        known = {row.get("id") for row in events}
        for batch in client.messages.batches.list(limit=100):
            counts = batch.request_counts
            size = counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired
            if batch.id not in known and batch.created_at.timestamp() >= mine[-1]["time"] - 60 and size == mine[-1]["requests"]:
                batch_id = batch.id
                append(ledger, [{"group": group, "event": "sent", "id": batch_id}])
                break
    if batch_id is None:
        done = {row["id"] for row in read(path)}
        todo = [r for r in requests if r["id"] not in done]
        if not todo:
            print(f"{group}: every request has an answer")
            return
        cost = estimate(out, todo, system)
        if spent(out) + cost > limit:
            sys.exit(f"{group} costs about {cost:.2f} USD, {spent(out):.2f} USD are spent, and the limit is {limit} USD")
        append(ledger, [{"group": group, "event": "intent", "requests": len(todo), "time": datetime.now(UTC).timestamp()}])
        batch = client.with_options(max_retries=0).messages.batches.create(requests=[
            {"custom_id": r["id"], "params": {
                "model": MODEL, "max_tokens": 16_000, "output_config": {"effort": "low"}, "system": system[r["type"]],
                "messages": [{"role": "user", "content": r["prompt"]}]}} for r in todo])
        batch_id = batch.id
        append(ledger, [{"group": group, "event": "sent", "id": batch_id}])
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        wait(60)
    done, rows, failed = {row["id"] for row in read(path)}, [], Counter()
    for result in client.messages.batches.results(batch_id):
        if result.result.type != "succeeded":
            error = result.result.error.error if result.result.type == "errored" else None
            failed[f"{result.result.type} {error.type if error else ''}"] += 1
        elif result.custom_id not in done:
            message = result.result.message
            rows.append({"id": result.custom_id, "stop": message.stop_reason, "in": message.usage.input_tokens,
                         "out": message.usage.output_tokens,
                         "answer": "".join(b.text for b in message.content if b.type == "text")})
    append(path, rows)
    append(ledger, [{"group": group, "event": "collected", "id": batch_id, "usd": sum(map(usd, rows)), "failed": failed}])
    print(json.dumps({"group": group, "answers": len(rows), "failed": failed, "stops": Counter(r["stop"] for r in rows),
                      "usd": round(sum(map(usd, rows)), 3), "total usd": round(spent(out), 2)}))


# --- the answers -----------------------------------------------------------------------------------------


def parse(answer: str, size: int) -> dict[int, str]:
    """The answer of each number. A line in another form, a repeated number or an unknown number is dropped."""
    out, twice = {}, set()
    for line in answer.splitlines():
        match = re.fullmatch(r"\s*(\d+)[.):]?\s+(.+?)\s*", line)
        if match and 1 <= (n := int(match.group(1))) <= size:
            twice |= {n} & out.keys()
            out[n] = match.group(2)
    return {n: text for n, text in out.items() if n not in twice}


def answered(out: Path, group: str) -> list[tuple[dict, dict, str | None]]:
    """(request, question, answer) of a group. The answer is None when it is not there or not in the right form."""
    given = {row["id"]: row for row in read(out / f"{group}.answers.jsonl") if row["stop"] == "end_turn"}
    rows = []
    for request in read(out / f"{group}.requests.jsonl"):
        lines = parse(given[request["id"]]["answer"], len(request["questions"])) if request["id"] in given else {}
        rows += [(request, q, lines.get(n)) for n, q in enumerate(request["questions"], 1)]
    return rows


def chosen(request: dict, question: dict, answer: str | None) -> str | None:
    """The phonemes of the chosen letter."""
    place = ord(answer) - 65 if answer and re.fullmatch("[A-W]", answer) else -1
    if not 0 <= place < len(request["options"]):
        return None
    option = request["options"][place]
    if question["word"].lower() == "to":  # at the end of a phrase it has its full vowel and no stress
        return question["options"][0]
    if request["type"] == "reading":
        # "live's" and "Read's": the option of the base word, with the ending of the word here
        return add_s(option) if question["word"].lower().endswith("'s") and not request["key"].endswith("'s") else option
    if "certain" in question:
        return option
    return next((ipa for ipa in question["options"] if ("ˈ" in ipa) == (option == "strong")), None)


def in_order(part: list[str], whole: list[str]) -> bool:
    items = iter(whole)
    return all(word in items for word in part)


def read_aloud(text: str, spoken: str, dictionary: dict) -> str | None:
    """`spoken` in its clean form when it is `text` in words: no digit, and every other word of `text` in its place."""
    spoken = re.sub(r"(?<=thousand), (?=\w+ hundred)|(?<=[mb]illion), (?=[\w -]+ (?:thousand|hundred))", " ", clean(spoken))
    if re.search(r"\b20[1-9]\d\b", text) and re.search(r"two thousand and (?!one|two|three|four|five|six|seven|eight|nine)", spoken):
        return None  # "twenty nineteen" is the one form for these years
    if re.search(r"[\d£$€%@#&*/\\<>=+_|\[\]]", spoken) or spoken[-1:] in ".!?" and text[-1:] in ".!?" and spoken[-1] != text[-1]:
        return None
    found = label(clean(text), dictionary)
    special = {n for kind, n, _ in found.reasons if kind in ("spoken", "word")}
    kept = [t.text.lower() for n, t in enumerate(found.tokens)
            if t.kind == "word" and n not in special and len(t.text) > 2 and not t.text.isupper() and t.text.lower() not in ("dollar", "dollars", "pounds")]
    said = [t.text.lower() for t in label(spoken, dictionary).tokens if t.kind == "word"]
    return spoken if in_order(kept, said) else None


def said(answer: str | None) -> str | None:
    """The phonemes of an answer about a word, or None when they are not one well-formed word."""
    return normalize_ipa(f"/{answer.strip('/ ')}/") if answer and answer != "X" else None


def name_votes(folder: Path, dictionary: dict) -> dict[str, dict[str, str]]:
    """The pronunciations of each word that the dictionary does not have, from each source."""
    data, out = folder.parent, defaultdict(dict)
    misaki = words.read_misaki(data)
    for row in read(folder / "label" / "unknown.jsonl"):
        word = row["word"]
        small = word.islower()
        found = {"misaki": misaki.get(word) or misaki.get(word.lower()), "spelling": words.other_spelling(word, dictionary) if small else None,
                 "joined": words.joined(word, dictionary) if small else None}
        out[word] = {name: ipa for name, ipa in found.items() if ipa}
    for name in ("name", "name-2"):
        for _, q, answer in answered(folder / "label", name):
            if "certain" not in q and (ipa := said(answer)):
                out[q["word"]][name] = ipa
    return out


def agreed(votes: dict[str, str]) -> str | None:
    """The pronunciation that two independent sources give. Claude is one source, also with two answers. The first
    source in the order below writes it."""
    order = [votes[name] for name in ("spelling", "misaki", "name", "joined") if name in votes]
    for n, ipa in enumerate(order):
        if any(words.alike(ipa, other) for other in order[n + 1 :]):
            return ipa
    return None


def written_rows(folder: Path, dictionary: dict) -> list[dict]:
    """The sentences with a spoken form (`written`, `invent`) and the written sentences (`write`), with their questions."""
    out, rows = folder / "label", []
    second = {q["text"]: answer for _, q, answer in answered(out, "written-2")}
    pairs = [("llm-written", q["text"], answer) for _, q, answer in answered(out, "written")
             if answer and answer != "X" and "certain" not in q
             and (not second or clean(second.get(q["text"]) or "").lower() == clean(answer).lower())]
    seen = set()
    for row in read(out / "invent.answers.jsonl"):
        pairs += [("llm-invent", *line.split(" ||| ")) for line in row["answer"].splitlines() if line.count(" ||| ") == 1]
    for source, text, answer in pairs:
        text = clean(text)
        spoken = read_aloud(text, answer, dictionary)
        if spoken and text not in seen and (result := analyse(spoken, dictionary, text)):
            seen.add(text)
            rows.append({"text": text, "spoken": spoken, "source": source, "questions": result[1]})
    requests = {r["id"]: r for name in WRITE for r in read(out / f"{name}.requests.jsonl")}
    for row in (row for name in WRITE for row in read(out / f"{name}.answers.jsonl")):
        request = requests[row["id"]]
        for line in row["answer"].splitlines():
            text = clean(re.sub(r"^\s*\d+[.)]\s+", "", line))
            result = analyse(text, dictionary) if " " in text and text not in seen else None
            place = [q for q in result[1] if q["key"] == request["key"]] if result else []
            if len(place) != 1 and result:  # the rules decide the word, or it is there twice
                word = [t for t in result[0].tokens if t.text.lower() == request["key"]]
                if len(word) != 1 or word[0].ipa != request["options"][0]:
                    continue
            if result:
                seen.add(text)
                rows.append({"text": text, "source": "llm-write", "questions": result[1], "wanted": [request["key"], request["options"][0]]})
    return rows


def results(folder: Path) -> tuple[dict, Counter, Counter, list[dict]]:
    """The accepted phonemes of (sentence, position), the right and all controls of each type and word, the review."""
    out = folder / "label"
    right, total, review = Counter(), Counter(), []
    votes, rules, once = defaultdict(list), defaultdict(list), set()
    for group in ("reading", "reading-weak", "stress", "check", "check-weak"):
        for name in (group, f"{group}-2"):
            if name == "stress-2":  # its prompt has more rules, so its controls are the ones that count
                for key in [key for key in total if key.removeprefix("stress ").split(":")[0] in AGAIN]:
                    del total[key], right[key]
            for request, q, answer in answered(out, name):
                ipa = chosen(request, q, answer)
                kind = request["type"] + (" " + request["key"] if request["type"] == "stress" else "")
                if "certain" in q:
                    if request["type"] == "reading":
                        rules[q["text"], q["n"], q["word"], q["certain"]].append(ipa)
                    if ipa is None or request["key"] in RULES_WRONG:
                        continue  # X gives no label, so it is no wrong label
                    agrees = ("ˈ" in q["certain"]) == (ipa == "strong") if request["type"] == "stress" and ipa else ipa == q["certain"]
                    for key in (kind, f"{kind}: {q['word'].lower()}"):
                        total[key] += 1
                        right[key] += agrees
                    if not agrees:
                        review.append({"why": "control", "group": name, "word": q["word"], "text": q["text"], "answer": ipa, "certain": q["certain"]})
                else:
                    votes[q["text"], q["n"]].append((kind, q["word"], ipa))
                    if group == "stress" and request["key"] in AGAIN:
                        once ^= {(q["text"], q["n"])}
    accepted = {}
    for (text, n), given in votes.items():
        kind, word, _ = given[0]
        choices = {ipa for *_, ipa in given}
        narrow = f"{kind}: {word.lower()}"
        good = kind == "stress final" or total[kind] and right[kind] / total[kind] >= ACCURACY and (
            total[narrow] < FEW or total[narrow] - right[narrow] <= max(1, (1 - ACCURACY) * total[narrow]))
        if (text, n) in once:  # it needs two answers
            continue
        if len(choices) > 1:
            review.append({"why": "two answers", "word": word, "text": text, "answers": [ipa for *_, ipa in given]})
        elif None not in choices and good:
            accepted[text, n] = choices.pop()
    write(out / "wrong.jsonl", [{"text": text, "word": word, "rule": certain, "answer": given[0]}
                                for (text, _, word, certain), given in rules.items() if None not in given and {*given} != {certain}])
    return accepted, right, total, review


def finish(row: dict, accepted: dict, dictionary: dict) -> dict | None:
    """The training row of a sentence, when each of its questions has an accepted answer."""
    spoken = row.get("spoken", row["text"])
    if not (result := analyse(spoken, dictionary, row["text"])):
        return None
    found, questions = result
    answers = {q["n"]: accepted.get((spoken, q["n"])) for q in questions}
    if None in answers.values():
        return None
    settled = found.settle(answers)
    heteronyms = [[q["key"], answers[q["n"]], len(("".join(t.ipa for t in settled.tokens[: q["n"]]) + "x").split()) - 1]
                  for q in questions if q["type"] == "reading"]
    if "wanted" in row and any(key == row["wanted"][0] and ipa != row["wanted"][1] for key, ipa, _ in heteronyms):
        return None  # the blind answer is not the reading that the sentence was written for
    return {"text": row["text"], "ipa": settled.ipa, "source": row["source"], "heteronyms": heteronyms}


def rare_readings(folder: Path, dictionary: dict) -> list[tuple[str, dict, int]]:
    """The readings of the words in the sentences that have few accepted sentences, and how many to write."""
    accepted, *_ = results(folder)
    rows = read(folder / "label" / "questions.jsonl")
    seen = Counter(q["key"] for row in rows for q in row["questions"] if q["type"] == "reading")
    have = Counter()
    for row in rows:
        have.update((q["key"], accepted.get((row["text"], q["n"]))) for q in row["questions"] if q["type"] == "reading")
    out = []
    for word, count in sorted(seen.items()):
        options = readings(word, dictionary)
        if count < COMMON or len(options) < 2 or "'" in word or word in FUNCTION | {"used"}:
            continue
        for n, option in enumerate(options):
            if not {*option["pos"]} - {"name", "intj"}:
                continue
            wanted = (MANY if word in FIRST else RARE) - have[word, option["ipa"]]
            out += [(word, reading_of(word, n, dictionary), 40)] * max(0, -(-wanted // 40))
    return out


def names(folder: Path, dictionary: dict) -> None:
    """`<data>/names.jsonl`: the words that the dictionary does not have, where two sources agree. Two equal answers of
    Claude are enough for a kind of word (a name, a common word) when they are right on its controls."""
    dictionary = {word: entry for word, entry in dictionary.items() if not entry.get("second")}
    twice, right, total = defaultdict(list), Counter(), Counter()
    certain = {}
    for name in ("name", "name-2"):
        for _, q, answer in answered(folder / "label", name):
            twice[q["word"]].append(said(answer))
            if "certain" in q:
                certain[q["word"]] = q["certain"]
    equal = {word: given[0] for word, given in twice.items() if len(given) == 2 and given[0] and given[0] == given[1]}
    for word in equal.keys() & certain.keys():
        total[word.islower()] += 1
        right[word.islower()] += words.alike(equal[word], certain[word])
    good = {small for small in total if right[small] / total[small] >= ACCURACY}
    rows, why = [], Counter()
    for word, votes in name_votes(folder, dictionary).items():
        ipa = agreed(votes)
        why["two sources"] += ipa is not None
        if ipa is None and word in equal and word.islower() in good:
            ipa = equal[word]
            why["two equal answers"] += 1
        if ipa and word not in dictionary:
            rows.append({"word": word, "ipa": ipa})
    write(folder.parent / "names.jsonl", rows)
    print(json.dumps({"words": len(rows), "from": why, "controls of two equal answers": {
        "common words" if small else "names": f"{right[small]}/{total[small]} = {right[small] / total[small]:.4f}" for small in total}}, indent=1))


def weak_readings(folder: Path, dictionary: dict) -> list[tuple[str, dict, int]]:
    """The readings of `weak.tsv` (word, phonemes), each up to WEAK_READING sentences."""
    have = {tuple(line.split("\t")[:2]): int(line.split("\t")[2]) for line in
            (folder / "label" / "readings.tsv").read_text(encoding="utf-8").splitlines()}
    out = []
    for line in (folder / "label" / "weak.tsv").read_text(encoding="utf-8").splitlines():
        word, ipa = line.split("\t")[:2]
        n = [r["ipa"] for r in readings(word, dictionary)].index(ipa)
        wanted = WEAK_READING - have.get((word, ipa), 0)
        out += [(word, reading_of(word, n, dictionary), 40)] * max(0, -(-wanted // 36))  # some do not pass the check
    return out


def accept(folder: Path, dictionary: dict) -> None:
    out = folder / "label"
    accepted, right, total, review = results(folder)
    for name in ("written", "written-2"):
        for _, q, answer in answered(out, name):
            if "certain" in q:
                form = read_aloud(q["text"], answer, dictionary) if answer else None
                result = analyse(form, dictionary, q["text"]) if form else None
                if form and result is None:  # a word that the word list lost since: this says nothing about the answer
                    continue
                today = label(numbers.in_words(q["text"]) or q["text"], dictionary).ipa  # a list or a rule can correct a word later
                agrees = result is not None and result[0].ipa in (q["certain"], today)
                total["written"] += 1
                right["written"] += agrees
                if not agrees:
                    review.append({"why": "control", "group": name, "text": q["text"], "answer": answer, "certain": q["certain"]})
    for name in ("word", "word-2"):
        for _, q, answer in answered(out, name):
            if "certain" in q:
                total["word"] += 1
                right["word"] += normalize_ipa(f"/{answer}/") == q["certain"]
    rows = read(out / "questions.jsonl") + [row for row in written_rows(folder, dictionary)
                                          if row["source"] != "llm-written" or total["written"] and right["written"] / total["written"] >= ACCURACY]
    labelled, dropped = [], Counter()
    for row in rows:
        done = finish(row, accepted, dictionary)
        if done:
            labelled.append(done)
        else:
            dropped[row["source"]] += 1
    write(out / "labelled.jsonl", labelled)
    write(out / "review.jsonl", review)
    have = Counter((word, ipa) for row in labelled for word, ipa, _ in row["heteronyms"])
    (out / "readings.tsv").write_text("".join(f"{w}\t{ipa}\t{n}\n" for (w, ipa), n in sorted(have.items())), encoding="utf-8")
    print(json.dumps({"labelled": Counter(row["source"] for row in labelled), "no label": dropped,
                      "controls": {k: f"{right[k]}/{total[k]} = {right[k] / total[k]:.3f}" for k in sorted(total) if ":" not in k},
                      "review": Counter(row["why"] for row in review), "usd": round(spent(out), 2)}, indent=1, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("collect", "plan", "ask", "names", "accept"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--group")
    args = parser.parse_args(argv)
    folder = args.data / "en-GB"
    if args.step in ("plan", "ask") and not args.group:
        sys.exit(f"{args.step} needs --group")
    if args.step == "ask":
        ask(folder, args.group, connect())
    elif args.step == "plan":
        plan(folder, words.load(args.data), args.group)
    else:
        {"collect": collect, "names": names, "accept": accept}[args.step](folder, words.load(args.data))


if __name__ == "__main__":
    main()
