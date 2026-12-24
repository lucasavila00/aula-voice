"""set_79.py <base> <new>: the set of a release. It is the set data/<base>, and:

- the words and names that the tests `new_words` and `new_names` held out, alone and in the sentences of g2p-en-56,
- more copies of the short texts that a model still read badly: "q" and "z" with a mark, and the function words with a mark,
- sentences with a small "w", and with "read" in the past and in the present (texts/g2p/frames_letters_read_en.tsv).

The tests `new_words` and `new_names` are then training texts, so the new set does not have them. The other tests stay."""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import set_78
from paths import ROOT
from set_78 import bare, letter_rows, reader, room, word_rows

from aula_voice.data.testset import TestSet
from aula_voice.g2p import words
from aula_voice.g2p.data import NEVER, family, stems
from aula_voice.g2p.front import refuse, stay
from aula_voice.g2p.model import Codec, Config, fits
from aula_voice.g2p.sentences import _AUXILIARY, STRONG, WEAK, WH, label
from aula_voice.g2p.symbols import one_main_stress, right_shape

FRAMES = Path(__file__).parents[2] / "texts/g2p/frames_letters_read_en.tsv"
SENTENCES = "g2p-en-56"  # the last set with the held-out words
BACK = ("new_words", "new_names")
MADE = {"w": 2_000, "read": 3_000}
COPIES = 40  # of "q" and "z": seven times the other letters
FUNCTION_COPIES = 6
# Texts that are read to check a model: they are in no training set.
CHECKED = ("Press w to move.", "The value of w is small.", "Add w and z.", "Press w.", "Is it w?")
NAME = "dˈʌbəljuː"


def choices(frame: str, rng: random.Random) -> str:
    return re.sub(r"\{([^}]*)\}", lambda m: rng.choice(m.group(1).split("|")), frame)


def made(dictionary: dict) -> list[dict]:
    """The sentences of the frames, about the same number of each frame."""
    rng = random.Random(79)
    lines = [(line.split("\t") + [""])[:2] for line in FRAMES.read_text().splitlines() if line and line[0] != "#"]
    out: dict[str, dict] = {}
    for kind, count in MADE.items():
        rows: dict[str, dict] = {}
        frames = [(frame, sound) for frame, sound in lines if bool(sound) == (kind == "read")]
        for frame, sound in frames:
            mine: dict[str, dict] = {}
            for _ in range(20_000):
                text = choices(frame, rng)
                if text in mine or text in rows:
                    continue
                found = label(text, dictionary)
                places = {
                    n: NAME if found.tokens[n].text == "w" else sound if found.tokens[n].text == "read" else None
                    for _, n, _ in found.reasons
                }
                if None in places.values():
                    continue
                ipa = found.settle(places).ipa
                if ipa and (kind == "w") == (NAME in ipa):
                    mine[text] = {"text": text, "ipa": ipa, "source": f"made-{kind}"}
                if len(mine) >= 2 * count // len(frames):  # some frames have few sentences
                    break
            rows |= mine
        out |= {row["text"]: row for row in rng.sample(list(rows.values()), min(count, len(rows)))}
    return list(out.values())


def back(dictionary: dict, held: set[str], kept: set[str]) -> list[dict]:
    """The rows of the held-out words: each form alone, and the sentences that have one, with the labels of today."""

    def has(text: str) -> bool:
        found = [stems(word) for word in bare(text).split()]
        return any(not held.isdisjoint(f) for f in found) and all(kept.isdisjoint(f) for f in found)

    out = []
    for row in reader.read(ROOT / "data" / SENTENCES / "en-GB/train.jsonl"):
        if row["source"] == "joined" or not has(row["text"]):
            continue
        ipa = label(row["text"], dictionary).ipa
        if row["source"] == "word":
            out.append({"text": row["text"], "ipa": ipa or row["ipa"], "source": "word"})
        elif ipa:
            out.append({**row, "ipa": ipa})
    alone = {row["text"] for row in out}
    for word, sound in sorted(words.read_misaki(ROOT / "data" / sys.argv[1]).items()):
        if (
            word not in dictionary
            and word.lower() not in dictionary
            and word.isalpha()
            and len(word) > 2
            and not word.isupper()
            and word not in alone
            and has(word)
        ):
            out.append({"text": word, "ipa": one_main_stress(sound), "source": "word"})
    return out


def main() -> None:
    base, out = (ROOT / "data" / name for name in sys.argv[1:3])
    dictionary = set_78._dictionary
    dictionary.update(words.load(base))
    folder = base / "en-GB"
    manifest = json.loads((folder / "manifest.json").read_text())
    train = reader.read(folder / "train.jsonl")
    tests = {file.stem: reader.read(file) for file in folder.glob("*.jsonl") if file.stem not in ("train", *BACK)}
    kept = {family(row["text"].lower()) for name in ("words", "names") for row in tests[name]}
    returned = [row for name in BACK for row in reader.read(folder / f"{name}.jsonl")]
    held = {family(row["text"].lower()) for row in returned} - kept
    texts = [row["text"] for name, rows in tests.items() if name not in ("words", "names") for row in rows] + list(
        CHECKED
    )
    exact, near = {bare(text) for text in texts if " " in text}, TestSet(texts)

    seen, counts, characters = {row["text"] for row in train}, Counter(), set(manifest["characters"])
    codec = Codec(Config(characters=manifest["characters"], symbols=manifest["symbols"]))
    alone = [row for row in returned if family(row["text"].lower()) in held]
    new = (
        alone
        + back(dictionary, held, kept)
        + [row for row in word_rows(train, kept) if not held.isdisjoint(stems(bare(row["text"])))]
        + made(dictionary)
    )
    for row, good in zip(new, stay((row["text"] for row in new), "en"), strict=True):
        text = row["text"]
        why = next(
            (
                k
                for k, bad in (
                    ("there", text in seen),
                    ("not a text of aula", not good or bool(NEVER.search(text))),
                    ("a test", bare(text) in exact or bool(near.match(text))),
                    ("a word of a test", any(not kept.isdisjoint(stems(w)) for w in bare(text).split())),
                    ("characters", not characters.issuperset(text)),
                    ("shape", not right_shape(row["ipa"])),
                    ("fits", not fits(text, row["ipa"]) or not room(row, codec)),
                )
                if bad
            ),
            "taken",
        )
        counts[f"{row['source']}: {why}"] += 1
        if why == "taken":
            seen.add(text)
            train.append(
                row | {"source": "corrected"} if row["source"].startswith("made-") else row
            )  # the trainer takes these five times
    letters = [row for row in letter_rows() if row["text"][0] in "qzQZ" and room(row, codec)]
    functions = []
    for word in sorted((set(WEAK) | set(_AUXILIARY) | set(WH) | set(STRONG)) - {"a", "i"}):
        if " " in word or not kept.isdisjoint(stems(word)):
            continue
        forms = [form + mark for form in (word, word.capitalize()) for mark in ("", ".", "!", "?")]
        sounds = [label(form, dictionary).ipa for form in forms]
        if None not in sounds and len({s.rstrip(".!?") for s in sounds}) == 1:
            functions += [{"text": t, "ipa": s, "source": "corrected"} for t, s in zip(forms, sounds, strict=True)]
    good = stay((row["text"] for row in functions), "en")
    functions = [
        row for row, stays in zip(functions, good, strict=True) if stays and room(row, codec)
    ]  # not "mr" and "ms"
    print("function words:", *[row["ipa"] for row in functions if row["text"].islower() and row["text"][-1].isalpha()])
    counts |= {"letters q and z": len(letters), "function words": len(functions)}
    train += letters * COPIES + functions * FUNCTION_COPIES
    whole = set(texts)  # some texts of a few words were in the old sets too
    counts["out: a text of a test"] = sum(row["text"] in whole for row in train)
    train = [row for row in train if row["text"] not in whole]
    if bad := [row for row in train if not room(row, codec)]:
        raise SystemExit(f"{len(bad)} rows have no room in the model: {bad[:10]}")
    random.Random(79).shuffle(train)
    refuse([row["text"] for row in train], "en")

    target = out / "en-GB"
    target.mkdir(parents=True, exist_ok=True)
    reader.write(target / "train.jsonl", train)
    for name in tests:
        (target / f"{name}.jsonl").write_bytes((folder / f"{name}.jsonl").read_bytes())
    for name in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
        if not (out / name).exists():
            (out / name).symlink_to(f"../{base.name}/{name}")
    if not (target / "label").exists():
        (target / "label").symlink_to("../../g2p-en-63/en-GB/label")
    manifest["files"] = {file.stem: words.file_sha256(file) for file in target.glob("*.jsonl")}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(counts, indent=1), len(train), "rows")


if __name__ == "__main__":
    main()
