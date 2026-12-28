"""set_149.py <base> <new>: the set data/<base> with letters that start with "A" at the start of a text ("A Y dot example"), and with
the article before one letter there ("A Y axis is vertical.").

Before "dot" the first "A" is always the letter. aula's G2P reads a `say` of the lexicon alone, so its letters are at the start.
The new tests `a-letter` and `a-article` have words that no new row has."""

import json
import random
import re
import sys
from itertools import product

from paths import ROOT
from set_78 import reader
from set_142 import fits

from aula_voice.g2p import words
from aula_voice.g2p.sentences import LETTERS

ENDS = {"com": "kˈɒm", "org": "ˈɔːɡ", "net": "nˈɛt", "dev": "dˈɛv", "app": "ˈæp", "co": "kˈəʊ", "info": "ˈɪnfəʊ"}
NOUNS = (
    "axis shirt turn bend shape plan value team class grade key section road level street wave type group ring side "
    "signal pattern chart block label note"
).split()
TRAIN, HELD_OUT, SENTENCES, ARTICLES = 4000, 100, 8000, 3000


def letters(group: str) -> str:
    """The names of the letters, with one main stress on the last one."""
    names = [LETTERS[letter].replace("ˈ", "").replace("ˌ", "") for letter in group]
    vowel = "([aeiouæɑɒɔəɛɜɪʊʌ])"
    marked = [re.sub(vowel, r"ˌ\1", name, count=1) for name in names]
    return "".join(marked[:-1]) + marked[-1].replace("ˌ", "ˈ")


def main() -> None:
    base, out = (ROOT / "data" / name for name in sys.argv[1:3])
    source, target = base / "en-GB", out / "en-GB"
    target.mkdir(parents=True)
    rows = list(reader.read(source / "train.jsonl"))
    dice = random.Random(149)
    sounds = {}
    for entry in map(json.loads, (base / "dictionary.jsonl").open()):
        if entry["sure"] and len(entry["readings"]) == 1 and re.fullmatch("[a-z]{3,10}", entry["word"]):
            sounds[entry["word"]] = entry["readings"][0]["ipa"]
    sounds |= ENDS
    common = sorted(
        {word for row in rows if row["source"] == "tatoeba" for word in row["text"].split()}
        & sounds.keys() - ENDS.keys()
    )
    names = dice.sample(common, TRAIN + HELD_OUT)
    held, names = names[:HELD_OUT], names[HELD_OUT:]
    # What a sentence says after "It": "is cold.", with its phonemes.
    rest = [
        (row["text"][3:], row["ipa"][3:])
        for row in rows
        if row["text"].startswith("It ") and row["ipa"].startswith("ɪt ") and len(row["text"]) < 70
    ]
    alphabet = [letter for letter in LETTERS if letter != "A"]

    def group() -> str:
        return "A" + "".join(dice.choice(alphabet) for _ in range(dice.choices((1, 2, 3), (6, 2, 1))[0]))

    def site(name: str, spelled: str) -> tuple[str, str]:
        text, ipa = f"{' '.join(spelled)} dot {name}", f"{letters(spelled)} dˈɒt {sounds[name]}"
        if name not in ENDS and dice.random() < 0.3:
            end = dice.choice(list(ENDS))
            text, ipa = f"{text} dot {end}", f"{ipa} dˈɒt {ENDS[end]}"
        return text, ipa

    def row(text: str, ipa: str) -> dict:
        return {"text": text, "ipa": ipa, "source": "letters"}

    def name() -> str:
        return dice.choice(list(ENDS)) if dice.random() < 0.3 else dice.choice(names)

    new = []
    for word in names:  # alone, as a `say`
        text, ipa = site(word, group())
        new += [row(text + mark, ipa + mark) for mark in ("", dice.choice(".?!,"))]
    for letter, end in product(alphabet, ENDS):
        new.append(row(*site(end, "A" + letter)))
    for text, ipa in dice.sample(rest, SENTENCES):
        start, said = site(name(), group())
        new.append(row(f"{start} {text}", f"{said} {ipa}"))
    nouns = {noun: sounds[noun] for noun in NOUNS if noun in sounds}
    test_nouns, train_nouns = list(nouns)[:4], list(nouns)[4:]
    for text, ipa in dice.sample(rest, ARTICLES):
        letter, noun = dice.choice(alphabet), dice.choice(train_nouns)
        new.append(row(f"A {letter} {noun} {text}", f"ə {letters(letter)} {nouns[noun]} {ipa}"))
    new = [made for made in new if fits(made)]
    reader.write(target / "train.jsonl", rows + new)
    reader.write(target / "a-letter.jsonl", [row(*site(word, "A" + alphabet[n % 25])) for n, word in enumerate(held)])
    reader.write(
        target / "a-article.jsonl",
        [
            row(f"A {letter} {noun} is here.", f"ə {letters(letter)} {nouns[noun]} ɪz hˈɪə.")
            for letter, noun in product(alphabet, test_nouns)
        ],
    )
    for file in source.glob("*.jsonl"):
        if file.stem != "train":
            (target / file.name).hardlink_to(file)
    for name_ in ("dictionary.jsonl", "names.jsonl", "sources", "tests"):
        (out / name_).symlink_to(f"../{base.name}/{name_}")
    (target / "label").symlink_to("../../g2p-en-63/en-GB/label")
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["files"] = {file.stem: words.file_sha256(file) for file in target.glob("*.jsonl")}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(len(new), "new rows,", len(rows) + len(new), "rows; held out", len(held), "nouns", test_nouns)
    for made in dice.sample(new, 14):
        print(made["text"], "|", made["ipa"])


if __name__ == "__main__":
    main()
