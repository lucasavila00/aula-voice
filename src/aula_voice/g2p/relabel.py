"""Labelled rows as aula gives their texts to the G2P (front.py).

A row whose text aula changes gets a new label from the new text: "3.12" is labelled as "three point one two". Its old label still
decides what the rules leave open ("read"), because the words around the number are the same. `Rows` has what a language needs.
"""

import functools
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

from .choice import WORD, sounds_of
from .front import MARKS, inputs, read, refuse, stay

SOUND = re.compile(f"[^ {re.escape(MARKS)}-]+")


@dataclass
class Rows:
    language: str
    label: Callable  # (text) -> Label
    settle: Callable  # (Label, {token: phonemes}) -> Label
    readings: Callable  # (word) -> the pronunciations that it can have
    never: re.Pattern  # a form that aula writes in another way: "dot ts" is "dot T S"
    base: Callable  # (a sound) -> its form without the effect of the next word: "ðə" and "ði" are "ð"

    def through(self, rows: list[dict]) -> tuple[list[dict], Counter]:
        """The rows of a training with the texts of the model: `sentences` with no copies (`once`)."""
        same, new, counts = self.sentences(rows)
        new, copies = self.once(new, same)
        stable = self.stable(new)
        counts["out: the same but for its numbers, or a repeat"] = copies
        counts["out: aula changes it again"] = len(new) - len(stable)
        counts["the same"] = len(same)
        counts["new"] = len(stable)
        return same + stable, counts

    def sentences(self, rows: list[dict]) -> tuple[list[dict], list[dict], Counter]:
        """The rows that aula does not change, and one row for each sentence of the others. Out: a row with a word that aula does not
        read whole, and a sentence with a form that aula does not write, or with an open word that the old label does not decide."""
        same, new, counts = [], [], Counter()
        for row, (texts, unread) in zip(rows, read([row["text"] for row in rows], self.language), strict=True):
            if unread:
                counts["out: a digit or a sign that aula cannot read"] += 1
                continue
            if texts == [row["text"]]:
                if why := self.why_not(row["text"]):
                    counts[why] += 1
                else:
                    same.append(row)
                continue
            counts["changed"] += 1
            counts["cut in more sentences"] += len(texts) > 1
            for text, ipa in zip(texts, self.carry(texts, row["text"], row["ipa"]), strict=True):
                if why := self.why_not(text):
                    counts[why] += 1
                elif ipa is None:
                    counts["out: no certain label"] += 1
                else:
                    new.append({**row, "text": text, "ipa": ipa, **places(row, ipa)})
        return same, new, counts

    def why_not(self, text: str) -> str | None:
        return "out: a form that aula does not write" if self.never.search(text) else None

    def test(self, rows: list[dict]) -> list[dict]:
        """The rows of a test with the texts of the model."""
        same, new, _ = self.sentences(rows)
        return same + self.stable(new)

    def stable(self, rows: list[dict]) -> list[dict]:
        return [row for row, good in zip(rows, stay((row["text"] for row in rows), self.language), strict=True) if good]

    def refuse(self, rows: list[dict]) -> None:
        refuse((row["text"] for row in rows), self.language)

    @functools.cached_property
    def numbers(self) -> re.Pattern:
        """The words of a number, in the forms of aula."""
        written = [*map(str, (*range(101), *range(200, 1001, 100), 1905, 2000, 10**6, 2 * 10**6, 10**9, 2 * 10**9)), "1.5", "1,5"]
        hours = [f"{n} h" for n in (*range(2, 32), 200, 500)]  # "dos horas", "duas horas"
        said = [" ".join(texts) for texts in inputs(written + hours, self.language)]
        words = {word for text in said[: len(written)] for word in WORD.findall(text)}
        words |= {word for text in said[len(written) :] for word in WORD.findall(text)[:-1]}
        return re.compile(rf"\b(?:{'|'.join(sorted(words, key=len, reverse=True))})\b")

    def once(self, new: list[dict], same: list[dict]) -> tuple[list[dict], int]:
        """`new` without the rows that another row has with other numbers."""
        def key(row: dict) -> str:
            return re.sub(r"0(?:\W+(?:\w{1,3} )?0)+", "0", self.numbers.sub("0", row["text"].lower()))

        seen, out = {key(row) for row in same}, []
        for row in new:
            if (name := key(row)) not in seen:
                seen.add(name)
                out.append(row)
        return out, len(new) - len(out)

    def carry(self, texts: list[str], before: str, ipa: str) -> list[str | None]:
        """The label of each text, which are the sentences of the text `before` with the label `ipa`. None: a word is not certain."""
        labels, words = [self.label(text) for text in texts], set(WORD.findall(before))
        old, new = [self.base(sound) for sound in SOUND.findall(ipa)], []  # new: (sentence, token, sound, or None for an open word)
        for place, found in enumerate(labels):
            open_ = {n for _, n, _ in found.reasons}
            for n, token in enumerate(found.tokens):
                if n in open_:
                    new.append((place, n, None))
                elif token.ipa:
                    new += [(place, n, sound) for sound in SOUND.findall(token.ipa)]
        answers: list[dict[int, str]] = [{} for _ in texts]

        def take(item, sound: str) -> bool:
            """Give the old sound to an open word that can have it, or to a word with more pronunciations than the rules know. A
            word with no known sound takes it when the old text has that word too."""
            place, n, sure = item
            token = labels[place].tokens[n]
            can = self.readings(token.text)
            if sound in can or sure is None and not can and token.text in words:
                answers[place][n] = sound
            return sure is not None or n in answers[place]

        keys = [f"{place} {n}" if sound is None else self.base(sound) for place, n, sound in new]
        for kind, a, b, c, d in SequenceMatcher(None, old, keys, autojunk=False).get_opcodes():
            if kind == "equal":
                continue
            if b - a == d - c:
                for sound, item in zip(old[a:b], new[c:d], strict=True):
                    take(item, sound)
            else:
                while a < b and c < d and new[c][2] is None and take(new[c], old[a]):
                    a, c = a + 1, c + 1
                while a < b and c < d and new[d - 1][2] is None and take(new[d - 1], old[b - 1]):
                    b, d = b - 1, d - 1
        out = []
        for found, given in zip(labels, answers, strict=True):
            done = all(n in given for _, n, _ in found.reasons)
            for n, sound in given.items():
                found.tokens[n].ipa = sound
            out.append(self.settle(found, given).ipa if done else None)
        return out


def places(row: dict, ipa: str) -> dict:
    """The heteronyms of `row` that the label `ipa` has, at their new places."""
    if "heteronyms" not in row:
        return {}
    blocks = SequenceMatcher(None, sounds_of(row["ipa"]), sounds_of(ipa), autojunk=False).get_matching_blocks()
    where = {m.a + n: m.b + n for m in blocks for n in range(m.size)}
    return {"heteronyms": [[word, sound, where[place], *rest] for word, sound, place, *rest in row["heteronyms"] if place in where]}
