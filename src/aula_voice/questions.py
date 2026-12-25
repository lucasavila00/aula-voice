"""The questions of a text, their kinds, and the clips where a question falls that must not (issue #184).

George's teacher lets most yes/no questions fall ("Is it ready?"). A voice that samples copies how often he does it, and
sounds flat. `python -m aula_voice.learn_flow --without-falling-questions` trains without those clips. The set does not change.
"""

import math
import re

import numpy as np

from .text import VOCAB

SEMITONES = 12 / math.log(2)
SYMBOL = {v: k for k, v in VOCAB.items()}
BREAK = set("$;:,.!?—…\"()“” ")
ENDS = {".": "statement end", "?": "question end", "!": "exclamation end", ",": "comma"}

WH = set("what who whom whose where when why how which what's who's where's when's why's how's".split())
LEAD = set("and but so then well oh now or ah at by for from in of on to with".split())
AUX = set("is are was were am do does did have has had can could will would shall should may might must isn't aren't wasn't weren't "
          "don't doesn't didn't haven't hasn't hadn't can't couldn't won't wouldn't shouldn't mustn't ain't".split())
TAG = re.compile(r"(?:[a-z']+(?: not)? (?:it|he|she|they|we|you|i|there|that|this|one)|right|yes|no|eh|okay|ok|you know|"
                 r"isn't that so|wouldn't you say|don't you think)")
FALLS = 3.0   # semitones
LEFT_OUT = ("yes/no", "one word", "other")   # the kinds that must not fall
KINDS = ("yes/no", "one word", "other", "tag", "question word")


def words(tokens, durations):
    """[(start frame, end frame, the mark after the word or None)]."""
    ends = np.cumsum(durations)
    out, current = [], None
    for i, token in enumerate(tokens):
        s = SYMBOL[int(token)]
        if s in BREAK:
            if current:
                out.append(current)
                current = None
            if s in ENDS and out and out[-1][2] is None:
                out[-1][2] = s
            continue
        start = int(ends[i] - durations[i])
        current = [start, int(ends[i]), None] if current is None else [current[0], int(ends[i]), None]
    if current:
        out.append(current)
    return out


def kinds(text):
    """The kind of each question of a text, one for each `?`: one of KINDS."""
    out = []
    for mark in re.finditer(r"\?+", text):
        clause = re.split(r"[.!?:;\"“”—]|-(?=[A-Z])", text[:mark.start()].rstrip("\"“” "))[-1].replace("’", "'").lower()
        parts = [p for p in (re.findall(r"[a-z0-9'-]+", part) for part in clause.split(",")) if p]
        if sum(map(len, parts)) < 2:
            out.append("one word")
            continue
        last = " ".join(parts[-1])
        if len(parts) > 1 and TAG.fullmatch(last) and (parts[-1][0] in AUX or " " not in last or last == "you know"):
            out.append("tag")
            continue
        for part in reversed(parts):   # "My friend, what is it?", "What is it, my friend?"
            while len(part) > 1 and part[0] in LEAD:
                part = part[1:]
            if part[0] in WH or part[0] in AUX:
                out.append("question word" if part[0] in WH else "yes/no")
                break
        else:
            out.append("other")
    return out


def end_move(pitch, voiced):
    """The end of a word in semitones: (the rise from its lowest point to the end, the fall from its highest point to the end,
    the level of the end). The end is the median of the last 5 voiced frames. None for a word with fewer than 6."""
    pitch = pitch[voiced] * SEMITONES
    if len(pitch) < 6:
        return None
    end = float(np.median(pitch[-5:]))
    return end - float(pitch.min()), float(pitch.max()) - end, end


def questions(text, tokens, durations):
    """[(kind, start frame, end frame)] of the last word of each question. Empty when the marks of the text are not those of
    the tokens."""
    marked = [w for w in words(tokens, durations) if w[2] == "?"]
    found = kinds(text)
    return [(kind, *word[:2]) for kind, word in zip(found, marked)] if len(found) == len(marked) else []


def falling(clips):
    """(the rows of the clips where a question of LEFT_OUT falls by FALLS or more, {kind: (questions, those that fall)})."""
    out, count = [], {kind: [0, 0] for kind in KINDS}
    for i, row in enumerate(clips.rows):
        if "?" not in row["text"]:
            continue
        item = clips[i]
        prosody, bad = item["prosody"].numpy(), False
        for kind, start, stop in questions(row["text"], item["tokens"].numpy(), item["durations"].numpy()):
            move = end_move(prosody[start:stop, 0], prosody[start:stop, 1] > 0.5)
            falls = move is not None and move[1] >= FALLS
            count[kind][0] += 1
            count[kind][1] += falls
            bad |= falls and kind in LEFT_OUT
        if bad:
            out.append(i)
    return out, {kind: tuple(n) for kind, n in count.items()}
