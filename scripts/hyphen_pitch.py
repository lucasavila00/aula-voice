"""How far the pitch falls from a word to the next one, across a hyphen and across a space (issue #239).

    python scripts/hyphen_pitch.py <set folder with the hyphen> <split> <seeds> <checkpoint>...

The clips are those of the split with a hyphen. A pair is two neighbouring words of four letters or more with no mark between them. The
number is the top of the pitch of the second word minus that of the first, in semitones, on the voiced frames. The voices read
with the teacher's lengths, and the mean of the seeds 0 to `seeds` - 1 is one number for a pair. A checkpoint that did not learn the
hyphen (aula_voice.learn_symbol) gets a space in its place. One that did is there two times: with the hyphen and with the space, so the
difference between these two is what the symbol does. The error is the standard error over the pairs.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

from aula_voice.config import Config
from aula_voice.dataset import Clips
from aula_voice.g2p.choice import WORD
from aula_voice.g2p.front import inputs
from aula_voice.lively import BREAKS
from aula_voice.model import Student
from aula_voice.text import VOCAB

ST = 12 / math.log(2)
HYPHEN, SPACE = VOCAB["-"], VOCAB[" "]


def words(tokens, durations):
    """[(first token, end token, first frame, end frame)] of the words."""
    ends, out, first = np.cumsum(durations), [], None
    for n, token in enumerate(tokens):
        if int(token) in BREAKS:
            if first is not None:
                out.append((first, n, int(ends[first] - durations[first]), int(ends[n - 1])))
            first = None
        elif first is None:
            first = n
    return out


def pairs(text, tokens, durations):
    """[(the token between, frames of the first word, frames of the second)]."""
    written, spoken = WORD.findall(text), words(tokens, durations)
    if len(written) != len(spoken):
        return []
    return [(int(tokens[a[1]]), slice(*a[2:]), slice(*b[2:])) for a, b, first, second in zip(spoken, spoken[1:], written, written[1:])
            if b[0] - a[1] == 1 and int(tokens[a[1]]) in (HYPHEN, SPACE) and min(len(first), len(second)) >= 4]


def fall(pitch, voiced, first, second):
    a, b = pitch[first][voiced[first]], pitch[second][voiced[second]]
    return (b.max() - a.max()) * ST if len(a) and len(b) else np.nan


def main():
    data, split, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    found, clips, chosen = {}, None, []
    for path in sys.argv[4:]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = Student(Config.from_dict(state["config"]))
        model.load_state_dict(state["model"])
        model.eval().to(device)
        if clips is None:
            clips = Clips(data, split, model.config, preload=False, pitch_labels=None)
            chosen = [n for n in range(len(clips)) if (clips[n]["tokens"] == HYPHEN).any()]
            texts = [" ".join(said) for said in inputs([clips.rows[n]["text"] for n in chosen], "en")]
            found["kind"], found["teacher"] = [], []
        name, learned = "/".join(Path(path).parts[-3:]), "learn_symbol" in state
        columns = {name: HYPHEN, f"{name}, with spaces": SPACE} if learned else {name: SPACE}
        first = len(found) == 2
        found |= {column: [] for column in columns}
        for n, text in zip(chosen, texts, strict=True):
            item = clips[n]
            tokens, durations = item["tokens"], item["durations"]
            places = pairs(text, tokens.numpy(), durations.numpy())
            if first:
                pitch, voicing = item["prosody"][:, 0].numpy(), item["prosody"][:, 1].numpy() > 0.5
                found["kind"] += [kind for kind, *_ in places]
                found["teacher"] += [fall(pitch, voicing, a, b) for _, a, b in places]
            for column, symbol in columns.items():
                given = torch.where(tokens == HYPHEN, symbol, tokens)
                with torch.inference_mode():
                    speaker = torch.zeros(1, dtype=torch.long, device=device)
                    hidden, mask = model.encode(given[None].to(device), torch.tensor([len(given)], device=device), speaker)
                    frames, mask, _, _ = model.expand(hidden, durations[None].to(device), mask, speaker)
                    read = [model.predict_prosody(frames, mask, given[None], seed)[1][0].float().cpu().numpy() for seed in range(seeds)]
                found[column] += [np.nanmean([fall(x[:, 0], x[:, 1] > 0, a, b) for x in read]) for _, a, b in places]
    kind = np.array(found.pop("kind"))
    values = {name: np.array(value) for name, value in found.items()}
    good = np.isfinite(np.stack(list(values.values()))).all(0)
    print(f"{split}: {len(chosen)} clips with a hyphen\n| Between the words | Pairs | " + " | ".join(values) + " |")
    for name, token in (("A hyphen", HYPHEN), ("A space", SPACE)):
        rows = good & (kind == token)
        print(f"| {name} | {rows.sum()} | " + " | ".join(
            f"{v[rows].mean():.1f} ± {v[rows].std(ddof=1) / math.sqrt(rows.sum()):.1f} (median {np.median(v[rows]):.1f})" for v in values.values()) + " |")


if __name__ == "__main__":
    main()
