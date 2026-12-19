"""The pitch error of a checkpoint by kind of phrase end (issues #143 and #183), on a set's validation clips.

    python scripts/pitch_kinds.py <checkpoint> <set folder>

The student runs on the teacher's durations, so its frames line up with the labels, and predicts its own pitch.
Each word before a mark (`.`, `?`, `!`, `,`) is a phrase end; the kind of the text (`text_kinds.kind`) is kept
too. For each kind of end the table gives:
- MAE: the mean pitch error on the voiced frames of the word, in semitones;
- end T/P: the level of the last 8 voiced frames, against the clip's mean (teacher / student);
- step T/P: the largest frame-to-frame step in the word, semitones per 12.5 ms frame (teacher / student);
- peak: when the student's highest frame in the word comes against the teacher's, in ms (negative: early);
- at cut: the student's pitch at the teacher's last voiced frame of the word, minus the teacher's, in semitones;
- cut: where the student's voicing probability falls through 0.5 after the word, minus where the teacher's
  voicing ends, in ms (positive: late);
- fade: the time the student's voicing probability takes to fall from 0.9 to 0.1 there, in ms (the teacher: 0).
A per-frame L1 loss gives early, slow moves at phrase ends: steps of about 1.7 against the teacher's 4.5.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aula_voice.config import Config  # noqa: E402
from aula_voice.dataset import Clips  # noqa: E402
from aula_voice.model import Student  # noqa: E402
from aula_voice.text import VOCAB  # noqa: E402
from text_kinds import kind  # noqa: E402

ST = 12 / math.log(2)
SYMBOL = {v: k for k, v in VOCAB.items()}
BREAK = set("$;:,.!?—…\"()“” ")
ENDS = {".": "statement end", "?": "question end", "!": "exclamation end", ",": "comma"}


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


def fall(probability, level, start, stop):
    """The fractional frame where `probability` last falls through `level` in [start, stop), or None."""
    for i in range(stop - 1, start, -1):
        a, b = probability[i - 1], probability[i]
        if a >= level > b:
            return i - 1 + (a - level) / (a - b)
    return None


def cut(probability, v, start, last):
    """(cut, fade) in frames at the end of a word whose teacher voicing ends at frame `last`: the student's
    0.5 crossing minus the teacher's edge (last + 0.5), and the time from 0.9 to 0.1. The search stops where
    the teacher's voicing comes back, at most 24 frames (300 ms) after the edge."""
    after = np.flatnonzero(v[last + 1:last + 25])
    stop = last + 1 + (after[0] if len(after) else min(24, len(v) - last - 1))
    half = fall(probability, 0.5, start, stop)
    high, low = fall(probability, 0.9, start, stop), fall(probability, 0.1, start, stop)
    edge = None if half is None else half - (last + 0.5)
    fade = None if high is None or low is None or low < high else low - high
    return edge, fade


def main(checkpoint, data):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = Config.from_dict(state["config"])
    model = Student(config)
    model.load_state_dict(state["model"])
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    clips = Clips(data, "validation", config, pitch_labels="exact")
    table = defaultdict(lambda: defaultdict(list))
    errors = []
    speaker = torch.tensor([0], device=device)
    for index, row in enumerate(clips.rows):
        item = clips[index]
        tokens = item["tokens"]
        with torch.inference_mode():
            hidden, mask = model.encode(tokens[None].to(device), torch.tensor([len(tokens)], device=device), speaker)
            frames, frame_mask, _, _ = model.expand(hidden, item["durations"][None].to(device), mask, speaker)
            _, prediction = model.predict_prosody(frames, frame_mask)
        t = item["prosody"][:, 0].numpy() * ST
        p = prediction[0, :, 0].float().cpu().numpy() * ST
        probability = torch.sigmoid(prediction[0, :, 1].float()).cpu().numpy()
        v = item["prosody"][:, 1].numpy() > 0.5
        if v.sum() < 10:
            continue
        errors.append(np.abs(p - t)[v])
        text_kind = kind(row["text"])
        for start, end, mark in words(tokens.numpy(), item["durations"].numpy()):
            if mark is None:
                continue
            idx = np.flatnonzero(v[start:end]) + start
            if len(idx) < 8:
                continue
            groups = [ENDS[mark]]
            if text_kind in ("short question", "short statement") and mark in "?.!":
                groups.append("short reply")
            for group in groups:
                g = table[group]
                g["mae"].append(np.abs(p[idx] - t[idx]).mean())
                g["end_t"].append(t[idx][-8:].mean() - t[v].mean())
                g["end_p"].append(p[idx][-8:].mean() - p[v].mean())
                g["step_t"].append(np.abs(np.diff(t[idx])).max())
                g["step_p"].append(np.abs(np.diff(p[idx])).max())
                g["peak"].append((np.argmax(p[idx]) - np.argmax(t[idx])) * 12.5)
                g["at_cut"].append(p[idx[-1]] - t[idx[-1]])
                edge, fade = cut(probability, v, start, idx[-1])
                if edge is not None:
                    g["cut"].append(edge * 12.5)
                if fade is not None:
                    g["fade"].append(fade * 12.5)
    result = {"checkpoint": str(checkpoint), "step": state.get("step"),
              "pitch_mae_st": round(float(np.concatenate(errors).mean()), 3), "ends": {}}
    print(f"{Path(checkpoint).name}: validation pitch MAE {result['pitch_mae_st']:.2f} st")
    print(f"{'end':16s} {'n':>5s} {'MAE':>5s} {'end T/P':>13s} {'step T/P':>11s} {'peak ms':>8s} {'at cut':>7s} "
          f"{'cut ms':>7s} {'fade ms':>7s}")
    for group in ("statement end", "question end", "exclamation end", "short reply", "comma"):
        g = table.get(group)
        if not g:
            continue
        row = {k: round(float(np.mean(x)), 2) for k, x in g.items()}
        row["n"] = len(g["mae"])
        result["ends"][group] = row
        print(f"{group:16s} {row['n']:5d} {row['mae']:5.2f} {row['end_t']:6.1f} / {row['end_p']:5.1f} "
              f"{row['step_t']:5.2f} / {row['step_p']:4.2f} {row['peak']:8.0f} {row['at_cut']:7.2f} "
              f"{row.get('cut', float('nan')):7.0f} {row.get('fade', float('nan')):7.0f}")
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
