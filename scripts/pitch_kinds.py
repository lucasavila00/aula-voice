"""The pitch error of a checkpoint by kind of phrase end (issues #143 and #183), on a set's validation clips.

    python scripts/pitch_kinds.py <checkpoint> <set folder> [seeds]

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

A voice that samples (Config.prosody "flow") runs with the seeds 0 to `seeds` - 1, and all count (8 is a good number). Its
contour does not have to be that of the recording, so the second table has the spread (standard deviation) of the step, of the peak and of the level at the end. It also has
the median step: the tracker gives an octave jump in the creak at the end of a statement, and that is most of the teacher's mean.

The third table has the outliers, of the teacher's recordings and of the student. A word at a phrase end is one when it has:
- pitch jump: a step between two voiced frames that is larger than 99.9% of the teacher's;
- energy jump: the same for the energy of two frames;
- flicker: a voiced or an unvoiced part of one or two frames.
`all` is the number for each minute of all the audio. `rough` is the mean change of the step of the pitch from frame to
frame, in semitones, inside voiced parts: a contour with noise on it has more than the teacher.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aula_voice.config import FLOW, Config  # noqa: E402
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


def runs(v):
    """[(start, end)] of the parts of `v` that have one value."""
    edges = np.flatnonzero(np.diff(v.astype(int))) + 1
    return list(zip([0, *edges], [*edges, len(v)]))


class Outliers:
    """The jumps and the flicker of contours (pitch in semitones, voicing, energy in dB)."""

    def __init__(self, teacher):
        self.pitch = np.quantile(np.concatenate([self.steps(p, v) for p, v, _ in teacher]), 0.999)
        self.energy = np.quantile(np.concatenate([np.abs(np.diff(e)) for _, _, e in teacher]), 0.999)

    @staticmethod
    def steps(p, v):
        return np.abs(np.diff(p)) * (v[1:] & v[:-1])

    def places(self, p, v, e):
        """{kind: the frames of the outliers}"""
        inner = runs(v)[1:-1]
        return {"pitch jump": np.flatnonzero(self.steps(p, v) > self.pitch) + 1,
                "energy jump": np.flatnonzero(np.abs(np.diff(e)) > self.energy) + 1,
                "flicker": np.array([a for a, b in inner if b - a <= 2], dtype=int)}


def roughness(p, v):
    whole = v[2:] & v[1:-1] & v[:-2]
    return np.abs(np.diff(p, 2))[whole]


def main(checkpoint, data, seeds=1):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = Config.from_dict(state["config"])
    model = Student(config)
    model.load_state_dict(state["model"])
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    clips = Clips(data, "validation", config, pitch_labels="exact")
    seeds = range(seeds if config.prosody == FLOW else 1)
    loudness = config.energy_scale * 20 / math.log(10)
    rows, teacher = [], []
    speaker = torch.tensor([0], device=device)
    for index, row in enumerate(clips.rows):
        item = clips[index]
        tokens = item["tokens"]
        with torch.inference_mode():
            hidden, mask = model.encode(tokens[None].to(device), torch.tensor([len(tokens)], device=device), speaker)
            frames, frame_mask, _, _ = model.expand(hidden, item["durations"][None].to(device), mask, speaker)
            predictions = [model.predict_prosody(frames, frame_mask, tokens[None], seed)[1][0].float().cpu().numpy() for seed in seeds]
        labels = item["prosody"].numpy()
        teacher.append((labels[:, 0] * ST, labels[:, 1] > 0.5, labels[:, 2] * loudness))
        rows.append((words(tokens.numpy(), item["durations"].numpy()), kind(row["text"]), predictions))
    outliers = Outliers(teacher)
    table = defaultdict(lambda: defaultdict(list))
    odd = {who: defaultdict(lambda: defaultdict(list)) for who in ("teacher", "student")}
    errors, minutes = [], sum(len(v) for _, v, _ in teacher) / 80 / 60
    for (t, v, energy), (marks, text_kind, predictions) in zip(teacher, rows):
        ends = []
        for start, end, mark in marks:
            if mark is None:
                continue
            groups = [ENDS[mark]]
            if text_kind in ("short question", "short statement") and mark in "?.!":
                groups.append("short reply")
            ends.append((start, end, groups))
        contours = [("teacher", t, v, energy, None)]
        for x in predictions:
            contours.append(("student", x[:, 0] * ST, x[:, 1] > 0, x[:, 2] * loudness, 1 / (1 + np.exp(-x[:, 1]))))
        for who, p, voiced, e, probability in contours:
            places = outliers.places(p, voiced, e)
            for name, at in places.items():
                odd[who]["all"][name].append(len(at))
                for start, end, groups in ends:
                    for group in groups:
                        odd[who][group][name].append(bool(((at >= start) & (at < end)).any()))
            odd[who]["all"]["rough"].append(roughness(p, voiced))
            if who == "teacher" or v.sum() < 10:
                continue
            errors.append(np.abs(p - t)[v])
            for start, end, groups in ends:
                idx = np.flatnonzero(v[start:end]) + start
                if len(idx) < 8:
                    continue
                edge, fade = cut(probability, v, start, idx[-1])
                for group in groups:
                    g = table[group]
                    g["mae"].append(np.abs(p[idx] - t[idx]).mean())
                    g["end_t"].append(t[idx][-8:].mean() - t[v].mean())
                    g["end_p"].append(p[idx][-8:].mean() - p[v].mean())
                    g["step_t"].append(np.abs(np.diff(t[idx])).max())
                    g["step_p"].append(np.abs(np.diff(p[idx])).max())
                    g["peak"].append((np.argmax(p[idx]) - np.argmax(t[idx])) * 12.5)
                    g["at_cut"].append(p[idx[-1]] - t[idx[-1]])
                    if edge is not None:
                        g["cut"].append(edge * 12.5)
                    if fade is not None:
                        g["fade"].append(fade * 12.5)
    result = {"checkpoint": str(checkpoint), "step": state.get("step"), "seeds": len(seeds),
              "pitch_mae_st": round(float(np.concatenate(errors).mean()), 3), "ends": {}, "outliers": {}}
    print(f"{Path(checkpoint).name}: validation pitch MAE {result['pitch_mae_st']:.2f} st, seeds {len(seeds)}")
    print(f"{'end':16s} {'n':>5s} {'MAE':>5s} {'end T/P':>13s} {'step T/P':>11s} {'peak ms':>8s} {'at cut':>7s} "
          f"{'cut ms':>7s} {'fade ms':>7s}")
    spread = [f"{'spread':16s} {'median step':>13s} {'step T/P':>13s} {'peak ms':>8s} {'end T/P':>13s}"]
    groups = [g for g in ("statement end", "question end", "exclamation end", "short reply", "comma") if g in table]
    for group in groups:
        g = table[group]
        row = {k: round(float(np.mean(x)), 2) for k, x in g.items()}
        row |= {f"{k}_spread": round(float(np.std(g[k])), 2) for k in ("step_t", "step_p", "peak", "end_t", "end_p")}
        row |= {f"{k}_median": round(float(np.median(g[k])), 2) for k in ("step_t", "step_p")}
        row["n"] = len(g["mae"])
        result["ends"][group] = row
        print(f"{group:16s} {row['n']:5d} {row['mae']:5.2f} {row['end_t']:6.1f} / {row['end_p']:5.1f} "
              f"{row['step_t']:5.2f} / {row['step_p']:4.2f} {row['peak']:8.0f} {row['at_cut']:7.2f} "
              f"{row.get('cut', float('nan')):7.0f} {row.get('fade', float('nan')):7.0f}")
        spread.append(f"{group:16s} {row['step_t_median']:6.2f} / {row['step_p_median']:4.2f} {row['step_t_spread']:6.2f} / {row['step_p_spread']:4.2f} {row['peak_spread']:8.0f} "
                      f"{row['end_t_spread']:6.2f} / {row['end_p_spread']:4.2f}")
    print("\n".join(spread))
    print(f"{'outliers T/P':16s} {'pitch jump':>15s} {'energy jump':>15s} {'flicker':>15s}   "
          f"(over {outliers.pitch:.1f} st, {outliers.energy:.1f} dB)")
    for group in (*groups, "all"):
        values = {who: {name: float(np.mean(x) * 100 if group != "all" else np.sum(x) / minutes / (1 if who == "teacher" else len(seeds)))
                        for name, x in odd[who][group].items() if name != "rough"} for who in odd}
        result["outliers"][group] = values
        unit = "/min" if group == "all" else "%"
        print(f"{group:16s} " + " ".join(f"{values['teacher'][k]:6.1f} / {values['student'][k]:5.1f}{unit}" for k in values["teacher"]))
    rough = [float(np.concatenate(odd[who]["all"]["rough"]).mean()) for who in odd]
    result["rough"] = rough
    print(f"rough T/P {rough[0]:.3f} / {rough[1]:.3f} st")
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
