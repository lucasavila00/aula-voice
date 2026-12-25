"""Add steps of a run to the listening page from local checkpoints, and measure the pitch stress test.

The page (aula_voice.listen) gets its audio from listen/. This script speaks local checkpoints into it,
and it also gives the pitch numbers of the stress test (probe
p0, docs/model.md, "The pitch stress test").

Run it with the code that can load the checkpoint: the checkout of the run's own branch. The script
imports `aula_voice` from that checkout (Config, Student, join_batches, write_flac) and reads and
writes the listen/ folder of this repository. For example, run 4 (the code of PR #68):

    cd /path/to/checkout-of-run-4 && uv run --frozen python /path/to/aula-voice/scripts/listen_step.py \\
        step --listen /path/to/aula-voice/listen run4 runs/pods/run4/milestone-*.pt

Commands:
    kokoro  Kokoro's audio for the probes that have none, and the stress test reference:
            listen/pitch/kokoro.json (Kokoro's durations and F0 curve on p0). Needs Kokoro's F0
            output (aula_voice.data.kokoro, `f0=True`) and ROOT/data/kokoro.
    step    For each checkpoint: the audio of each probe that has no file in
            listen/audio/RUN/step-XXXXXXXX/, and one row of listen/pitch/RUN.jsonl.

A file or a row that is there is not made again (--force makes the rows again). The same checkpoint
gives the same bytes and the same numbers on every run.
"""

import argparse
import json
import math
import sys
from pathlib import Path

STRESS = "p0"  # the probe of the pitch stress test
F0_MIN, F0_MAX = 50.0, 600.0  # the pitch label range (Config.f0_min, Config.f0_max): voiced in the measure
MIN_FRAMES = 3  # a token window with fewer frames that are voiced in both has no movement to measure


def cents(hz, reference=200.0):
    return 1200.0 * math.log2(hz / reference)


def voiced(hz):
    return hz is not None and F0_MIN <= hz <= F0_MAX


def windows_of(durations):
    """The token of each frame: durations [3, 2] -> [0, 0, 0, 1, 1]."""
    return [token for token, frames in enumerate(durations) for _ in range(frames)]


def smooth(values):
    """Each frame gets the value at that frame of a straight line fit to 3 frames (a Savitzky-Golay filter
    of order 1): the frame and its two neighbours (their mean), or at an end, the end frame and the next two.
    A straight rise or fall does not change; a wobble from frame to frame keeps a third of its size."""
    n = len(values)
    if n < 3:
        return list(values)
    first = (5 * values[0] + 2 * values[1] - values[2]) / 6
    last = (5 * values[-1] + 2 * values[-2] - values[-3]) / 6
    return [first, *((values[i - 1] + values[i] + values[i + 1]) / 3 for i in range(1, n - 1)), last]


def stretches(window):
    """The runs of consecutive frames of a window: [(frame, ...), ...] -> [[(frame, ...), ...], ...]."""
    runs = []
    for item in window:
        if runs and item[0] == runs[-1][-1][0] + 1:
            runs[-1].append(item)
        else:
            runs.append([item])
    return runs


def movement(windows):
    """The measures of the pitch movement inside each sound, from the frames that are voiced in both curves.

    windows: one list for each token window: [(frame, student cents, Kokoro cents)] in frame order. A window
    with fewer than MIN_FRAMES frames is left out. Each measure is the student's over Kokoro's, so Kokoro is 1.

    glide:         each curve less its own mean in each window (the rest); the RMS of the rests.
    smooth_glide:  the glide after `smooth` on each run of consecutive frames of a window. It keeps a rise or
                   a fall inside a sound and removes most of a frame-to-frame wobble.
    jitter:        the RMS of the second difference c[i-1] - 2 c[i] + c[i+1] on three consecutive frames of a
                   window. A straight rise or fall has none; a wobble has much. More than 1: more wobble.
    glide_median:  the glide with the median of |rest| in place of the RMS.
    jitter_median: the jitter with the median of |second difference| in place of the RMS.
    The RMS gives most of the weight to the few largest moves; the median forms give each frame one vote.
    """
    rest, smooth_rest, bend = ([], []), ([], []), ([], [])
    for window in windows:
        if len(window) < MIN_FRAMES:
            continue
        runs = stretches(window)
        for side in (0, 1):
            values = [item[1 + side] for item in window]
            smoothed = [v for run in runs for v in smooth([item[1 + side] for item in run])]
            for out, curve in ((rest, values), (smooth_rest, smoothed)):
                mean = sum(curve) / len(curve)
                out[side].extend(v - mean for v in curve)
            for run in runs:
                c = [item[1 + side] for item in run]
                bend[side].extend(c[i - 1] - 2 * c[i] + c[i + 1] for i in range(1, len(c) - 1))
    if not rest[1]:
        raise ValueError("no token window has enough frames that are voiced in both curves")

    def rms(values):
        return math.sqrt(sum(v * v for v in values) / len(values))

    def median(values):
        ordered = sorted(abs(v) for v in values)
        middle = len(ordered) // 2
        return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2

    def ratio(pair, measure):
        return measure(pair[0]) / measure(pair[1]) if pair[1] and measure(pair[1]) else None

    return {"glide": ratio(rest, rms), "smooth_glide": ratio(smooth_rest, rms), "jitter": ratio(bend, rms),
            "glide_median": ratio(rest, median), "jitter_median": ratio(bend, median)}


def pitch_stress(reference, student):
    """The numbers of the stress test, over all batches of the probe.

    reference: [{"durations": [...], "f0": [Hz per frame]}] (Kokoro; F0 <= 10 Hz is unvoiced).
    student:   [[Hz or None per frame]] (None: an unvoiced frame), with the same frames.

    error: the mean absolute difference in cents on the frames that both call voiced.
    glide, smooth_glide, jitter, glide_median, jitter_median: `movement`, on the frames that both call voiced in each token
           window. Glide 1 is Kokoro's movement; less is flatter (a level held in each sound, then a jump to
           the next: the "auto-tune" sound).
    """
    errors, windows = [], []
    for batch, curve in zip(reference, student):
        if len(batch["f0"]) != len(curve) or sum(batch["durations"]) != len(curve):
            raise ValueError("the student curve and Kokoro's do not have the same frames")
        groups = {}
        for frame, (token, kokoro, ours) in enumerate(zip(windows_of(batch["durations"]), batch["f0"], curve)):
            if voiced(kokoro) and voiced(ours):
                errors.append(abs(cents(ours) - cents(kokoro)))
                groups.setdefault(token, []).append((frame, cents(ours), cents(kokoro)))
        windows += groups.values()
    if not errors or not windows:
        raise ValueError("no frames are voiced in both curves")
    measures = movement(windows)
    return {"error_cents": round(sum(errors) / len(errors), 1), "frames": len(errors),
            **{k: None if v is None else round(v, 3) for k, v in measures.items()}}


def curve_cents(curve):
    """A curve as whole cents above 200 Hz, None where it is unvoiced (the page draws it)."""
    return [round(cents(hz)) if voiced(hz) else None for hz in curve]


def student_curve(model, ids, durations):
    """The student's pitch on Kokoro's durations: Hz per frame, None where it is unvoiced. The same
    pitch and voicing that `Student.synthesize` gives its head (the voiced-vowel rule included)."""
    import torch

    tokens = torch.tensor([[0, *ids, 0]])
    lengths, speakers = torch.tensor([tokens.shape[1]]), torch.tensor([0])
    with torch.inference_mode():
        hidden, mask = model.encode(tokens, lengths, speakers)
        frames, frame_mask, _, owner = model.expand(hidden, torch.tensor([durations]), mask, speakers)
        _, prosody = model.predict_prosody(frames, frame_mask, tokens, durations=torch.tensor([durations]), speakers=speakers)
        vowel = model.vowel_tokens[tokens].gather(1, owner) & frame_mask
        on = (prosody[0, :, 1] > 0) | vowel[0]
        # Student.hard_prosody: log(F0 / reference), clamped to [-2, 1.5].
        hz = model.config.pitch_reference_hz * torch.exp(prosody[0, :, 0].float().clamp(-2.0, 1.5))
    return [float(h) if v else None for h, v in zip(hz.tolist(), on.tolist())]


def given_durations(config, ids, durations):
    """Kokoro's durations for a student. A student that learned corrected durations (issue #81,
    Config.duration_labels "own-sound") gets them corrected in the same way, so that each token window
    holds its own sound. The frames, and so the frames of Kokoro's F0 curve, stay the same."""
    if getattr(config, "duration_labels", "kokoro") == "kokoro":
        return list(durations)
    from aula_voice.data.durfix import correct

    return correct([0, *ids, 0], durations).tolist()


def load_tokens(listen, language="en-GB"):
    """(probes, {probe id: batches}) from listen/probes.json and listen/probe-tokens.json (pt-BR: the
    -pt-br files). Read here, not with aula_voice.listen, so that the code of an older branch can run this script."""
    suffix = "-pt-br" if language == "pt-BR" else "-es" if language == "es-419" else ""
    probes = json.loads((listen / f"probes{suffix}.json").read_text(encoding="utf-8"))
    saved = {p["id"]: p for p in json.loads((listen / f"probe-tokens{suffix}.json").read_text(encoding="utf-8"))["probes"]}
    for probe in probes:
        if probe["id"] not in saved or saved[probe["id"]]["text"] != probe["text"]:
            raise ValueError(f"probe {probe['id']}: no token ids for its text in probe-tokens.json")
    return probes, {p["id"]: saved[p["id"]]["batches"] for p in probes}


def read_rows(path):
    if not path.is_file():
        return {}
    return {row["step"]: row for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(rows[step], sort_keys=True) + "\n" for step in sorted(rows)))


def kokoro(args):
    import numpy as np

    from aula_voice import listen
    from aula_voice.config import Config
    from aula_voice.data.kokoro import Kokoro

    probes, tokens = load_tokens(args.listen)
    plain = None
    for probe in probes:
        target = args.listen / "audio" / "kokoro" / f"{probe['id']}.flac"
        if not target.is_file():
            plain = plain or Kokoro(args.root / "data/kokoro", "cpu")
            listen.write_flac(target, listen.join_batches(tokens[probe["id"]], lambda ids: plain(ids, 1.0)[0]),
                              Config().sample_rate)
            print(f"kokoro: {probe['id']}", file=sys.stderr)
    reference = args.listen / "pitch" / "kokoro.json"
    if reference.is_file() and not args.force:
        return
    with_f0 = Kokoro(args.root / "data/kokoro", "cpu", f0=True)
    batches, curves = [], []
    for batch in tokens[STRESS]:
        _, frames = with_f0(batch["ids"], 1.0)
        # The student's frame is half of Kokoro's: its durations are Kokoro's times 2 (data/kokoro.py).
        f0 = [round(float(v), 2) for v in np.asarray(with_f0.last_f0)]
        batches.append({"durations": [int(f) * 2 for f in frames], "f0": f0})
        curves.append(f0)
    out = {"probe": STRESS, "batches": batches, "curve": [curve_cents(c) for c in curves],
           **pitch_stress(batches, [[hz if hz > 10 else None for hz in c] for c in curves])}
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {reference}", file=sys.stderr)


def step(args):
    import torch

    from aula_voice import listen
    from aula_voice.config import Config
    from aula_voice.model import Student

    probes, tokens = load_tokens(args.listen, args.language)
    portuguese = args.language in ("pt-BR", "es-419")
    reference = None if portuguese else json.loads((args.listen / "pitch" / "kokoro.json").read_text())["batches"]
    rows_path = args.listen / "pitch" / f"{args.run}.jsonl"
    rows = read_rows(rows_path)
    torch.set_num_threads(args.threads)
    for checkpoint in sorted(args.checkpoints):
        step_number = int(Path(checkpoint).stem.split("-")[-1])
        if step_number % 10_000:
            continue  # the page has every 10k steps only
        out = args.listen / "audio" / args.run / f"step-{step_number:08d}"
        missing = [p for p in probes if not (out / f"{p['id']}.flac").is_file()]
        if not missing and step_number in rows and not args.force:
            continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = Student(Config.from_dict(state["config"]))
        model.load_state_dict(state["model"])
        model.eval()

        def speak(ids):
            t = torch.tensor([[0, *ids, 0]])
            with torch.inference_mode():
                wave, _, _ = model.synthesize(t, torch.tensor([t.shape[1]]), torch.tensor([0]), speed=1.0)
            return wave[0].float().numpy()

        for probe in missing:
            listen.write_flac(out / f"{probe['id']}.flac", listen.join_batches(tokens[probe["id"]], speak),
                              Config().sample_rate)
        if portuguese:
            print(f"{args.run} {step_number}: {len(missing)} clips", file=sys.stderr)
            continue
        curves = [student_curve(model, batch["ids"], given_durations(model.config, batch["ids"], ref["durations"]))
                  for batch, ref in zip(tokens[STRESS], reference)]
        rows[step_number] = {"step": step_number, **pitch_stress(reference, curves),
                             "curve": [curve_cents(c) for c in curves]}
        write_rows(rows_path, rows)
        row = rows[step_number]
        print(f"{args.run} {step_number}: {len(missing)} clips, error {row['error_cents']} cents, "
              f"glide {row['glide']}, smooth glide {row['smooth_glide']}, jitter {row['jitter']}",
              file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["kokoro", "step"])
    parser.add_argument("run", nargs="?", help="step: the run name of the page (run1, run5, ...)")
    parser.add_argument("checkpoints", nargs="*", type=Path, help="step: milestone-XXXXXXXX.pt files")
    parser.add_argument("--listen", type=Path, required=True, help="the listen/ folder of aula-voice")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="kokoro: the checkout with data/kokoro")
    parser.add_argument("--force", action="store_true", help="make the pitch rows (not the audio) again")
    parser.add_argument("--language", choices=("en-GB", "pt-BR", "es-419"), default="en-GB",
                        help="pt-BR: the nine Portuguese probes (listen/probes-pt-br.json); no pitch rows")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_intermixed_args(argv)
    if args.command == "kokoro":
        kokoro(args)
    else:
        if not args.run or not args.checkpoints:
            parser.error("step needs a run and checkpoints")
        step(args)


if __name__ == "__main__":
    main()
