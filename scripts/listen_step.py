"""Add steps of a run to the listening page from local checkpoints, and measure the pitch stress test.

The page (aula_voice.listen) gets its audio from listen/. `pull` speaks the milestones on Drive. This
script speaks local checkpoints instead, and it also gives the pitch numbers of the stress test (probe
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


def windows(durations):
    """The token of each frame: durations [3, 2] -> [0, 0, 0, 1, 1]."""
    return [token for token, frames in enumerate(durations) for _ in range(frames)]


def pitch_stress(reference, student):
    """The two numbers of the stress test, over all batches of the probe.

    reference: [{"durations": [...], "f0": [Hz per frame]}] (Kokoro; F0 <= 10 Hz is unvoiced).
    student:   [[Hz or None per frame]] (None: an unvoiced frame), with the same frames.

    error: the mean absolute difference in cents on the frames that both call voiced.
    glide: inside each token window, each curve less its own mean over the frames voiced in both;
           the RMS of the student's rest over the RMS of Kokoro's. 1 is Kokoro's movement; less is
           flatter (a level held in each sound, then a jump to the next: the "auto-tune" sound).
    """
    errors, rest_student, rest_kokoro = [], [], []
    for batch, curve in zip(reference, student):
        if len(batch["f0"]) != len(curve) or sum(batch["durations"]) != len(curve):
            raise ValueError("the student curve and Kokoro's do not have the same frames")
        groups = {}
        for frame, (token, kokoro, ours) in enumerate(zip(windows(batch["durations"]), batch["f0"], curve)):
            if voiced(kokoro) and voiced(ours):
                errors.append(abs(cents(ours) - cents(kokoro)))
                groups.setdefault(token, []).append((cents(ours), cents(kokoro)))
        for pairs in groups.values():
            if len(pairs) < MIN_FRAMES:
                continue
            mean_ours = sum(o for o, _ in pairs) / len(pairs)
            mean_kokoro = sum(k for _, k in pairs) / len(pairs)
            rest_student += [o - mean_ours for o, _ in pairs]
            rest_kokoro += [k - mean_kokoro for _, k in pairs]
    if not errors or not rest_kokoro:
        raise ValueError("no frames are voiced in both curves")

    def rms(values):
        return math.sqrt(sum(v * v for v in values) / len(values))

    return {"error_cents": round(sum(errors) / len(errors), 1), "glide": round(rms(rest_student) / rms(rest_kokoro), 3),
            "frames": len(errors)}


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
        _, prosody = model.predict_prosody(frames, frame_mask)
        vowel = model.vowel_tokens[tokens].gather(1, owner) & frame_mask
        on = (prosody[0, :, 1] > 0) | vowel[0]
        # Student.hard_prosody: log(F0 / reference), clamped to [-2, 1.5].
        hz = model.config.pitch_reference_hz * torch.exp(prosody[0, :, 0].float().clamp(-2.0, 1.5))
    return [float(h) if v else None for h, v in zip(hz.tolist(), on.tolist())]


def load_tokens(listen):
    """(probes, {probe id: batches}) from listen/probes.json and listen/probe-tokens.json. Read here, not
    with aula_voice.listen, so that the code of an older branch can run this script."""
    probes = json.loads((listen / "probes.json").read_text(encoding="utf-8"))
    saved = {p["id"]: p for p in json.loads((listen / "probe-tokens.json").read_text(encoding="utf-8"))["probes"]}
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

    probes, tokens = load_tokens(args.listen)
    reference = json.loads((args.listen / "pitch" / "kokoro.json").read_text())["batches"]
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
        curves = [student_curve(model, batch["ids"], ref["durations"]) for batch, ref in zip(tokens[STRESS], reference)]
        rows[step_number] = {"step": step_number, **pitch_stress(reference, curves),
                             "curve": [curve_cents(c) for c in curves]}
        write_rows(rows_path, rows)
        row = rows[step_number]
        print(f"{args.run} {step_number}: {len(missing)} clips, error {row['error_cents']} cents, "
              f"glide {row['glide']}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["kokoro", "step"])
    parser.add_argument("run", nargs="?", help="step: the run name of the page (run1, run5, ...)")
    parser.add_argument("checkpoints", nargs="*", type=Path, help="step: milestone-XXXXXXXX.pt files")
    parser.add_argument("--listen", type=Path, required=True, help="the listen/ folder of aula-voice")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="kokoro: the checkout with data/kokoro")
    parser.add_argument("--force", action="store_true", help="make the pitch rows (not the audio) again")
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
