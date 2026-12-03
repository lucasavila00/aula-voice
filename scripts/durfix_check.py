"""Check the corrected durations (issue #81) against a forced aligner, on the clips of issue #70.

scripts/word_lag.py (issue #70) wrote, in its --out folder (runs/lag70): items.jsonl (200 clips of
the shared validation set, with Kokoro's audio and durations), aula.jsonl (the tokens of each word,
from aula's own code) and aligned.jsonl (the word times of the MMS_FA aligner on Kokoro's audio).
This script reads them. It reads the durations with aula's rule before lucasavila00/aula#530 (rule a:
a phoneme is the window of its own token, no shift), so a word time is right only if the durations
put each token on its own sound.

Commands:
    labels   Kokoro's audio, with its own durations (rule a, and rule d of #70 for reference) and with
             the corrected durations of aula_voice.data.durfix (rule a). With --sweep, the table of the
             two constants of the rule (FIRST and DECAY). With --set, also checks that the durations of
             a set made by `python -m aula_voice.data durfix` are the rule's durations.
    student  A checkpoint speaks the same token ids at the clip's own speed (PyTorch, float32), with
             its own durations. The aligner reads its audio (on the GPU when there is one). Rule a for a
             model with corrected durations; rules a and d for a model with Kokoro's durations.

The numbers, in ms (more than 0: late): word starts and ends against the aligner (all words, the first
word's start, the last word's end), and the end of the last real token (the start of the end pad,
where aula cuts the audio: aula#531) against the end of the sound (the last frame no more than 40 dB
below the loudest frame, word_lag.sound_edges). Run it from the aula-voice checkout:

    uv run python scripts/durfix_check.py labels --lag runs/lag70 --sweep --set data/sets/full-012-...
    uv run --group gpu --with 'torchaudio>=2.8,<2.12' python scripts/durfix_check.py student \\
        --lag runs/lag70 --out runs/dur-smoke/lag --checkpoint runs/dur-smoke/milestone-00010000.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from word_lag import HOP, LEAD, RATE, read_wav, sound_edges, write_wav  # noqa: E402

from aula_voice.data.durfix import DECAY, FIRST, correct  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def clips(lag):
    """The Kokoro items at the clip's own speed: (item, word tokens, aligner word times)."""
    items = {i["key"]: i for i in read_jsonl(lag / "items.jsonl")}
    aligned = {a["key"]: a["words"] for a in read_jsonl(lag / "aligned.jsonl")}
    out = []
    for result in read_jsonl(lag / "aula.jsonl"):
        item = items[result["key"]]
        if item["system"] == "kokoro" and item["own_speed"]:
            out.append((item, result["tokens"], aligned[result["key"]]))
    return out


def word_times(tokens, durations, rule="a", first_frames=3):
    """The start and end of each word in seconds from the start of the audio (pads included), or None
    for a word with no token. Rule a: a phoneme is the window of its own token (aula before #530).
    Rule d: the window of the token before it, and the first phoneme starts `first_frames` before the
    first pad ends (aula after #530). Both as aula cuts them: not before LEAD frames before the end of
    the first pad."""
    edges = np.concatenate([[0], np.cumsum(durations)]) * HOP
    head = max(edges[1] - LEAD * HOP, 0)
    out = []
    for first, last in tokens:
        if last < first:
            out.append(None)
            continue
        if rule == "a":
            start, end = edges[first], edges[last + 1]
        else:
            start, end = (edges[first - 1] if first > 1 else edges[1] - first_frames * HOP), edges[last]
        out.append([max(start, head) / RATE, max(end, head) / RATE])
    return out


def measure(entries):
    """entries: (word times, aligner word times, sound edges, durations). The error lists in ms."""
    e = {k: [] for k in ("start", "end", "first_start", "last_end", "inner_start", "inner_end",
                         "first_start_sound", "last_end_sound", "cut_after_sound")}
    for times, aligned, (first_sound, last_sound), durations in entries:
        found = [w for w, t in enumerate(times) if t is not None and aligned[w] is not None]
        for w in found:
            start, end = 1000 * (times[w][0] - aligned[w][0]), 1000 * (times[w][1] - aligned[w][1])
            e["start"].append(start)
            e["end"].append(end)
            if w == found[0]:
                e["first_start"].append(start)
                e["first_start_sound"].append(1000 * (times[w][0] - first_sound))
            if w == found[-1]:
                e["last_end"].append(end)
                e["last_end_sound"].append(1000 * (times[w][1] - last_sound))
            if w not in (found[0], found[-1]):
                e["inner_start"].append(start)
                e["inner_end"].append(end)
        tail = float(np.sum(durations[:-1])) * HOP / RATE  # the start of the end pad: aula's cut
        e["cut_after_sound"].append(1000 * (tail - last_sound))
    return e


def summary(errors):
    out = {}
    for key, values in errors.items():
        v = np.asarray(values)
        out[key] = {"n": len(v), "median": round(float(np.median(v)), 1),
                    "abs_median": round(float(np.median(np.abs(v))), 1),
                    "abs_p90": round(float(np.percentile(np.abs(v), 90)), 1)}
    return out


ROWS = [("start", "All words, start"), ("end", "All words, end"), ("inner_start", "Inner words, start"),
        ("inner_end", "Inner words, end"), ("first_start", "First word, start"), ("last_end", "Last word, end"),
        ("first_start_sound", "First word, start, against the first sound"),
        ("last_end_sound", "Last word, end, against the last sound"),
        ("cut_after_sound", "Last real token's end (aula's cut) after the last sound")]


def table(systems):
    """A markdown table: one row for each measure, median / abs median / abs P90 for each system."""
    names = list(systems)
    lines = ["| Measure | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names)]
    for key, label in ROWS:
        cells = [f"{systems[n][key]['median']:+.0f} / {systems[n][key]['abs_median']:.0f} / "
                 f"{systems[n][key]['abs_p90']:.0f}" for n in names]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\nEach cell: median / median abs / P90 abs, in ms (more than 0: late).\n"


def labels(args):
    data = clips(args.lag)
    edges = {}
    for item, _, _ in data:
        edges[item["key"]] = sound_edges(read_wav(item["wav"]))

    def run(make, rule="a"):
        entries = []
        for item, tokens, aligned in data:
            durations = make(item)
            entries.append((word_times(tokens, durations, rule), aligned, edges[item["key"]], durations))
        return summary(measure(entries))

    kokoro = lambda item: np.asarray(item["durations"])  # noqa: E731
    systems = {"Kokoro's durations, rule a (no shift)": run(kokoro),
               "Kokoro's durations, rule d (aula#530)": run(kokoro, "d"),
               f"Corrected durations, rule a (FIRST {args.first}, DECAY {args.decay})":
                   run(lambda item: correct(item["ids"], item["durations"], args.first, args.decay))}
    report = ["## Labels: Kokoro's audio", "", f"{len(data)} clips.", "", table(systems)]
    if args.sweep:
        lines = ["| FIRST | First word start: median / abs median |", "| ---: | ---: |"]
        for first in range(1, 7):
            s = run(lambda item: correct(item["ids"], item["durations"], first, args.decay))
            lines.append(f"| {first} | {s['first_start']['median']:+.1f} / {s['first_start']['abs_median']:.1f} |")
        report += ["### FIRST (frames)", "", *lines, ""]
        lines = ["| DECAY | Cut after the last sound: median / abs median / abs P90 |", "| ---: | ---: |"]
        for decay in range(0, 10):
            s = run(lambda item: correct(item["ids"], item["durations"], args.first, decay))
            c = s["cut_after_sound"]
            lines.append(f"| {decay} | {c['median']:+.1f} / {c['abs_median']:.1f} / {c['abs_p90']:.1f} |")
        report += ["### DECAY (frames)", "", *lines, ""]
    if args.set:
        same = checked = 0
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from word_lag import read_set

        rows, arrays = read_set(args.set)
        for item, _, _ in data:
            row = rows[item["clip"]]
            stored = np.asarray(arrays[row["shard"]]["durations"][slice(*row["tokens"])])
            same += np.array_equal(stored, correct(item["ids"], item["durations"], args.first, args.decay))
            checked += 1
        report += [f"The set {args.set}: {same} of {checked} clips have the rule's durations.", ""]
    text = "\n".join(report)
    print(text)
    if args.report:
        Path(args.report).write_text(text)


def student(args):
    import torch

    from aula_voice.config import Config
    from aula_voice.model import Student

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    model = Student(config)
    model.load_state_dict(state["model"])
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    data = clips(args.lag)
    items, durations = [], {}
    for item, _, _ in data:
        wav = args.out / f"{item['clip']}@{item['speed']:g}.wav"
        t = torch.tensor([item["ids"]])
        with torch.inference_mode():
            wave, _, frames = model.synthesize(t, torch.tensor([t.shape[1]]), torch.tensor([0]), speed=item["speed"])
        write_wav(wav, wave[0].float().numpy())
        durations[item["key"]] = frames[0].long().numpy()
        items.append({**item, "wav": str(wav)})
    (args.out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    if not (args.out / "aligned.jsonl").is_file() or args.align:
        from word_lag import align

        align(argparse.Namespace(out=args.out))
    aligned = {a["key"]: a["words"] for a in read_jsonl(args.out / "aligned.jsonl")}
    rules = ["a"] if config.duration_labels == "own-sound" else ["a", "d"]
    systems = {}
    for rule in rules:
        entries = []
        for (item, tokens, _), fresh in zip(data, items):
            entries.append((word_times(tokens, durations[item["key"]], rule), aligned[item["key"]],
                            sound_edges(read_wav(fresh["wav"])), durations[item["key"]]))
        systems[f"{args.name}, rule {rule}"] = summary(measure(entries))
    text = "\n".join([f"## Student: {args.checkpoint} (step {state['step']}, duration labels "
                      f"{config.duration_labels})", "", table(systems)])
    print(text)
    (args.out / "summary.json").write_text(json.dumps(systems, indent=1))
    if args.report:
        Path(args.report).write_text(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("labels", "student"))
    parser.add_argument("--lag", type=Path, required=True, help="the --out folder of scripts/word_lag.py")
    parser.add_argument("--first", type=int, default=FIRST)
    parser.add_argument("--decay", type=int, default=DECAY)
    parser.add_argument("--sweep", action="store_true", help="labels: the table of FIRST and DECAY")
    parser.add_argument("--set", type=Path, help="labels: a set made by durfix, to check its durations")
    parser.add_argument("--checkpoint", type=Path, help="student: a checkpoint (milestone-*.pt)")
    parser.add_argument("--out", type=Path, help="student: the folder for its audio and the aligner's times")
    parser.add_argument("--name", default="student", help="student: its name in the table")
    parser.add_argument("--align", action="store_true", help="student: run the aligner again")
    parser.add_argument("--report", type=Path, help="also write the tables to this file")
    args = parser.parse_args(argv)
    if args.command == "student" and (not args.checkpoint or not args.out):
        parser.error("student needs --checkpoint and --out")
    (labels if args.command == "labels" else student)(args)


if __name__ == "__main__":
    main()
