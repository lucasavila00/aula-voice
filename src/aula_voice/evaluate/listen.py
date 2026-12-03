"""The blind A/B listening test.

    uv run --frozen python -m aula_voice.evaluate.listen make --audio runs/eval/audio --systems tiny-voca-m2 run0 run1 kokoro \\
        --testset runs/eval/testset.jsonl --cues 12 --page runs/eval/listen --key runs/eval/listen-key.json
    uv run --frozen python -m aula_voice.evaluate.listen score --key runs/eval/listen-key.json answers.json

`make` picks cues at random and makes a trial for each pair of systems on each cue. The two sides of
a trial and the order of the trials are random. The page folder has `index.html` and the audio files,
with random names: nothing in the folder tells which system made a clip. The key, which tells it, is
written to another place. Do not open the key before the answers are in.

All clips are set to the same loudness (the same RMS, peaks below 0.99), so that loudness does not
decide a preference.

The page works from a local folder (file://), without a network, and on a phone. It keeps the answers
in the browser, and gives them as a JSON file (a download, or text to copy).

`score` reads one or more answer files and the key, and prints, for each pair of systems, how often
each one was preferred, with a two-sided exact binomial (sign) test. "No preference" answers are
counted but are not in the test.
"""

import argparse
import itertools
import json
import math
import random
import secrets
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from .cues import load_cues, write_atomic

TEMPLATE = Path(__file__).with_name("listen.html")
TARGET_RMS = 10 ** (-23 / 20)
PEAK = 0.99


def level(audio: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if len(audio) else 0.0
    if rms == 0:
        return audio
    out = audio * (TARGET_RMS / rms)
    loudest = float(np.abs(out).max())
    return out * (PEAK / loudest) if loudest > PEAK else out


def make(audio: Path, systems: list[str], cues: list[dict], count: int, page: Path, key: Path,
         pairs: list[tuple[str, str]] | None = None, seed: int | None = None) -> dict:
    """The page in `page` and its key in `key`. `audio/<system>/index.json` lists each system's clips."""
    if key.resolve().is_relative_to(page.resolve()):
        raise ValueError("the key must not be inside the page folder")
    seed = secrets.randbits(64) if seed is None else seed
    rng = random.Random(seed)
    indexes = {s: json.loads((audio / s / "index.json").read_text())["cues"] for s in systems}
    usable = [c for c in cues if all(c["id"] in indexes[s] for s in systems)]
    if len(usable) < count:
        raise ValueError(f"only {len(usable)} cues have audio from every system; asked for {count}")
    chosen = sorted(rng.sample(usable, count), key=lambda c: c["id"])
    pairs = pairs or list(itertools.combinations(systems, 2))
    if page.exists():
        shutil.rmtree(page)
    (page / "audio").mkdir(parents=True)
    clips = {}  # (system, cue id) -> file name in the page folder
    files = {}  # file name -> {system, cue}
    for cue in chosen:
        for system in sorted({s for pair in pairs for s in pair}):
            name = "%016x.wav" % rng.getrandbits(64)
            wave, rate = sf.read(audio / system / indexes[system][cue["id"]]["file"], dtype="float32")
            sf.write(page / "audio" / name, level(wave), rate, subtype="PCM_16")
            clips[(system, cue["id"])] = name
            files[name] = {"system": system, "cue": cue["id"]}
    trials = []
    for cue in chosen:
        for x, y in pairs:
            a, b = (x, y) if rng.random() < 0.5 else (y, x)
            trials.append({"cue": cue["id"], "text": cue["text"], "a": a, "b": b})
    rng.shuffle(trials)
    test_id = "%012x" % rng.getrandbits(48)
    public = {"id": test_id, "trials": [
        {"id": f"t{n + 1:03d}", "text": t["text"], "a": f"audio/{clips[(t['a'], t['cue'])]}",
         "b": f"audio/{clips[(t['b'], t['cue'])]}"} for n, t in enumerate(trials)]}
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*TEST*/null", json.dumps(public, ensure_ascii=False))
    write_atomic(page / "index.html", html)
    secret = {"id": test_id, "seed": seed, "systems": systems, "pairs": pairs, "files": files,
              "trials": {f"t{n + 1:03d}": {"cue": t["cue"], "a": t["a"], "b": t["b"]} for n, t in enumerate(trials)}}
    # The key is written last: with a key, the page is complete.
    write_atomic(key, json.dumps(secret, indent=1))
    return {"page": str(page / "index.html"), "key": str(key), "cues": len(chosen), "trials": len(trials)}


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test of `wins` against `losses` with p = 1/2."""
    n = wins + losses
    if n == 0:
        return 1.0
    low = min(wins, losses)
    tail = sum(math.comb(n, k) for k in range(low + 1)) / 2**n
    return min(1.0, 2 * tail)


def score(key: dict, answers: list[dict]) -> dict:
    """For each pair of systems: the wins of each side, the ties, and the sign test."""
    table = {tuple(p): {"first": 0, "second": 0, "same": 0} for p in key["pairs"]}
    systems = {s: {"wins": 0, "losses": 0, "same": 0} for s in key["systems"]}
    answered = 0
    for sheet in answers:
        if sheet.get("id") != key["id"]:
            raise ValueError(f"answers for test {sheet.get('id')}, but the key is for test {key['id']}")
        for trial_id, choice in sheet["answers"].items():
            trial = key["trials"][trial_id]
            pair = next(p for p in table if set(p) == {trial["a"], trial["b"]})
            answered += 1
            if choice == "same":
                table[pair]["same"] += 1
                systems[trial["a"]]["same"] += 1
                systems[trial["b"]]["same"] += 1
                continue
            winner = trial["a"] if choice == "A" else trial["b"]
            loser = trial["b"] if choice == "A" else trial["a"]
            table[pair]["first" if winner == pair[0] else "second"] += 1
            systems[winner]["wins"] += 1
            systems[loser]["losses"] += 1
    rows = []
    for (x, y), c in table.items():
        decided = c["first"] + c["second"]
        rows.append({"x": x, "y": y, "x_wins": c["first"], "y_wins": c["second"], "same": c["same"],
                     "x_preferred": c["first"] / decided if decided else None, "p": sign_test(c["first"], c["second"])})
    return {"answered": answered, "trials": len(key["trials"]), "pairs": rows, "systems": systems}


def markdown(result: dict) -> str:
    lines = [f"Answered: {result['answered']} of {result['trials']} trials.", "",
             "| X | Y | X preferred | Y preferred | No preference | X share | p (sign test) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in result["pairs"]:
        share = "-" if r["x_preferred"] is None else f"{100 * r['x_preferred']:.0f}%"
        mark = " *" if r["p"] < 0.05 else ""
        lines.append(f"| {r['x']} | {r['y']} | {r['x_wins']} | {r['y_wins']} | {r['same']} | {share} | "
                     f"{r['p']:.3g}{mark} |")
    lines += ["", "\\* p < 0.05: the preference is significant.", "",
              "| System | Preferred | Not preferred | No preference | Win share |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, s in result["systems"].items():
        decided = s["wins"] + s["losses"]
        share = f"{100 * s['wins'] / decided:.0f}%" if decided else "-"
        lines.append(f"| {name} | {s['wins']} | {s['losses']} | {s['same']} | {share} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(prog="python -m aula_voice.evaluate.listen", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("make", help="make the page and its key")
    m.add_argument("--audio", type=Path, required=True, help="the folder with a subfolder of audio per system")
    m.add_argument("--systems", nargs="+", required=True, help="system names (subfolders of --audio)")
    m.add_argument("--testset", type=Path, required=True)
    m.add_argument("--cues", type=int, default=12)
    m.add_argument("--pairs", nargs="*", help="pairs as X:Y (default: every pair)")
    m.add_argument("--page", type=Path, required=True)
    m.add_argument("--key", type=Path, required=True)
    m.add_argument("--seed", type=int, help="for a test only: by default the draw is secret")
    s = commands.add_parser("score", help="score the answers against the key")
    s.add_argument("--key", type=Path, required=True)
    s.add_argument("answers", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "make":
        pairs = [tuple(p.split(":")) for p in args.pairs] if args.pairs else None
        print(json.dumps(make(args.audio, args.systems, load_cues(args.testset), args.cues, args.page, args.key,
                              pairs, args.seed)))
    else:
        key = json.loads(args.key.read_text())
        print(markdown(score(key, [json.loads(p.read_text()) for p in args.answers])))


if __name__ == "__main__":
    main()
