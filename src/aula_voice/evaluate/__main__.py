"""The evaluation of the gate (step 5): speech, word error rate, the blind listening test, speed and size.

    uv run --frozen python -m aula_voice.evaluate --aula ../aula --out runs/gate \\
        --systems kokoro tiny-voca-m2=tiny-voca:../tiny-voca/weights/model.onnx \\
                  run0=tiny-voca:runs/run0/model.onnx:voice=0 run1=student:exports/run1.onnx \\
        --tiny-voca ../tiny-voca

A system is `NAME=KIND[:PATH][:voice=N]` (see aula_voice/evaluate/systems.py). The command:

1. writes the test set (every cue of aula's `projects/`) to `<out>/testset.jsonl`, or reads `--testset`;
2. makes each system's speech for each cue in `<out>/audio/<system>/` (a cue already made is kept);
3. measures each system's Whisper word error rate;
4. makes the blind A/B page in `<out>/listen/` and its key in `<out>/listen-key.json`;
5. times each ONNX system against tiny-voca on one WebAssembly thread, and measures fp32 and fp16 sizes;
6. writes `<out>/report.md` and `<out>/results.json`.

Everything runs on the CPU. `--cues N` takes N cues spread over the test set, for a quick run.

The command can stop at any moment and be run again: it keeps each clip, transcript, fp16 file,
speed result and complete listening page that is already made, and makes only what is missing.
"""

import argparse
import datetime
import json
import os
import subprocess
from pathlib import Path

from ..config import LANGUAGE_EN, LANGUAGE_ES, LANGUAGE_PT
from ..data.pins import WHISPER_REPO, WHISPER_REVISION, default_voice
from ..data.screen import NORMALIZATION
from .cues import aula_commit, load_cues, read_cues, spread, write_atomic, write_cues
from .systems import KokoroLabels, TinyVocaFrontend, parse_system, synthesize

# The word error rate gate (the owner's rule): run 1's rate is at most Kokoro's plus 0.5 points,
# measured the same way on the same cues. The rate is the fixed one (the data screen's comparison,
# aula_voice.data.screen), unless --gate-rate says another. The raw rate is always in the report.
GATE_MARGIN = 0.005
RATES = {"fixed": "wer", "raw": "wer_raw", "joined": "wer_joined"}
LABELS = {"fixed": "the fixed rate", "raw": "the raw rate",
          "joined": "the fixed rate with compounds joined"}


def wer_gate(systems: dict, system: str, reference: str | None, rate: str = "fixed") -> dict:
    """The WER gate of `system` against `reference` (Kokoro), on the rate `rate`, with the other
    rates for information."""
    out = {"reference": reference, "rate": rate, "margin": GATE_MARGIN}
    for name, key in RATES.items():
        own = systems[system]["wer"][key]
        limit = systems[reference]["wer"][key] + GATE_MARGIN if reference in systems else None
        out[name] = {"wer": own, "limit": limit, "pass": None if limit is None else own <= limit + 1e-12}
    out["pass"] = out[rate]["pass"]
    return out


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def percent(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def report(r: dict) -> str:
    local = r.get("language") in (LANGUAGE_PT, LANGUAGE_ES)
    raw_name = (
        f"Whisper's basic normalizer (version `{r.get('normalization', '-')}`)"
        if local
        else "Whisper's English normalizer"
    )
    if local:
        testset_line = (
            f"- Test set: {r['testset']['cues']} of {r['testset']['all_cues']} cues "
            "(the validation clips of the set, and the 9 probes)."
        )
    else:
        testset_line = (
            f"- Test set: {r['testset']['cues']} of {r['testset']['all_cues']} cues of aula's `projects/` "
            f"(aula commit `{r['testset']['aula_commit']}`)."
        )
    lines = [
        "# Gate evaluation",
        "",
        f"- Date: {r['date']}. aula-voice commit: `{r['commit']}`.",
        testset_line,
        f"- Whisper: `{r['whisper']}`, greedy. Comparison: the data screen's, version "
        f"`{r.get('normalization', '-')}` (fixed), and {raw_name} alone (raw).",
        "",
        "## Systems",
        "",
        "| System | Spec | SHA-256 | fp32 | fp16 |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for name, s in r["systems"].items():
        size = s.get("size", {})
        fp16 = "-" if size.get("fp16_mb") is None else f"{size['fp16_mb']:.1f} MB"
        if size.get("fp16_error"):
            fp16 = f"failed: {size['fp16_error'][:80]}"
        lines.append(f"| {name} | `{s['spec']}` | `{s['sha256'][:12]}` | {size.get('fp32_mb', 0):.1f} MB | {fp16} |")
    lines += ["", "## Word error rate", "",
              "Errors over all the words of the cues. \"Fixed\" is the data screen's comparison (brackets, "
              f"spelled letters, file dots and names fixed). \"Raw\" is {raw_name} alone. "
              "\"Compounds joined\" also joins two words that make one word of the other text "
              "(\"type script\" and \"typescript\"). The gate: run 1's fixed rate is at most Kokoro's plus "
              "0.5 points (see Gate).", "",
              "| System | WER (fixed) | WER (raw) | WER (compounds joined) | Errors | Words | Cues with errors | Audio |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, s in r["systems"].items():
        w = s["wer"]
        lines.append(f"| {name} | {percent(w['wer'], 2)} | {percent(w.get('wer_raw'), 2)} | "
                     f"{percent(w['wer_joined'], 2)} | {w['errors']} | {w['words']} | "
                     f"{w['cues_with_errors']} of {len(w['cues'])} | {s['audio_seconds'] / 60:.1f} min |")
    for name, s in r["systems"].items():
        worst = sorted(s["wer"]["cues"].items(), key=lambda kv: -kv[1]["errors"] / max(kv[1]["words"], 1))[:5]
        worst = [(cue, row) for cue, row in worst if row["errors"]]
        if worst:
            lines += ["", f"<details><summary>{name}: the worst cues</summary>", ""]
            for cue, row in worst:
                lines.append(f"- `{cue}` ({row['errors']} of {row['words']} words): heard \"{row['heard'][:300]}\"")
            lines += ["", "</details>"]
    if r.get("speed"):
        sp = r["speed"]
        lines += ["", "## Speed", "",
                  f"One WebAssembly thread in headless Chrome ({sp['meta']['chrome']}), median of "
                  f"{sp['meta']['runs']} runs, on {sp['cues']} cues. The ratio is the time per second of audio "
                  f"against `{sp['baseline']}`, the geometric mean over the cues (above 1 is slower).", "",
                  "| System | × real time | Time vs " + sp["baseline"] + " |", "| --- | ---: | ---: |"]
        for name, row in sp["systems"].items():
            lines.append(f"| {name} | {row['x_real_time']:.1f} | {row['vs_baseline']:.2f}× |")
    elif r.get("speed_skipped"):
        lines += ["", "## Speed", "", f"Not measured: {r['speed_skipped']}"]
    if r.get("listen"):
        li = r["listen"]
        lines += ["", "## Blind listening test", "",
                  f"{li['trials']} A/B trials: {li['cues']} cues, each pair of {', '.join(li['systems'])}.", "",
                  f"- The page: `{li['page']}`. Open it from the folder (it works offline and on a phone), "
                  "answer, and save the answers. On a phone, copy the folder to it, or serve the folder on the "
                  f"local network: `python3 -m http.server 8000 -d {Path(li['page']).parent}`.",
                  f"- The key: `{li['key']}`. Keep it away from the listener.",
                  f"- Score: `uv run --frozen python -m aula_voice.evaluate.listen score --key {li['key']} answers-*.json`"]
    gate = r.get("gate")
    if gate:
        w = gate["wer"]
        used = w["rate"]
        label = LABELS

        def line(name):
            row = w[name]
            if row["limit"] is None:
                return f"{percent(row['wer'], 2)} ({label[name]}); no `{w['reference']}` system to compare with"
            verdict = "pass" if row["pass"] else "fail"
            return (f"{percent(row['wer'], 2)} against a limit of {percent(row['limit'], 2)} "
                    f"(`{w['reference']}` plus {100 * w['margin']:.1f} points, {label[name]}): {verdict}")

        lines += ["", "## Gate", "", f"For `{gate['system']}`. The word error rate rule uses {label[used]}.", "",
                  f"- [{'x' if w['pass'] else ' '}] Word error rate at most Kokoro's plus "
                  f"{100 * w['margin']:.1f} points: {line(used)}.",
                  *[f"  - For information, {label[other]}: {line(other)}." for other in RATES if other != used],
                  f"- [ ] Clearly better than `{gate['against']}` in the blind test (the owner scores the answers).",
                  f"- [ ] Speed acceptable to the owner: {gate['speed']}.",
                  "- [ ] The owner listens and confirms."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(prog="python -m aula_voice.evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+", required=True, help="NAME=KIND[:PATH][:voice=N] (see systems.py)")
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--aula", type=Path, help="a clone of aula: its projects/ are the test set")
    source.add_argument("--testset", type=Path, help="a test set written by aula_voice.evaluate.cues")
    parser.add_argument("--cues", type=int, help="only N cues, spread over the test set (a quick run)")
    parser.add_argument("--kokoro", type=Path, default=Path("data/kokoro"), help="the pinned Kokoro files")
    parser.add_argument("--tiny-voca", type=Path, default=os.environ.get("TINY_VOCA") and Path(os.environ["TINY_VOCA"]),
                        help="a clone of tiny-voca with its .venv and weights/phonemizer (its front end)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="for Whisper")
    parser.add_argument("--language", choices=(LANGUAGE_EN, LANGUAGE_PT, LANGUAGE_ES), default=LANGUAGE_EN,
                        help="en-GB uses whisper-small.en and the English normalizer. "
                             "pt-BR uses whisper-small, language pt, and the basic normalizer. "
                             "es-419 uses whisper-small, language es, and the basic normalizer.")
    parser.add_argument("--listen-cues", type=int, default=12, help="cues in the blind test (0: no page)")
    parser.add_argument("--listen-systems", nargs="*", help="systems in the blind test (default: all)")
    parser.add_argument("--listen-seed", type=int, help="for a test only: by default the draw is secret")
    parser.add_argument("--new-listen", action="store_true", help="make a new page even if a complete one exists")
    parser.add_argument("--speed-cues", type=int, default=10, help="cues in the speed check (0: no speed check)")
    parser.add_argument("--speed-baseline", help="the system to compare with (default: the first tiny-voca)")
    parser.add_argument("--chrome", help="the Chrome executable (default /usr/bin/google-chrome)")
    parser.add_argument("--gate", help="the system that must pass the gate (default: run1, if there is one)")
    parser.add_argument("--gate-against", default=None, help="the system it must beat (default: the speed baseline)")
    parser.add_argument("--gate-reference", help="the WER reference (default: the kokoro system)")
    parser.add_argument("--gate-rate", choices=tuple(RATES), default="fixed",
                        help="the WER the gate uses: fixed (the default, the screen's comparison), raw or joined")
    args = parser.parse_args()

    systems = [parse_system(s) for s in args.systems]
    names = [s.name for s in systems]
    if len(set(names)) != len(names):
        raise SystemExit("two systems have the same name")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.aula:
        all_cues = read_cues(args.aula)
        write_cues(all_cues, out / "testset.jsonl")
        commit = aula_commit(args.aula)
    else:
        all_cues = load_cues(args.testset)
        commit = None
    cues = spread(all_cues, args.cues)
    print(f"test set: {len(cues)} of {len(all_cues)} cues", flush=True)

    local = args.language != LANGUAGE_EN
    labels = KokoroLabels(
        args.kokoro, out / "cache" / "kokoro-labels.json",
        language=args.language if local else None,
        voice=default_voice(args.language) if local else None,
    )
    if any(s.kind != "tiny-voca" for s in systems):
        labels.prepare(cues)
    tiny = TinyVocaFrontend(args.tiny_voca, out / "cache" / "tiny-voca-frontend.json")
    if any(s.kind == "tiny-voca" for s in systems):
        tiny.prepare(cues)

    result = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "commit": git_commit(),
              "whisper": f"{WHISPER_REPO}@{WHISPER_REVISION}", "normalization": NORMALIZATION,
              "testset": {"cues": len(cues), "all_cues": len(all_cues), "aula_commit": commit,
                          "ids": [c["id"] for c in cues]},
              "systems": {}}

    # 2. Speech.
    for system in systems:
        index = synthesize(system, cues, out / "audio" / system.name, labels, tiny)
        result["systems"][system.name] = {
            "spec": system.spec, "sha256": index["model_sha256"],
            "audio_seconds": sum(index["cues"][c["id"]]["seconds"] for c in cues),
            "cpu_seconds": sum(index["cues"][c["id"]]["compute_seconds"] for c in cues)}

    # 3. Word error rate.
    from .wer import LongWhisper, score

    whisper = LongWhisper(args.device, language=args.language if local else None)
    result["whisper"] = f"{whisper.repo}@{whisper.revision}"
    result["normalization"] = whisper.normalizer.version
    if local:
        result["language"] = args.language
    for system in systems:
        result["systems"][system.name]["wer"] = score(whisper, cues, out / "audio" / system.name)
        print(f"{system.name}: WER {percent(result['systems'][system.name]['wer']['wer'], 2)}", flush=True)
    del whisper

    # 4. The blind test.
    if args.listen_cues:
        from .listen import make

        listen_systems = args.listen_systems or names
        count = min(args.listen_cues, len(cues))
        key_path, page = out / "listen-key.json", out / "listen"
        old = json.loads(key_path.read_text()) if key_path.exists() else None
        # A complete page (its key is written last) for the same systems is kept: someone may be answering it.
        if (old and not args.new_listen and old["systems"] == listen_systems and (page / "index.html").exists()
                and len({t["cue"] for t in old["trials"].values()}) == count):
            made = {"page": str(page / "index.html"), "key": str(key_path), "cues": count, "trials": len(old["trials"])}
        else:
            made = make(out / "audio", listen_systems, cues, count, page, key_path, seed=args.listen_seed)
        result["listen"] = {**made, "systems": listen_systems}

    # 5. Size and speed.
    from .speed import ratios, sizes, time_systems

    for system in systems:
        path = labels.kokoro_dir / "model.onnx" if system.kind == "kokoro" else system.path
        result["systems"][system.name]["size"] = sizes(system, path, out / "fp16")
    baseline = args.speed_baseline or next((s.name for s in systems if s.kind == "tiny-voca"), None)
    timed = [s for s in systems if s.kind != "kokoro"]
    if not args.speed_cues:
        result["speed_skipped"] = "--speed-cues 0."
    elif baseline is None:
        result["speed_skipped"] = "no tiny-voca system to compare with."
    else:
        speed_cues = spread(cues, args.speed_cues)
        if any(s.kind == "tiny-voca" for s in timed):
            tiny.prepare(speed_cues)
        timing = time_systems(timed, speed_cues, labels, tiny, out / "speed", args.chrome)
        result["speed"] = {"meta": timing["meta"], "baseline": baseline, "cues": len(speed_cues),
                           "systems": ratios(timing, baseline)}

    gate = args.gate or ("run1" if "run1" in names else None)
    if gate:
        against = args.gate_against or baseline or "tiny-voca"
        speed = result.get("speed", {}).get("systems", {}).get(gate)
        reference = args.gate_reference or next((s.name for s in systems if s.kind == "kokoro"), None)
        result["gate"] = {"system": gate, "against": against,
                          "wer": wer_gate(result["systems"], gate, reference, args.gate_rate),
                          "speed": f"{speed['vs_baseline']:.2f}× the time of {baseline}" if speed else "not measured"}

    write_atomic(out / "results.json", json.dumps(result, indent=1, ensure_ascii=False))
    write_atomic(out / "report.md", report(result))
    print(f"wrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
