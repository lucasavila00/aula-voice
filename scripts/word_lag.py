"""Are aula's word times late? Issue #70: Kokoro's token durations seem one token late against its
audio, and aula times each word from these durations.

This script compares the word times that aula gives with the word times of a forced aligner that
does not use the durations: torchaudio's MMS_FA (wav2vec2, CTC), on the GPU.

The clips: the shared validation set of scripts/shared_eval.py (419 clips, fingerprint
14de4020bbb138f4), less the clips that the aligner cannot read (a digit, or a letter outside a to z)
and the clips that aula does not read as one batch with the same phonemes. The first 200 of the rest.

The items, each with its audio and its token durations:
- kokoro: Kokoro's audio and durations from the data set, at the clip's own speed (1.0, or 0.9).
- kokoro@S: Kokoro (data/kokoro, ONNX on the CPU) again on the first 100 clips, at speed S.
- student@S: the aula-voice model that aula pins (its .avw file, on aula's engine), on the same token
  ids, at speed S (S = the clip's own speed, and the other speeds).

scripts/word_lag.mjs (Node, on an aula checkout) gives the word times of aula's own code, and the
tokens of each word. This script makes the times of each rule from these tokens:
- a, aula now: a phoneme is the window of its own token.
- b, one token earlier: a phoneme is the window of the token before it. The first phoneme then
  starts in the first pad; it cannot start before aula's cut (LEAD frames before the end of the pad).
- c, a fixed time earlier: rule a less C ms (the best C for Kokoro at speed 1), not before the cut.
- d, rule b, but the first phoneme starts K frames before the first pad ends (the best K for Kokoro at
  speed 1). This is the rule of aula after lucasavila00/aula#530.
It checks that rule a is aula's own times (and aula's timeAulaVoice) on every word.

The error of a word edge: the rule's time less the aligner's time (more than 0: late). All times are
from the start of the model's audio, the pads included. For the first word's start and the last
word's end, a second reference that uses no model: the edges of the sound (frames 40 dB below the
loudest frame, or louder).

Run it from the aula-voice checkout with the GPU group, and torchaudio:

    uv run --group gpu --with 'torchaudio>=2.8,<2.12' python scripts/word_lag.py \\
        --sets data/sets --kokoro data/kokoro --out runs/lag70 \\
        --aula /path/to/aula --avw ~/.cache/aula/models/aula-voice/v0.1.3/aula-voice.avw

Outputs in --out: items.jsonl, aula.jsonl, aligned.jsonl, words.jsonl (one row for each word and
item), report.md (the tables) and the audio (kokoro/, student/).
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

RATE = 24_000
HOP = 300
LEAD = 16
SHARED_SET = "14de4020bbb138f4"
SETS = ("full", "full-rmvpe", "full-011-kokoro-f0", "full-011-kokoro-f0-phonevoice")
MAX_TOKENS = 250
CLIPS = 200
SPEED_CLIPS = 100
SPEEDS = (0.8, 1.2)
OFFSETS_MS = range(0, 101, 5)
FIRST_FRAMES = 4
FIRST_SWEEP = range(0, 11)
# Words that the aligner reads: a to z and the apostrophe, after the marks are taken away.
MARKS = re.compile(r"[\s.,;:!?\"“”‘()\[\]—–-]")


def read_set(root):
    """The kept validation rows of one set, in shard order, and its shard arrays (memory-mapped)."""
    manifest = json.loads((root / "manifest.json").read_text())
    excluded = set(manifest["excluded_ids"])
    rows, arrays = {}, {}
    for number, name in enumerate(manifest["shard_dirs"]):
        directory = root / name
        for line in (directory / "rows.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line) if line else None
            if row and row["kept"] and row["split"] == "validation" and row["id"] not in excluded:
                rows[row["id"]] = {**row, "shard": number}
                if number not in arrays:
                    arrays[number] = {k: np.load(directory / f"{k}.npy", mmap_mode="r")
                                      for k in ("audio", "ids", "durations")}
    return rows, arrays


def raw(rows, arrays, clip_id):
    row = rows[clip_id]
    a = arrays[row["shard"]]
    return (row["text"], np.asarray(a["ids"][slice(*row["tokens"])]),
            np.asarray(a["durations"][slice(*row["tokens"])]), np.asarray(a["audio"][slice(*row["audio"])]))


def shared_clips(sets):
    """The shared validation set of shared_eval.py: (rows and arrays of `full`, the clip ids)."""
    opened = {name: read_set(sets / name) for name in SETS}
    shared = []
    for clip_id in opened["full"][0]:
        text, ids, durations, audio = raw(*opened["full"], clip_id)
        same = True
        for name in SETS[1:]:
            rows, arrays = opened[name]
            if clip_id not in rows:
                same = False
                break
            t, i2, d2, a2 = raw(rows, arrays, clip_id)
            if (t != text or not np.array_equal(i2, ids) or not np.array_equal(d2, durations)
                    or a2.dtype != audio.dtype or a2.tobytes() != audio.tobytes()):
                same = False
                break
        if same:
            shared.append(clip_id)
    return opened["full"], shared


def aligner_words(text):
    """For each word of `text` (split at spaces, as aula), its letters for the aligner ('' for none),
    or None when the aligner cannot read it."""
    out = []
    for word in text.split():
        letters = MARKS.sub("", word.lower().replace("’", "'"))
        if not re.fullmatch(r"[a-z']*", letters):
            return None
        out.append(letters.strip("'") if letters.strip("'") else "")
    return out


def write_wav(path, audio):
    pcm = np.clip(np.asarray(audio, np.float32), -1, 1)
    pcm = (pcm * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if f.getframerate() != RATE or f.getnchannels() != 1:
            raise ValueError(f"{path}: not mono {RATE} Hz")
        width = f.getsampwidth()
        data = f.readframes(f.getnframes())
    if width == 2:
        return np.frombuffer(data, "<i2").astype(np.float32) / 32767
    if width == 4:
        return np.frombuffer(data, "<f4").astype(np.float32)
    raise ValueError(f"{path}: {width}-byte samples")


def prepare(args):
    """items.jsonl and the audio of Kokoro."""
    (rows, arrays), shared = shared_clips(args.sets)
    digest = hashlib.sha256(json.dumps(shared).encode()).hexdigest()[:16]
    print(f"shared set: {len(shared)} clips ({digest})", file=sys.stderr)
    if digest != SHARED_SET:
        raise SystemExit(f"the shared set is {digest}, not {SHARED_SET}")
    chosen, refused = [], {"aligner": 0, "batch": 0}
    for clip_id in shared:
        row = rows[clip_id]
        if aligner_words(row["text"]) is None:
            refused["aligner"] += 1
        elif len(row["phonemes"]) > MAX_TOKENS:
            refused["batch"] += 1
        else:
            chosen.append(clip_id)
    print(f"refused: {refused}; {len(chosen)} clips left, {min(len(chosen), args.clips)} used", file=sys.stderr)
    chosen = chosen[:args.clips]
    for folder in ("kokoro", "student"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    kokoro = None
    items = []
    for n, clip_id in enumerate(chosen):
        row = rows[clip_id]
        text, ids, durations, audio = raw(rows, arrays, clip_id)
        own = float(row.get("speed", 1.0))
        base = {"clip": clip_id, "text": text, "phonemes": row["phonemes"], "ids": ids.tolist()}
        path = args.out / "kokoro" / f"{clip_id}@{own:g}.wav"
        write_wav(path, audio.astype(np.float32) / 32767 if audio.dtype == np.int16 else audio)
        items.append({**base, "key": f"kokoro/{clip_id}@{own:g}", "system": "kokoro", "speed": own, "own_speed": True,
                      "durations": durations.tolist(), "student": False, "wav": str(path)})
        speeds = [own] + ([s for s in SPEEDS if s != own] if n < args.speed_clips else [])
        for speed in speeds:
            path = args.out / "student" / f"{clip_id}@{speed:g}.wav"
            items.append({**base, "key": f"student/{clip_id}@{speed:g}", "system": "student", "speed": speed,
                          "own_speed": speed == own, "durations": [], "student": True, "wav": str(path)})
        if n < args.speed_clips:
            for speed in SPEEDS:
                if speed == own:
                    continue
                if kokoro is None:
                    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
                    from aula_voice.data.kokoro import Kokoro
                    kokoro = Kokoro(args.kokoro, "cpu")
                audio2, frames = kokoro(ids[1:-1].tolist(), speed)
                path = args.out / "kokoro" / f"{clip_id}@{speed:g}.wav"
                write_wav(path, audio2)
                items.append({**base, "key": f"kokoro/{clip_id}@{speed:g}", "system": "kokoro", "speed": speed,
                              "own_speed": False, "durations": (frames * 2).tolist(), "student": False,
                              "wav": str(path)})
        print(f"\r{n + 1}/{len(chosen)} clips", end="", file=sys.stderr)
    print(file=sys.stderr)
    (args.out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    return {"shared": len(shared), "digest": digest, "refused": refused, "clips": len(chosen)}


def run_aula(args):
    """aula.jsonl: the word times and word tokens of aula's own code (word_lag.mjs)."""
    script = Path(__file__).resolve().parent / "word_lag.mjs"
    with open(args.out / "items.jsonl") as items, open(args.out / "aula.jsonl", "w") as out:
        subprocess.run(["node", str(script), str(args.aula), str(args.avw)], stdin=items, stdout=out, check=True,
                       cwd=args.aula)


def align(args):
    """aligned.jsonl: the aligner's start and end of each word of each item (None: no letters)."""
    import torch
    import torchaudio

    items = [json.loads(line) for line in (args.out / "items.jsonl").read_text().splitlines()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(device).eval()
    tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()
    with open(args.out / "aligned.jsonl", "w") as out:
        for n, item in enumerate(items):
            letters = aligner_words(item["text"])
            audio = torch.from_numpy(read_wav(item["wav"]))[None]
            wave16 = torchaudio.functional.resample(audio, RATE, bundle.sample_rate)
            with torch.inference_mode():
                emission, _ = model(wave16.to(device))
            transcript = [w for w in letters if w]
            spans = aligner(emission[0], tokenizer(transcript))
            seconds = wave16.shape[1] / emission.shape[1] / bundle.sample_rate
            times = iter([[s[0].start * seconds, s[-1].end * seconds] for s in spans])
            out.write(json.dumps({"key": item["key"], "words": [next(times) if w else None for w in letters]}) + "\n")
            print(f"\r{n + 1}/{len(items)} aligned", end="", file=sys.stderr)
    print(file=sys.stderr)


def sound_edges(audio, below_db=40.0, window=240, hop=60):
    """The first and the last sample of the frames no more than `below_db` below the loudest frame."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, window)[::hop]
    db = 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    loud = np.flatnonzero(db >= db.max() - below_db)
    return loud[0] * hop / RATE, (loud[-1] * hop + window) / RATE


def rule_times(rule, tokens, durations, offset_ms=0.0, first_frames=FIRST_FRAMES):
    """The start and end of each word (seconds from the start of the audio, the pads included), from
    the first and last token of each word (an index in the padded ids), or None for a word with no
    token."""
    edges = np.concatenate([[0], np.cumsum(durations)]) * HOP
    head = max(edges[1] - LEAD * HOP, 0)
    out = []
    for first, last in tokens:
        if last < first:
            out.append(None)
            continue
        if rule == "a":
            start, end = edges[first], edges[last + 1]
        elif rule == "b":
            start, end = edges[first - 1], edges[last]
        elif rule == "d":
            start, end = (edges[first - 1] if first > 1 else edges[1] - first_frames * HOP), edges[last]
        elif rule == "c":
            start, end = edges[first] - offset_ms * RATE / 1000, edges[last + 1] - offset_ms * RATE / 1000
        else:
            raise ValueError(rule)
        out.append([max(start, head) / RATE, max(end, head) / RATE])
    return out, head


def word_rows(args):
    """words.jsonl: one row for each word and item, with the times of each rule and of the aligner."""
    items = {i["key"]: i for i in map(json.loads, (args.out / "items.jsonl").read_text().splitlines())}
    aligned = {a["key"]: a for a in map(json.loads, (args.out / "aligned.jsonl").read_text().splitlines())}
    rows, checked, phonemes_differ = [], 0, 0
    for result in map(json.loads, (args.out / "aula.jsonl").read_text().splitlines()):
        item, key = items[result["key"]], result["key"]
        phonemes_differ += not result["same_phonemes"]
        durations = np.asarray(result["durations"])
        times_a, head = rule_times("a", result["tokens"], durations)
        if head != result["head"]:
            raise ValueError(f"{key}: head {head}, aula {result['head']}")
        # Rule a is aula's own times, and aula's timeAulaVoice gives the same.
        for w, (mine, theirs) in enumerate(zip(times_a, result["aula"])):
            if mine is not None and (abs(mine[0] - head / RATE - theirs[0]) > 6e-4
                                     or abs(mine[1] - head / RATE - theirs[1]) > 6e-4):
                raise ValueError(f"{key} word {w}: {mine} - {head / RATE}, aula {theirs}")
            checked += mine is not None
        if "check" in result and result["check"] != result["aula"]:
            raise ValueError(f"{key}: timeAulaVoice gives other word times")
        audio = read_wav(item["wav"])
        first_sound, last_sound = sound_edges(audio)
        rules = {"a": times_a, "b": rule_times("b", result["tokens"], durations)[0]}
        for offset in OFFSETS_MS:
            rules[f"c{offset}"] = rule_times("c", result["tokens"], durations, offset)[0]
        for frames in FIRST_SWEEP:
            rules[f"d{frames}"] = rule_times("d", result["tokens"], durations, first_frames=frames)[0]
        found = [w for w, t in enumerate(times_a) if t is not None and aligned[key]["words"][w] is not None]
        for w in found:
            rows.append({"key": key, "system": item["system"], "speed": item["speed"], "own_speed": item["own_speed"],
                         "word": w, "text": result["words"][w], "first": w == found[0], "last": w == found[-1],
                         "aligner": aligned[key]["words"][w], "sound": [first_sound, last_sound],
                         "tail": result["tail"] / RATE,
                         **{name: times[w] for name, times in rules.items()}})
    (args.out / "words.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows, checked, phonemes_differ


def stats(errors):
    e = np.asarray(errors) * 1000
    return {"n": len(e), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
            "abs_median": float(np.median(np.abs(e))), "abs_p90": float(np.percentile(np.abs(e), 90))}


def errors(rows, rule, edge, reference="aligner"):
    i = 0 if edge == "start" else 1
    if reference == "aligner":
        return [r[rule][i] - r["aligner"][i] for r in rows]
    return [r[rule][i] - r["sound"][i] for r in rows]


def line(cells):
    return "| " + " | ".join(cells) + " |"


def table(title, groups, rules, edges=("start", "end"), reference="aligner"):
    out = [f"### {title}", "", line(["Items", "Rule", "Edge", "Words", "Median", "P90", "Median abs", "P90 abs"]),
           line(["---", "---", "---"] + ["---:"] * 5)]
    for name, rows in groups:
        if not rows:
            continue
        for rule, label in rules:
            for edge in edges:
                s = stats(errors(rows, rule, edge, reference))
                out.append(line([name, label, edge, str(s["n"]), f"{s['median']:+.0f}", f"{s['p90']:+.0f}",
                                 f"{s['abs_median']:.0f}", f"{s['abs_p90']:.0f}"]))
    return "\n".join(out) + "\n"


def report(args, rows, checked, phonemes_differ, prepared):
    def pick(system, speed=None, own=None, where=None):
        return [r for r in rows if r["system"] == system and (speed is None or r["speed"] == speed)
                and (own is None or r["own_speed"] == own) and (where is None or where(r))]

    inner = lambda r: not r["first"] and not r["last"]  # noqa: E731
    kokoro_1 = pick("kokoro", speed=1.0, own=True)
    kokoro_inner = [r for r in kokoro_1 if inner(r)]
    best = min(OFFSETS_MS, key=lambda c: np.mean(np.abs(errors(kokoro_inner, f"c{c}", "start")))
               + np.mean(np.abs(errors(kokoro_inner, f"c{c}", "end"))))
    kokoro_first = [r for r in kokoro_1 if r["first"]]
    first = min(FIRST_SWEEP, key=lambda k: np.mean(np.abs(errors(kokoro_first, f"d{k}", "start"))))
    rules = [("a", "a: aula now"), ("b", "b: one token earlier"), (f"c{best}", f"c: {best} ms earlier"),
             (f"d{first}", f"d: b, first sound {first} frames")]
    out = ["# Word times against a forced aligner (issue #70)", "",
           f"Clips: {prepared.get('clips', '?')} of the shared validation set ({prepared.get('digest', '?')}). "
           f"Rule a was checked against aula's own times on {checked} words. "
           f"Items where aula's phonemizer gives other phonemes than the data set: {phonemes_differ}.",
           "Error in ms: the rule's time less the reference's time (more than 0: late).", ""]
    out.append(table("All words, at the clip's own speed", [
        ("Kokoro", pick("kokoro", own=True)), ("Student", pick("student", own=True))], rules))
    out.append(table("Words that are not first or last, at the clip's own speed", [
        ("Kokoro", pick("kokoro", own=True, where=inner)), ("Student", pick("student", own=True, where=inner))],
        rules))
    out.append(table("First word: start; last word: end (aligner)", [
        ("Kokoro, first", pick("kokoro", own=True, where=lambda r: r["first"])),
        ("Student, first", pick("student", own=True, where=lambda r: r["first"]))], rules, edges=("start",)))
    out.append(table("Last word: end (aligner)", [
        ("Kokoro, last", pick("kokoro", own=True, where=lambda r: r["last"])),
        ("Student, last", pick("student", own=True, where=lambda r: r["last"]))], rules, edges=("end",)))
    out.append(table("First word: start, against the first sound (no model)", [
        ("Kokoro, first", pick("kokoro", own=True, where=lambda r: r["first"])),
        ("Student, first", pick("student", own=True, where=lambda r: r["first"]))], rules, edges=("start",),
        reference="sound"))
    out.append(table("Last word: end, against the last sound (no model)", [
        ("Kokoro, last", pick("kokoro", own=True, where=lambda r: r["last"])),
        ("Student, last", pick("student", own=True, where=lambda r: r["last"]))], rules, edges=("end",),
        reference="sound"))
    speed_groups = []
    for system in ("kokoro", "student"):
        for speed in sorted({r["speed"] for r in rows}):
            speed_groups.append((f"{system.capitalize()} @ {speed:g}", pick(system, speed=speed, where=inner)))
    out.append(table("By speed (words that are not first or last; all clips at that speed)", speed_groups, rules))
    first_sweep = [line(["K (frames)"] + [f"{name} @ {speed:g}" for name in ("Kokoro", "Student")
                                          for speed in sorted({r["speed"] for r in rows})]),
                   line(["---:"] * (1 + 2 * len({r["speed"] for r in rows})))]
    for k in FIRST_SWEEP:
        cells = [str(k)]
        for system in ("kokoro", "student"):
            for speed in sorted({r["speed"] for r in rows}):
                s = stats(errors(pick(system, speed=speed, where=lambda r: r["first"]), f"d{k}", "start"))
                cells.append(f"{s['median']:+.0f} / {s['abs_median']:.0f}")
        first_sweep.append(line(cells))
    out.append("### Rule d: the first sound starts K frames before the end of the first pad "
               "(first word's start; median / median abs, ms)\n\n" + "\n".join(first_sweep) + "\n")
    silence = {}
    for r in rows:
        if r["last"] and r["own_speed"]:
            silence.setdefault(r["system"], []).append(r["tail"] - r["sound"][1])
    out.append("### After the last word\n\n" + "\n".join(
        f"- {system}: aula's cut ends {np.median([1000 * x for x in v]):.0f} ms (median) after the last sound." for system, v in silence.items()) + "\n")
    sweep = [line(["C (ms)", "Kokoro start", "Kokoro end", "Student start", "Student end"]),
             line(["---:"] * 5)]
    student_1 = pick("student", speed=1.0, own=True)
    for c in OFFSETS_MS:
        sweep.append(line([str(c)] + [f"{stats(errors(g, f'c{c}', e))['median']:+.0f} / "
                                      f"{stats(errors(g, f'c{c}', e))['abs_median']:.0f}"
                                      for g in (kokoro_1, student_1) for e in ("start", "end")]))
    out.append("### Rule c: the offset C (speed 1; median / median abs, ms)\n\n" + "\n".join(sweep) + "\n")
    text = "\n".join(out)
    (args.out / "report.md").write_text(text)
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", type=Path, required=True, help="the data/sets folder with the four sets")
    parser.add_argument("--kokoro", type=Path, required=True, help="the folder of Kokoro's files (data/kokoro)")
    parser.add_argument("--aula", type=Path, required=True, help="an aula checkout with its packages installed")
    parser.add_argument("--avw", type=Path, required=True, help="the weight file of the pinned aula-voice model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=CLIPS)
    parser.add_argument("--speed-clips", type=int, default=SPEED_CLIPS)
    parser.add_argument("--from", dest="start", choices=("prepare", "aula", "align", "report"), default="prepare")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    steps = ("prepare", "aula", "align", "report")
    todo = steps[steps.index(args.start):]
    prepared_path = args.out / "prepared.json"
    if "prepare" in todo:
        prepared_path.write_text(json.dumps(prepare(args)))
    if "aula" in todo:
        run_aula(args)
    if "align" in todo:
        align(args)
    prepared = json.loads(prepared_path.read_text()) if prepared_path.is_file() else {}
    report(args, *word_rows(args), prepared)


if __name__ == "__main__":
    main()
