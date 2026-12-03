"""Check Kokoro's own F0 curve as the pitch label (issue #63, steps 1 to 4).

    uv run --frozen python scripts/kokoro_f0_check.py --set data/sets/full --rmvpe-set data/sets/full-rmvpe \\
        --count 300 --out runs/kokoro-f0-check

For `--count` clips spread over the whole set, it runs Kokoro again on the stored token ids, with the
F0 curve as an extra output of the graph (data/kokoro.py), and:
1. checks that the audio and the durations are byte-equal to the stored ones (the set must have been
   made on this machine and device), with and without the extra output;
2. checks that the curve has one value per 300 samples, and finds the lag between the curve and the
   pitch of the output audio (the stored pYIN and RMVPE tracks), in frames of 300 samples;
3. counts the voicing of the curve (F0 above Kokoro's 10 Hz threshold);
4. compares the curve with RMVPE and pYIN (data/compare.py), at the phrase ends and on questions, and
   where the two trackers agree with each other (there they show the pitch of the audio well).

Writes `metrics.json` and `clips.jsonl` to `--out`.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from aula_voice.config import Config
from aula_voice.data import compare as cmp
from aula_voice.data.build import iter_clips, labels_sha256, sha256, to_pcm
from aula_voice.data.kokoro import F0_HOP, F0_VOICED_HZ, Kokoro
from aula_voice.text import VOWEL_IDS

PYIN_LAG = 1  # frames: pYIN's track is about 10 ms late (scripts/pitch_compare.py)
END_FRAMES = 20  # the last voiced frames of a clip: its phrase end
LAGS = range(-3, 4)


def track(labels, c: Config):
    labels = np.asarray(labels, np.float32)
    voiced = labels[:, 1] > 0.5
    return np.where(voiced, c.pitch_reference_hz * np.exp(labels[:, 0]), np.nan), voiced


def shifted(f0, voiced, lag):
    """The track read `lag` frames later: value t is the value at t + lag (edges unvoiced)."""
    out_f0, out_v = np.full_like(f0, np.nan), np.zeros_like(voiced)
    n = len(f0)
    if lag >= 0:
        out_f0[: n - lag], out_v[: n - lag] = f0[lag:], voiced[lag:]
    else:
        out_f0[-lag:], out_v[-lag:] = f0[: n + lag], voiced[: n + lag]
    return out_f0, out_v


def lag_errors(a, b, total: Counter):
    """Sum of |cents| between a and b read at each lag, on frames voiced in both."""
    (fa, va), (fb, vb) = a, b
    for lag in LAGS:
        sf, sv = shifted(fb, vb, lag)
        both = va & sv
        if both.any():
            d = np.abs(cmp.cents(fa[both], sf[both]))
            d = d[d <= 200]  # leave out the gross errors: they would hide the lag
            total[f"lag{lag}_cents"] += float(d.sum())
            total[f"lag{lag}_frames"] += len(d)


def end_slope(f0, voiced):
    """The pitch movement over the last voiced frames, in cents: last value minus first value."""
    index = np.flatnonzero(voiced)[-END_FRAMES:]
    if len(index) < END_FRAMES // 2:
        return None
    return float(cmp.cents(f0[index[-1]], f0[index[0]]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", type=Path, default=Path("data/sets/full"), help="the pYIN set (its audio and labels)")
    p.add_argument("--rmvpe-set", type=Path, default=Path("data/sets/full-rmvpe"), help="the same set, RMVPE labels")
    p.add_argument("--kokoro", type=Path, default=Path("data/kokoro"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--plain", type=int, default=50, help="clips to run also without the extra output")
    p.add_argument("--out", type=Path, default=Path("runs/kokoro-f0-check"))
    args = p.parse_args()
    c = Config()
    if args.device == "cuda":
        import torch  # noqa: F401  loads CUDA before ONNX Runtime does

    rmvpe = {row["id"]: np.array(arrays["prosody"]) for row, arrays in iter_clips(args.rmvpe_set)}
    clips = list(iter_clips(args.set))
    step = max(1, len(clips) // args.count)
    chosen = clips[::step][: args.count]
    kokoro, plain = Kokoro(args.kokoro, args.device, f0=True), None
    if args.plain:
        plain = Kokoro(args.kokoro, args.device)
    vowel_table = np.zeros(1 << 16, bool)
    vowel_table[list(VOWEL_IDS)] = True
    totals = {name: Counter() for name in ("kokoro_rmvpe", "kokoro_pyin", "rmvpe_pyin", "kokoro_trackers_agree")}
    checks, lags_r, lags_p, ends = Counter(), Counter(), Counter(), Counter()
    f0_stats = Counter()
    low_hz = []
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with (out / "clips.jsonl").open("w") as rows_out:
        for number, (row, arrays) in enumerate(chosen):
            ids = [int(i) for i in arrays["ids"][1:-1]]
            audio, frames = kokoro(ids, row["speed"])
            f0 = kokoro.last_f0
            checks["clips"] += 1
            checks["same_audio"] += sha256(to_pcm(audio).tobytes()) == row["audio_sha256"]
            checks["same_labels"] += labels_sha256([0, *ids, 0], 2 * frames) == row["labels_sha256"]
            checks["f0_one_per_300_samples"] += len(f0) * F0_HOP == len(audio)
            n = row["frames"][1] - row["frames"][0]
            checks["f0_frames_equal_student_frames"] += len(f0) == n
            if plain is not None and number < args.plain:
                a2, _ = plain(ids, row["speed"])
                checks["plain_clips"] += 1
                checks["plain_same_audio"] += sha256(to_pcm(a2).tobytes()) == row["audio_sha256"]
                checks["plain_equal_to_f0_graph"] += bool(np.array_equal(a2, audio))
            kv = f0 > F0_VOICED_HZ
            k = (np.where(kv, f0, np.nan), kv)
            pyin_track = shifted(*track(arrays["prosody"], c), PYIN_LAG)  # pYIN read 10 ms earlier
            rm_track = track(rmvpe[row["id"]], c)
            vowel = np.repeat(vowel_table[np.asarray(arrays["ids"], int)], np.asarray(arrays["durations"], int))
            log_rms = np.asarray(arrays["prosody"])[:, 2]
            parts = {
                "kokoro_rmvpe": cmp.compare(k, rm_track, vowel, log_rms, ("kokoro", "rmvpe")),
                "kokoro_pyin": cmp.compare(k, pyin_track, vowel, log_rms, ("kokoro", "pyin")),
                "rmvpe_pyin": cmp.compare(rm_track, pyin_track, vowel, log_rms, ("rmvpe", "pyin")),
            }
            # Where RMVPE and pYIN agree within 50 cents: the pitch of the audio is clear there.
            both = rm_track[1] & pyin_track[1]
            agree = np.zeros(n, bool)
            agree[both] = np.abs(cmp.cents(rm_track[0][both], pyin_track[0][both])) <= cmp.GROSS_CENTS
            mean_tracker = np.where(agree, np.sqrt(np.nan_to_num(rm_track[0] * pyin_track[0], nan=1.0)), np.nan)
            parts["kokoro_trackers_agree"] = cmp.compare(k, (mean_tracker, agree), vowel, log_rms,
                                                         ("kokoro", "trackers"))
            for name, part in parts.items():
                cmp.add(totals[name], part)
            lag_errors(k, track(rmvpe[row["id"]], c), lags_r)
            lag_errors(k, track(arrays["prosody"], c), lags_p)
            f0_stats["frames"] += n
            f0_stats["voiced"] += int(kv.sum())
            f0_stats["voiced_below_50_hz"] += int((kv & (f0 < c.f0_min)).sum())
            f0_stats["voiced_above_600_hz"] += int((kv & (f0 > c.f0_max)).sum())
            f0_stats["nonfinite"] += int((~np.isfinite(f0)).sum())
            f0_stats["unvoiced_negative"] += int((~kv & (f0 < 0)).sum())
            low_hz.extend(f0[kv].tolist())
            slopes = {name: end_slope(*t) for name, t in (("kokoro", k), ("rmvpe", rm_track), ("pyin", pyin_track))}
            question = row["text"].rstrip().endswith("?")
            if all(v is not None for v in slopes.values()):
                kind = "question" if question else "statement"
                ends[f"{kind}_clips"] += 1
                for name in ("rmvpe", "pyin"):
                    ends[f"{kind}_same_direction_{name}"] += (slopes["kokoro"] > 0) == (slopes[name] > 0)
                    ends[f"{kind}_abs_diff_cents_{name}"] += abs(slopes["kokoro"] - slopes[name])
                ends[f"{kind}_kokoro_rises"] += slopes["kokoro"] > 0
                ends[f"{kind}_rmvpe_rises"] += slopes["rmvpe"] > 0
            rows_out.write(json.dumps({"id": row["id"], "text": row["text"], "same_audio": checks["same_audio"],
                                       "frames": n, "kokoro_voiced": int(kv.sum()), "end_slopes": slopes,
                                       **{f"{a}_agree": parts[a]["agree"] for a in parts}}) + "\n")
    hz = np.array(low_hz)

    def lag_table(t):
        return {lag: round(t[f"lag{lag}_cents"] / max(t[f"lag{lag}_frames"], 1), 2) for lag in LAGS}

    def ends_table(kind):
        n = ends[f"{kind}_clips"]
        if not n:
            return None
        return {"clips": n, "kokoro_rises": cmp.share(ends[f"{kind}_kokoro_rises"], n),
                "rmvpe_rises": cmp.share(ends[f"{kind}_rmvpe_rises"], n),
                **{f"same_direction_{x}": cmp.share(ends[f"{kind}_same_direction_{x}"], n) for x in ("rmvpe", "pyin")},
                **{f"mean_abs_diff_cents_{x}": round(ends[f"{kind}_abs_diff_cents_{x}"] / n, 1)
                   for x in ("rmvpe", "pyin")}}

    metrics = {
        "set": str(args.set),
        "device": args.device,
        "checks": dict(checks),
        "f0": {**dict(f0_stats), "voiced_share": cmp.share(f0_stats["voiced"], f0_stats["frames"]),
               "voiced_hz_percentiles": {q: round(float(np.percentile(hz, q)), 1) for q in (0, 1, 5, 50, 95, 99, 100)}},
        "lag_mean_abs_cents": {"note": "Kokoro F0 at frame t against the tracker at frame t + lag (pYIN unshifted)",
                               "rmvpe": lag_table(lags_r), "pyin": lag_table(lags_p)},
        "compare": {name: cmp.summary(t, tuple(name.split("_")[:1]) + (name.split("_", 1)[1].replace("_agree", ""),))
                    for name, t in totals.items()},
        "phrase_ends": {"note": f"pitch movement over the last {END_FRAMES} voiced frames",
                        "statement": ends_table("statement"), "question": ends_table("question")},
        "seconds": round(time.time() - began, 1),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
