"""Compare two pitch tracks of the same clip at the student's frames (issue #33).

`compare(a, b, ...)` counts, for one clip, where the tracks agree and where they do not. The counts
add up over clips (`add`), and `summary` turns the totals into shares. Each track is
`(f0 Hz [frames], voiced [frames])`; f0 is ignored where a track is unvoiced.

- agreement: frames voiced in both, with the two pitches within 50 cents;
- octave errors: frames voiced in both whose ratio is near 2 or 1/2 (within 150 cents of an octave);
- other gross errors: more than 50 cents apart, and not an octave;
- voicing disagreement: frames voiced in one track only, split by where they are: on a vowel token,
  near a voicing edge of either track (within one frame), on a quiet frame, in a long run (at
  least 4 frames, 50 ms: a whole syllable or more, not an edge), and at a low pitch (the voiced
  track below 150 Hz);
- jumps: adjacent frames, both voiced in a track, more than 600 cents apart (half an octave in
  12.5 ms: not speech, a tracker error);
- untrusted: voiced frames that training's `continuous_pitch` (dataset.py) does not trust (more than
  0.45 in log pitch from the local median).
"""

from collections import Counter

import numpy as np

GROSS_CENTS = 50.0
OCTAVE_CENTS = 1200.0
OCTAVE_TOLERANCE = 150.0
JUMP_CENTS = 600.0
QUIET_LOG_RMS = -5.5  # log RMS below this is a quiet frame (about -48 dB below full scale)
LONG_RUN = 4  # frames
LOW_HZ = 150.0


def cents(a_hz, b_hz):
    """1200 * log2(a / b)."""
    return 1200.0 * np.log2(np.asarray(a_hz, np.float64) / np.asarray(b_hz, np.float64))


def jumps(f0, voiced) -> int:
    """Adjacent voiced frames more than JUMP_CENTS apart."""
    voiced = np.asarray(voiced, bool)
    both = voiced[1:] & voiced[:-1]
    if not both.any():
        return 0
    step = np.abs(cents(f0[1:][both], f0[:-1][both]))
    return int((step > JUMP_CENTS).sum())


def untrusted(f0, voiced, reference_hz=200.0) -> int:
    """Voiced frames that `dataset.continuous_pitch` does not trust."""
    import torch

    from ..dataset import continuous_pitch

    voiced = np.asarray(voiced, bool)
    pitch = np.where(voiced, np.log(np.where(voiced, f0, reference_hz) / reference_hz), 0.0)
    _, trusted = continuous_pitch(torch.tensor(pitch, dtype=torch.float32), torch.tensor(voiced, dtype=torch.float32))
    return int(voiced.sum() - trusted.numpy().sum())


def edges(voiced) -> np.ndarray:
    """Frames within one frame of a change of voicing."""
    voiced = np.asarray(voiced, bool)
    change = np.zeros(len(voiced), bool)
    flip = voiced[1:] != voiced[:-1]
    change[1:] |= flip
    change[:-1] |= flip
    near = change.copy()
    near[1:] |= change[:-1]
    near[:-1] |= change[1:]
    return near


def long_runs(mask, length=LONG_RUN) -> np.ndarray:
    """The frames of `mask` that are in a run of at least `length` frames."""
    mask = np.asarray(mask, bool)
    out = np.zeros(len(mask), bool)
    start = None
    for i, value in enumerate([*mask, False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= length:
                out[start:i] = True
            start = None
    return out


def compare(a, b, vowel=None, log_rms=None, names=("a", "b")) -> Counter:
    """Counts for one clip. `vowel` [frames] marks frames of vowel tokens; `log_rms` [frames] is the
    log RMS energy (the third label)."""
    (fa, va), (fb, vb) = a, b
    va, vb = np.asarray(va, bool), np.asarray(vb, bool)
    n = len(va)
    if len(vb) != n:
        raise ValueError("the tracks have different lengths")
    vowel = np.zeros(n, bool) if vowel is None else np.asarray(vowel, bool)
    quiet = np.zeros(n, bool) if log_rms is None else np.asarray(log_rms) < QUIET_LOG_RMS
    x, y = names
    out = Counter(frames=n, vowel_frames=int(vowel.sum()), quiet_frames=int(quiet.sum()))
    out[f"{x}_voiced"] = int(va.sum())
    out[f"{y}_voiced"] = int(vb.sum())
    both = va & vb
    out["both_voiced"] = int(both.sum())
    if both.any():
        d = cents(np.asarray(fa)[both], np.asarray(fb)[both])
        close = np.abs(d) <= GROSS_CENTS
        octave = np.abs(np.abs(d) - OCTAVE_CENTS) <= OCTAVE_TOLERANCE
        out["agree"] = int(close.sum())
        out["octave"] = int(octave.sum())
        out[f"octave_{x}_high"] = int((octave & (d > 0)).sum())
        out[f"octave_{y}_high"] = int((octave & (d < 0)).sum())
        out["gross_other"] = int((~close & ~octave).sum())
        out["abs_cents_sum"] = float(np.abs(d[close]).sum())
    near = edges(va) | edges(vb)
    for only, mask, f0 in ((f"{x}_only", va & ~vb, fa), (f"{y}_only", vb & ~va, fb)):
        out[only] = int(mask.sum())
        out[f"{only}_long"] = int(long_runs(mask).sum())
        out[f"{only}_low"] = int((mask & (np.nan_to_num(np.asarray(f0, np.float64), nan=np.inf) < LOW_HZ)).sum())
        out[f"{only}_vowel"] = int((mask & vowel).sum())
        out[f"{only}_edge"] = int((mask & near).sum())
        out[f"{only}_quiet"] = int((mask & quiet).sum())
    out["vowel_unvoiced_" + x] = int((vowel & ~va).sum())
    out["vowel_unvoiced_" + y] = int((vowel & ~vb).sum())
    out[f"{x}_jumps"] = jumps(np.asarray(fa), va)
    out[f"{y}_jumps"] = jumps(np.asarray(fb), vb)
    out[f"{x}_untrusted"] = untrusted(np.asarray(fa), va)
    out[f"{y}_untrusted"] = untrusted(np.asarray(fb), vb)
    return out


def referee(a, b, c, names=("a", "b")) -> Counter:
    """Where a and b disagree, which one a third track `c` agrees with.

    Pitch: frames voiced in all three where a and b are more than 50 cents apart. Voicing: frames
    where a and b disagree on voicing."""
    (fa, va), (fb, vb), (fc, vc) = a, b, c
    va, vb, vc = (np.asarray(v, bool) for v in (va, vb, vc))
    x, y = names
    out = Counter()
    all3 = va & vb & vc
    if all3.any():
        apart = np.abs(cents(np.asarray(fa)[all3], np.asarray(fb)[all3])) > GROSS_CENTS
        near_a = np.abs(cents(np.asarray(fc)[all3], np.asarray(fa)[all3])) <= GROSS_CENTS
        near_b = np.abs(cents(np.asarray(fc)[all3], np.asarray(fb)[all3])) <= GROSS_CENTS
        out["pitch_disputes"] = int(apart.sum())
        out[f"pitch_sides_{x}"] = int((apart & near_a & ~near_b).sum())
        out[f"pitch_sides_{y}"] = int((apart & near_b & ~near_a).sum())
        out["pitch_sides_neither"] = int((apart & ~near_a & ~near_b).sum())
    dispute = va != vb
    out["voicing_disputes"] = int(dispute.sum())
    out[f"voicing_sides_{x}"] = int((dispute & (vc == va)).sum())
    out[f"voicing_sides_{y}"] = int((dispute & (vc == vb)).sum())
    return out


def add(total: Counter, part: Counter) -> Counter:
    total.update(part)
    return total


def share(numerator, denominator) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summary(t: Counter, names=("a", "b")) -> dict:
    """Shares from the totals of `compare` (and `referee`, if present)."""
    x, y = names
    hours = t["frames"] * 0.0125 / 3600
    out = {
        "frames": t["frames"],
        f"{x}_voiced": share(t[f"{x}_voiced"], t["frames"]),
        f"{y}_voiced": share(t[f"{y}_voiced"], t["frames"]),
        "both_voiced": share(t["both_voiced"], t["frames"]),
        "agree_50_cents": share(t["agree"], t["both_voiced"]),
        "mean_abs_cents_when_agree": round(t["abs_cents_sum"] / t["agree"], 2) if t["agree"] else None,
        "octave": share(t["octave"], t["both_voiced"]),
        f"octave_{x}_high": t[f"octave_{x}_high"],
        f"octave_{y}_high": t[f"octave_{y}_high"],
        "gross_other": share(t["gross_other"], t["both_voiced"]),
        "voicing_disagree": share(t[f"{x}_only"] + t[f"{y}_only"], t["frames"]),
    }
    for only in (f"{x}_only", f"{y}_only"):
        out[only] = share(t[only], t["frames"])
        out[f"{only}_where"] = {
            "vowel": share(t[f"{only}_vowel"], t[only]),
            "edge": share(t[f"{only}_edge"], t[only]),
            "quiet": share(t[f"{only}_quiet"], t[only]),
            "long_run": share(t[f"{only}_long"], t[only]),
            "low_pitch": share(t[f"{only}_low"], t[only]),
        }
        out[f"{only}_long_runs"] = share(t[f"{only}_long"], t["frames"])
    for name in (x, y):
        out[f"{name}_vowel_unvoiced"] = share(t[f"vowel_unvoiced_{name}"], t["vowel_frames"])
        out[f"{name}_jumps_per_hour"] = round(t[f"{name}_jumps"] / hours, 1) if hours else None
        out[f"{name}_untrusted"] = share(t[f"{name}_untrusted"], t[f"{name}_voiced"])
    if t["pitch_disputes"] or t["voicing_disputes"]:
        out["referee"] = {
            "pitch_disputes": t["pitch_disputes"],
            f"pitch_sides_{x}": share(t[f"pitch_sides_{x}"], t["pitch_disputes"]),
            f"pitch_sides_{y}": share(t[f"pitch_sides_{y}"], t["pitch_disputes"]),
            "pitch_sides_neither": share(t["pitch_sides_neither"], t["pitch_disputes"]),
            "voicing_disputes": t["voicing_disputes"],
            f"voicing_sides_{x}": share(t[f"voicing_sides_{x}"], t["voicing_disputes"]),
            f"voicing_sides_{y}": share(t[f"voicing_sides_{y}"], t["voicing_disputes"]),
        }
    return out
