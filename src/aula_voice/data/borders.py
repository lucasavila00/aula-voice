"""Where a sound starts in the recording, against where its label says it starts (issues #231, #191 and #192).

    python -m aula_voice.data.borders <set folder> [--split validation] [--clips 400]

prints, for each kind of sound, the recording less the label: the median, and the share within 33 ms (two frames of a video).

Three sounds have a clear start or end that a program can find: a hiss ("s", "f"), and the burst of "p", "t" and "k". `events` finds them in a
clip, at each millisecond, near the place of the label:

- **The hiss.** `sound_times.hiss_run` finds it, which the labels of Ming's clips use too (rule 7 of `sound_times.py`). A hiss beside another hiss has no border to find there.
- **The burst.** The steepest rise of the energy above 1 kHz in 5 ms, of 10 dB or more, after a closure: 15 ms that are 15 dB or more under the
  sound after the rise.
"""

import argparse
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from ..rate import half_rate
from .sound_times import BURST, HISS_HZ, HISS_MS, SYMBOL, envelopes, hiss_run

HISS = "sʃf"
NEAR = "szʃʒfvʧʤx"        # beside one of these, the border of a hiss is not clear
BURST_HZ, RISE_DB, CLOSURE_DB = 1000, 10.0, 15.0
REACH = 100                # ms: how far from its label a sound can be
PAUSES = set("$;:,.!?—…\"()“” -")


def events(wave, ids, durations, hop=300, sample_rate=24000):
    """[(kind, token, ms of its label, ms in the recording)]: "hiss start" and "burst" are of the start of the token, "hiss end" is of its end."""
    ms = hop / sample_rate * 1000
    ends = np.cumsum(durations) * ms
    starts = ends - np.asarray(durations) * ms
    names = [SYMBOL.get(int(i), "") for i in ids]
    high, total = envelopes(wave, sample_rate, HISS_MS, HISS_HZ)
    sharp, _ = envelopes(wave, sample_rate, 4, BURST_HZ)
    loud = total.max()
    out = []
    for k in range(1, len(names) - 1):
        name, a, b = names[k], int(starts[k]), int(ends[k])
        low, top = max(0, a - REACH), min(len(high), b + REACH)
        if name in HISS and name:
            low = max(low, int(starts[k - 1]) - 25)      # no further than the sounds beside it
            top = min(top, int(ends[k + 1]) + 25)
            found = hiss_run(high, total, a, b, low, top)
            if found is None:
                continue
            first, last = found
            if first > low and names[k - 1] not in NEAR and not (names[k - 1] == " " and names[k - 2] in NEAR):
                out.append(("hiss start", k, float(starts[k]), float(first)))
            if last < top and names[k + 1] not in NEAR and not (names[k + 1] == " " and names[min(k + 2, len(names) - 1)] in NEAR):
                out.append(("hiss end", k, float(ends[k]), float(last)))
        elif name in BURST and name:
            low, top = max(20, int(starts[k - 1]) - 10, a - REACH), min(len(sharp) - 12, b + 40)
            if top - low < 10:
                continue
            at = np.arange(low, top)
            rise = sharp[at + 3] - sharp[at - 2]
            best = int(at[rise.argmax()])
            after, before = sharp[best:best + 12].max(), sharp[best - 18:best - 3].max()
            if rise.max() >= RISE_DB and before <= after - CLOSURE_DB and after > loud - 50:
                out.append(("burst", k, float(starts[k]), float(best)))
    return out


def differences(root: Path, split: str, clips: int) -> dict[tuple[str, str], list[float]]:
    """The recording less the label in ms, by kind and place: the first sound of a word, or another one."""
    from .build import from_pcm, iter_clips

    out = defaultdict(list)
    for row, arrays in islice(iter_clips(root, split), clips):
        wave = from_pcm(arrays["audio"])
        if len(wave) == 600 * len(arrays["prosody"]):  # 48 kHz
            wave = half_rate(torch.from_numpy(wave)).numpy()
        ids = arrays["ids"]
        for kind, k, label, found in events(wave, ids, arrays["durations"]):
            step = k + 1 if kind == "hiss end" else k - 1  # the token beside the border
            while SYMBOL.get(int(ids[step]), "") in "ˈˌ" and 0 < step < len(ids) - 1:
                step += 1 if kind == "hiss end" else -1
            beside = SYMBOL.get(int(ids[step]), "")
            place = "beside a pause mark" if beside in PAUSES and beside != " " else "between words" if beside == " " else "in a word"
            out[kind, place].append(found - label)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--clips", type=int, default=400)
    args = parser.parse_args()
    print("| Sound | Place | Count | Median, ms | 5% to 95% | Within 33 ms |\n| --- | --- | ---: | ---: | --- | ---: |")
    for (kind, place), found in sorted(differences(args.set, args.split, args.clips).items()):
        v = np.array(found)
        low, high = np.percentile(v, [5, 95])
        print(f"| {kind} | {place} | {len(v)} | {np.median(v):+.0f} | {low:+.0f} to {high:+.0f} | {(np.abs(v) <= 33).mean():.0%} |")


if __name__ == "__main__":
    main()
