"""Check the voicing from the phonemes (run 5, issue #69): compare a phonevoice set with its Kokoro-F0 source.

    uv run --frozen python scripts/phonevoice_check.py --new data/sets/full-011-kokoro-f0-phonevoice \
        --old data/sets/full-011-kokoro-f0 --rmvpe data/sets/full-rmvpe --show aula-style-00001 libritts-r-00001

It prints:
- the voiced share per group of sounds, old and new, over the frames that hold each sound (with the
  one-token offset of phonevoice.py), and what RMVPE hears on the same frames;
- the share of frames where each label agrees with RMVPE, on the clips with the same tokens and audio
  in both sets (RMVPE is an independent tracker on the same audio);
- the given clips as `token:VVV..` strings, one line per label (old, new and RMVPE): one letter per
  frame, V voiced and . unvoiced. Each token shows the frames that hold its sound: the window of the
  token before it.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from aula_voice.data.build import iter_clips
from aula_voice.data.phonevoice import PAUSE
from aula_voice.text import VOCAB

GROUPS = {
    "unvoiced consonants (p t k f s θ ʃ h ʧ)": "ptkfsθʃhʧ",
    "voiced consonants (b d ɡ v z ð m n ŋ l ɹ w j ʤ ʒ)": "bdɡvzðmnŋlɹwjʤʒ",
    "vowels": "aeiouɑɐɒæɔəɛɜɪʊʌᵊAIOQWY",
    "stress marks (ˈ ˌ)": "ˈˌ",
    "length mark (ː)": "ː",
    "space": " ",
    "punctuation": PAUSE.replace(" ", "").replace("$", ""),
    "pads": "$",
}
SYMBOL = {v: k for k, v in VOCAB.items()}


def sound_windows(ids, durations):
    """For each token, the frames that hold its sound: the window of the token before it. The start
    pad has none; the end pad also has its own window."""
    ends = np.cumsum(durations)
    starts = ends - durations
    out = [(SYMBOL[int(ids[0])], slice(0, 0))]
    for j in range(1, len(ids)):
        stop = ends[j] if j == len(ids) - 1 else ends[j - 1]
        out.append((SYMBOL[int(ids[j])], slice(starts[j - 1], stop)))
    return out


def letters(v):
    return "".join("V" if x else "." for x in v)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--rmvpe", type=Path, help="the RMVPE set of the same texts (optional)")
    p.add_argument("--show", nargs="*", default=[], help="clip ids to print")
    args = p.parse_args()
    group_of = {VOCAB[c]: g for g, cs in GROUPS.items() for c in cs if c in VOCAB}
    rmvpe = {}
    if args.rmvpe:
        for row, a in iter_clips(args.rmvpe):
            rmvpe[row["id"]] = (row["audio_sha256"], row["labels_sha256"], np.array(a["prosody"][:, 1]) > 0.5)
    old = {row["id"]: np.array(a["prosody"]) for row, a in iter_clips(args.old)}
    count, frames = Counter(), Counter()
    agree, compared, pitch_changed, clips = Counter(), 0, 0, 0
    for row, a in iter_clips(args.new):
        clips += 1
        ids = np.asarray(a["ids"], np.int64)
        durations = np.asarray(a["durations"], np.int64)
        new, before = np.array(a["prosody"]), old[row["id"]]
        nv, ov = new[:, 1] > 0.5, before[:, 1] > 0.5
        if (nv & ~ov).any() or not np.array_equal(new[nv, 0], before[nv, 0]) or (new[~nv, 0] != 0).any():
            pitch_changed += 1
        if not np.array_equal(new[:, 2], before[:, 2]):
            raise SystemExit(f"{row['id']}: the energy changed")
        r = rmvpe.get(row["id"])
        same = r is not None and r[0] == row["audio_sha256"] and r[1] == row["labels_sha256"]
        if same:
            compared += len(nv)
            agree["old"] += int((ov == r[2]).sum())
            agree["new"] += int((nv == r[2]).sum())
        for j, (symbol, window) in enumerate(sound_windows(ids, durations)):
            group = group_of.get(int(ids[j]))
            if group is None:
                continue
            n = window.stop - window.start
            frames[group] += n
            count[(group, "old")] += int(ov[window].sum())
            count[(group, "new")] += int(nv[window].sum())
            if same:
                frames[(group, "rmvpe frames")] += n
                count[(group, "rmvpe")] += int(r[2][window].sum())
        frames["all"] += len(nv)
        count[("all", "old")] += int(ov.sum())
        count[("all", "new")] += int(nv.sum())
        if row["id"] in args.show:
            print(f"\n{row['id']}: {row['text']}\n{row['phonemes']}")
            for name, v in (("old", ov), ("new", nv)) + ((("rmvpe", r[2]),) if same else ()):
                print(f"  {name:5}", " ".join(f"{s}:{letters(v[w])}" for s, w in sound_windows(ids, durations)[1:]))
    print(f"\n{clips} clips, {frames['all']} frames. Voiced: old {count[('all', 'old')] / frames['all']:.3f}, "
          f"new {count[('all', 'new')] / frames['all']:.3f}. Clips whose pitch on voiced frames changed: {pitch_changed}.")
    print("\n| Sounds | Frames | Old (Kokoro F0 > 10 Hz) | New (phonemes) | RMVPE |\n| --- | ---: | ---: | ---: | ---: |")
    for g in GROUPS:
        if frames[g]:
            rm = f"{count[(g, 'rmvpe')] / frames[(g, 'rmvpe frames')]:.1%}" if frames[(g, "rmvpe frames")] else ""
            print(f"| {g} | {frames[g]:,} | {count[(g, 'old')] / frames[g]:.1%} | {count[(g, 'new')] / frames[g]:.1%} | {rm} |")
    if compared:
        print(f"\nAgreement with RMVPE on {compared:,} frames (clips with the same tokens and audio): "
              f"old {agree['old'] / compared:.3f}, new {agree['new'] / compared:.3f}")
    print(json.dumps({"clips": clips, "frames": frames["all"], "compared": compared}))


if __name__ == "__main__":
    main()
