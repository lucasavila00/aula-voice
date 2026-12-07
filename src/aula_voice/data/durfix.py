"""Durations on their own sound: correct Kokoro's one-token lag (issue #81).

Kokoro's duration windows are one token late against its audio: the window of token i holds the
sound of token i + 1 (issue #70). The student learned these durations, so its word times were late
and each call ended with about 0.7 s of silence in the window of its last phoneme (aula#531). This
module moves the frames to the tokens whose sound they hold. Only the durations change: the audio,
the token ids, the pitch and the voicing stay the same bytes, and the sum of the durations (the
number of frames) stays the same.

The rule, for the padded ids `[pad, t1, ..., tn, pad]` and Kokoro's durations `d[0..n+1]`:

1. **The start.** The window of the start pad holds silence, then the first sound starts about
   `FIRST` frames before the window ends (the aligner: a median of 3.5 frames; the first frame no
   more than 40 dB under the loudest frame: 3.6 frames). The start pad gets
   `d[0] - FIRST` frames, and t1 gets `FIRST` frames. When t1 has no sound (an open quote), the
   sound starts where its window ends (the aligner: +0.9 frames), so t1 gets the same `FIRST` frames
   of silence and the first word starts at the same place.
2. **The shift.** Token k (2 <= k <= n) gets the window of the token before it: `d[k - 1]`. The end
   pad gets the windows of tn and of the end pad: `d[n] + d[n + 1]`.
3. **The end.** Let tL be the last token with a sound (not a pad, a mark or a space). After the
   shift, tL ends where its sound ends (the aligner: a median of -0.5 frames), and the tokens after
   it (the final mark, often ".") hold the pause after the clip: about 0.5 s. That pause moves to
   the end pad. The tokens after tL keep `DECAY` frames together (the decay of the last sound, down
   to 40 dB under the loudest frame: a median of 4.6 frames), at least 1 frame each. When no token
   follows tL, tL gets the `DECAY` frames. Then the last real token ends where the sound ends,
   and the end pad holds the silence after it.
4. **Pauses inside a clip** need nothing more: after the shift, a mark or a space gets the window
   that holds the pause after it.

Every token keeps at least 1 frame. `FIRST` and `DECAY` come from the forced aligner (MMS_FA) and the
sound edges on the 200 clips of issue #70 (`scripts/durfix_check.py labels --sweep`, a one-off check; it is in
main `c3f3357`). The first word's start against the aligner (median / median abs): FIRST 3 gives +7 / 8 ms, FIRST 4 gives -6 / 6 ms. The
end of the last real token against the end of the sound: DECAY 4 gives -8 / 15 ms (P90 abs 48 ms),
DECAY 5 gives +5 / 20 ms. Both are even, as Kokoro's frames (2 student frames each).
"""

import json
import time
from pathlib import Path

import numpy as np

from .phonevoice import CLASS, PAUSED, _link

FIRST = 4
DECAY = 4


def settings(first: int = FIRST, decay: int = DECAY) -> dict:
    """What the rule is, for the manifest."""
    return {"rule": "one token earlier (issue #81)", "first_frames": first, "decay_frames": decay}


def correct(ids, durations, first: int = FIRST, decay: int = DECAY) -> np.ndarray:
    """The corrected durations of one clip (rules 1 to 3). `ids` and `durations` include the pads."""
    ids = np.asarray(ids, np.int64)
    d = np.asarray(durations, np.int64)
    n = len(d)
    if n != len(ids) or n < 3:
        raise ValueError(f"need the two pads and at least one token: {len(ids)} ids, {n} durations")
    if d.min() < 1:
        raise ValueError("every duration must be at least 1 frame")
    out = np.empty_like(d)
    # Rule 1. Both the start pad and t1 keep at least 1 frame (Kokoro's start pad has 24 frames or more).
    if d[0] < 2:
        raise ValueError("the start pad has fewer than 2 frames")
    head = max(1, min(first, int(d[0]) - 1))
    out[0], out[1] = d[0] - head, head
    # Rule 2.
    out[2:n - 1] = d[1:n - 2]
    out[n - 1] = d[n - 2] + d[n - 1]
    # Rule 3.
    sound = np.flatnonzero(CLASS[ids[1:n - 1]] != PAUSED) + 1
    if len(sound):
        last = int(sound[-1])
        after = n - 2 - last  # the real tokens after the last sound
        pool = int(out[last + 1:].sum())  # their frames and the end pad's
        if after:
            keep = min(max(decay, after), pool - 1)
            out[last + 1:n - 1] = 1
            out[last + 1] = keep - (after - 1)
        else:
            keep = min(decay, pool - 1)
            out[last] += keep
        out[n - 1] = pool - keep
    if out.sum() != d.sum() or out.min() < 1:
        raise AssertionError(f"the rule broke the frames: {d.tolist()} -> {out.tolist()}")
    return out


def relabel(source: Path, out: Path, first: int = FIRST, decay: int = DECAY, log=print) -> dict:
    """Copy the set `source` to `out` with corrected durations. The audio, ids and prosody are hard
    links; `durations.npy`, `rows.jsonl`, `done.json` and `manifest.json` are new. `source` does
    not change. Like `phonevoice.relabel`, it makes only the shards that are missing."""
    from .build import ARRAYS, atomic_write, labels_sha256, npy_bytes, read_rows, sha256

    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve():
        raise ValueError("write the new set to another folder: the source set must not change")
    manifest = json.loads((source / "manifest.json").read_text())
    if "durations" in manifest["settings"]:
        raise ValueError(f"{source} already has corrected durations")
    made = {**manifest["settings"], "durations": settings(first, decay)}
    pitch = made.get("pitch") or {}
    if "voicing" in pitch:
        # The voicing of phonevoice.py read the old durations one token late. With the corrected
        # durations, the same voicing comes from offset 0 (the bytes do not change).
        made["pitch"] = {**pitch, "voicing": {**pitch["voicing"], "offset_tokens": 0,
                                              "offset_tokens_on_kokoro_durations": pitch["voicing"]["offset_tokens"]}}
    shard_sha, made_now = {}, 0
    for name in manifest["shard_dirs"]:
        old, new = source / name, out / name
        done = json.loads((old / "done.json").read_text())
        fresh = None
        if (new / "done.json").is_file():
            fresh = json.loads((new / "done.json").read_text())
            if fresh.get("settings") != made or fresh.get("relabeled", {}).get("from_files") != done["files"]:
                fresh = None
        if fresh is None:
            began = time.time()
            if new.exists():
                import shutil

                shutil.rmtree(new)
            new.mkdir(parents=True)
            rows = read_rows(old)
            ids = np.load(old / "ids.npy", mmap_mode="r")
            durations = np.load(old / "durations.npy").copy()
            for row in rows:
                if not row["kept"]:
                    continue
                tokens = slice(*row["tokens"])
                values = correct(ids[tokens], durations[tokens], first, decay)
                durations[tokens] = values
                row["kokoro_labels_sha256"] = row["labels_sha256"]
                row["labels_sha256"] = labels_sha256(ids[tokens], values)
            hashes = {}
            for array in ARRAYS:
                if array == "durations":
                    data = npy_bytes(durations)
                    atomic_write(new / "durations.npy", data)
                    hashes["durations.npy"] = sha256(data)
                else:
                    _link(old / f"{array}.npy", new / f"{array}.npy")
                    hashes[f"{array}.npy"] = done["files"][f"{array}.npy"]
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            hashes["rows.jsonl"] = sha256(data)
            atomic_write(new / "rows.jsonl", data)
            fresh = {**done, "settings": made, "files": hashes,
                     "relabeled": {"from_files": done["files"], "durations": "durfix",
                                   "stats": {"wall_s": round(time.time() - began, 3)}}}
            atomic_write(new / "done.json", json.dumps(fresh, indent=1, ensure_ascii=False).encode())
            made_now += 1
            log(json.dumps({"shard": name, "kept": fresh["kept"], "wall_s": fresh["relabeled"]["stats"]["wall_s"]}))
        shard_sha[str(fresh["shard"])] = sha256(json.dumps(fresh["files"], sort_keys=True))
    result = {**manifest, "settings": made, "made_now": made_now, "shard_sha256": shard_sha,
              "relabeled_from": {"set": str(source), "shard_sha256": manifest["shard_sha256"]}}
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    return result
