"""Voicing from the phonemes (run 5, issue #69). Kokoro's one-token lag: issue #70.

A set made with `--pitch-tracker kokoro` (run 4, issue #63) calls a frame voiced when Kokoro's F0 is
above 10 Hz. Kokoro keeps its sine source on in most consonants, so that label calls about 60% of the
frames of unvoiced consonants voiced. Here the voicing comes from the tokens and Kokoro's durations
instead. The pitch values and the energy stay the same; only the voicing (and the pitch on the frames
that become unvoiced) changes.

The rule, for each clip:

1. **One token late.** The window of token i (its Kokoro duration) holds the sound of token i + 1. The
   window of the end pad holds the end pad (silence). This is measured: against RMVPE's voicing, the
   share of frames that agree with "unvoiced consonant: unvoiced, vowel: voiced" is 0.61 without the
   offset and 0.90 with it (issue #69). So the window of the start pad holds the silence before
   the speech and the start of the first sound.
2. **The class of each token.** Unvoiced: the phonemes in `UNVOICED`. Pause: pads, punctuation and
   space (`PAUSE`). No sound of its own: stress marks and tone arrows take the class of the next token
   with a sound, the length mark and other modifiers take the class of the token before (`FROM_NEXT`,
   `FROM_PREVIOUS`). Voiced: every other token.
3. **Pauses.** A pause (a pause window, or several in a row) takes the class of the nearest token with
   a sound: its first half from the token before, its second half from the token after. At the ends
   of a clip there is no such token: those frames are unvoiced. In running speech, a space is often
   voiced (the words join); a long pause is quiet, and rule 4 makes it unvoiced.
4. **A frame is voiced** when its class is voiced, its log RMS energy is at least `QUIET` (so silence
   is unvoiced), and Kokoro's F0 is above 10 Hz there (the old label: where Kokoro's own sine source
   is off, there can be no harmonics, and the pitch value would not be valid).

The pitch label on a voiced frame stays Kokoro's F0 (the same value as before). A frame that becomes
unvoiced gets pitch 0, as every unvoiced frame in every set (`prosody.encode`); training fills it by
interpolation at weight 0.1 (`dataset.continuous_pitch`).
"""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from ..text import VOCAB

# Unvoiced phonemes of Kokoro's token table. English (misaki, en-gb) uses p t k f s θ ʃ h ʧ; the others
# are in the table for other languages. ʔ (glottal stop) is a closure; ʰ (aspiration) is breath.
UNVOICED = "ptkfsθʃhʧʦʨçxχɸʂɕʈcqʔʰ"
# Pads, punctuation and the space between words: no phoneme.
PAUSE = "$;:,.!?—…\"()“” "
# No sound of their own. A stress mark stands before its vowel; a length mark or a modifier after its sound.
FROM_NEXT = "ˈˌ↓→↗↘"
FROM_PREVIOUS = "ːʲ̃ᵝ"
# log RMS: frames under this are quiet (silence or a pause), so unvoiced. The floor is log(1e-5) = -11.5.
QUIET = -5.5
OFFSET = 1

VOICED, UNV, PAUSED, ZERO_NEXT, ZERO_PREVIOUS = 0, 1, 2, 3, 4
CLASS = np.zeros(max(VOCAB.values()) + 1, np.int8)
for symbol, number in VOCAB.items():
    for chars, value in ((UNVOICED, UNV), (PAUSE, PAUSED), (FROM_NEXT, ZERO_NEXT), (FROM_PREVIOUS, ZERO_PREVIOUS)):
        if symbol in chars:
            CLASS[number] = value


def settings(quiet: float = QUIET, offset: int = OFFSET) -> dict:
    """What the rule is, for the manifest."""
    return {"source": "phonemes", "offset_tokens": offset, "quiet_log_rms": quiet, "unvoiced": UNVOICED,
            "pause": PAUSE, "from_next": FROM_NEXT, "from_previous": FROM_PREVIOUS, "and_kokoro_f0_hz_above": 10.0}


def _nearest(classes: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each position, the class of the nearest position before it and after it where `keep`
    is true (-1 where there is none)."""
    before, after = np.full(len(classes), -1, np.int8), np.full(len(classes), -1, np.int8)
    last = -1
    for k in range(len(classes)):
        before[k] = last
        if keep[k]:
            last = classes[k]
    last = -1
    for k in range(len(classes) - 1, -1, -1):
        after[k] = last
        if keep[k]:
            last = classes[k]
    return before, after


def token_classes(ids: np.ndarray, offset: int = OFFSET) -> np.ndarray:
    """The class (VOICED, UNV or PAUSED) of the sound in each token's window (rules 1 and 2)."""
    ids = np.asarray(ids, np.int64)
    held = np.concatenate([ids[offset:], ids[len(ids) - offset:]]) if offset else ids.copy()
    raw = CLASS[held].astype(np.int8)
    before, after = _nearest(raw, raw <= PAUSED)
    out = raw.copy()
    out[raw == ZERO_NEXT] = after[raw == ZERO_NEXT]
    out[raw == ZERO_PREVIOUS] = before[raw == ZERO_PREVIOUS]
    out[out < 0] = PAUSED
    return out


def frame_classes(ids: np.ndarray, durations: np.ndarray, offset: int = OFFSET) -> np.ndarray:
    """The class of each frame: VOICED or UNV. A pause (one pause window, or several in a row) takes
    the nearest sound: its first half the sound before, its second half the sound after (rule 3)."""
    classes = token_classes(ids, offset)
    durations = np.asarray(durations, np.int64)
    frames = np.repeat(classes, durations)
    ends = np.cumsum(durations)
    starts = ends - durations
    k = 0
    while k < len(classes):
        if classes[k] != PAUSED:
            k += 1
            continue
        last = k
        while last + 1 < len(classes) and classes[last + 1] == PAUSED:
            last += 1
        before = classes[k - 1] if k > 0 else UNV
        after = classes[last + 1] if last + 1 < len(classes) else UNV
        n = ends[last] - starts[k]
        frames[starts[k]:ends[last]] = np.where(np.arange(n) < n / 2, before, after)
        k = last + 1
    return frames


def relabel_clip(ids, durations, labels, quiet: float = QUIET, offset: int = OFFSET) -> np.ndarray:
    """New `(frames, 3)` labels of one clip from its Kokoro labels: same pitch values and energy, new voicing."""
    labels = np.asarray(labels, np.float32)
    classes = frame_classes(ids, durations, offset)
    if len(classes) != len(labels):
        raise ValueError(f"the durations cover {len(classes)} frames, the labels have {len(labels)}")
    voiced = (classes == VOICED) & (labels[:, 2] >= quiet) & (labels[:, 1] > 0.5)
    out = labels.copy()
    out[:, 1] = voiced
    out[:, 0] = np.where(voiced, labels[:, 0], 0)
    return out


def _link(old: Path, new: Path):
    """A hard link (no extra disk), or a copy across file systems."""
    try:
        os.link(old, new)
    except OSError:
        shutil.copyfile(old, new)


def relabel(source: Path, out: Path, quiet: float = QUIET, log=print) -> dict:
    """Copy the Kokoro-F0 set `source` to `out` with voicing from the phonemes. The audio, ids and
    durations are hard links; `prosody.npy`, `rows.jsonl`, `done.json` and `manifest.json` are new.
    `source` does not change. Like `build.relabel`, it makes only the shards that are missing."""
    from .build import ARRAYS, atomic_write, npy_bytes, read_rows, sha256

    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve():
        raise ValueError("write the new set to another folder: the source set must not change")
    manifest = json.loads((source / "manifest.json").read_text())
    pitch = manifest["settings"].get("pitch") or {}
    if pitch.get("tracker") != "kokoro" or "voicing" in pitch:
        raise ValueError(f"{source} is not a set with Kokoro's F0 voicing (build --pitch-tracker kokoro)")
    made = {**manifest["settings"], "pitch": {**pitch, "voicing": settings(quiet)}}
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
                shutil.rmtree(new)
            new.mkdir(parents=True)
            rows = read_rows(old)
            ids = np.load(old / "ids.npy", mmap_mode="r")
            durations = np.load(old / "durations.npy", mmap_mode="r")
            labels = np.load(old / "prosody.npy").copy()
            for row in rows:
                if not row["kept"]:
                    continue
                frames = slice(*row["frames"])
                values = relabel_clip(ids[slice(*row["tokens"])], durations[slice(*row["tokens"])], labels[frames], quiet)
                labels[frames] = values
                row["prosody_sha256"] = sha256(values.tobytes())
            hashes = {}
            for array in ARRAYS:
                if array == "prosody":
                    data = npy_bytes(labels)
                    atomic_write(new / "prosody.npy", data)
                    hashes["prosody.npy"] = sha256(data)
                else:
                    _link(old / f"{array}.npy", new / f"{array}.npy")
                    hashes[f"{array}.npy"] = done["files"][f"{array}.npy"]
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            hashes["rows.jsonl"] = sha256(data)
            atomic_write(new / "rows.jsonl", data)
            fresh = {**done, "settings": made, "files": hashes,
                     "relabeled": {"from_files": done["files"], "voicing": "phonemes",
                                   "stats": {"wall_s": round(time.time() - began, 3)}}}
            atomic_write(new / "done.json", json.dumps(fresh, indent=1, ensure_ascii=False).encode())
            made_now += 1
            log(json.dumps({"shard": name, "kept": fresh["kept"], "wall_s": fresh["relabeled"]["stats"]["wall_s"]}))
        shard_sha[str(fresh["shard"])] = sha256(json.dumps(fresh["files"], sort_keys=True))
    result = {**manifest, "settings": made, "made_now": made_now, "shard_sha256": shard_sha,
              "relabeled_from": {"set": str(source), "shard_sha256": manifest["shard_sha256"]}}
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    return result
