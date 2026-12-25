"""Training data: the clips of a data folder made by `aula_voice.data` (see data/build.py).

`continuous_pitch`, `collate` and `BucketSampler` are changed from tiny-voca's
src/tiny_voca/data.py (https://github.com/n4ze3m/tiny-voca, Apache-2.0, see NOTICE). `Clips`
is new: it reads the shards instead of tiny-voca's feature files.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .config import Config
from .data.build import from_pcm
from .text import VOWEL_IDS

ARRAYS = ("audio", "ids", "durations", "prosody")
PITCH_LABELS = ("tracker", "kokoro", "exact")
_VOWEL = np.zeros(1 << 16, dtype=bool)
_VOWEL[VOWEL_IDS] = True


def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45):
    """Clean a pitch track and make it continuous (tiny-voca, unchanged).

    ``pitch`` is log(F0/reference) on voiced frames. Values further than ``tolerance`` (about 0.65
    octave) from the local median are tracker errors (octave jumps); they stay voiced but their
    value is not trusted. Untrusted and unvoiced frames are filled by linear interpolation. Returns
    ``(curve, trusted)``. With ``tolerance=None`` (Kokoro's own F0, issue #63) every voiced frame is
    trusted and keeps its value; only the unvoiced frames are filled.
    """
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if tolerance is not None and int(voiced.sum()) >= 3:
        values = pitch[voiced]
        padded = torch.nn.functional.pad(values[None, None], (window // 2, window // 2), mode="replicate")[0, 0]
        median = padded.unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(values - median).abs() > tolerance]] = False
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default), trusted.float()
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    curve = pitch[a] * (1 - weight) + pitch[b] * weight
    return curve, trusted.float()


def to_float(audio):
    """Audio as float32: the shards hold 16-bit PCM (format 2) or float32 (format 1)."""
    audio = np.asarray(audio)
    if audio.dtype == np.int16:
        return from_pcm(audio)
    return audio.astype(np.float32, copy=False)


class Clips:
    """The kept clips of one split of a data folder (its `manifest.json`).

    `preload` reads the arrays into memory (int16 audio: about 4.3 GB for 25 h); otherwise they
    are memory-mapped, which is slow on a network mount such as Google Drive.
    """

    def __init__(self, root, split, config: Config = Config(), preload=True, pitch_labels="tracker"):
        """`pitch_labels`: "tracker" (runs 0 to 3: pYIN or RMVPE, with tiny-voca's corrections of tracker
        errors) or "kokoro" (run 4, issue #63: Kokoro's own F0 curve, used as it is; the set must be made
        with Kokoro's F0 curve) or "exact" (issue #143: the RMVPE pitch and phoneme voicing of a set made
        with `build`, used as it is). These labels need `config.voiced_vowels` off. None: those of the set."""
        if pitch_labels not in (None, *PITCH_LABELS):
            raise ValueError(f"pitch_labels must be one of {PITCH_LABELS}")
        self.root, self.split, self.config = Path(root), split, config
        manifest = json.loads((self.root / "manifest.json").read_text())
        tracker = (manifest["settings"].get("pitch") or {}).get("tracker", "pyin")
        exact = (manifest["settings"].get("pitch") or {}).get("labels") == "exact"
        wanted = "exact" if exact else "kokoro" if tracker == "kokoro" else "tracker"
        pitch_labels = self.pitch_labels = pitch_labels or wanted
        # A timing model reads tokens and durations only, so the pitch labels are not checked.
        if config.parts != "durations":
            if pitch_labels != wanted:
                raise ValueError(f"the data has {tracker} pitch labels: use pitch_labels={wanted} (train.py --pitch-labels)")
            if pitch_labels != "tracker" and config.voiced_vowels:
                raise ValueError("Kokoro's voicing needs no vowel rule: use a Config with voiced_vowels=False")
        labels = "own-sound" if "durations" in manifest["settings"] else "kokoro"
        if labels != config.duration_labels:
            raise ValueError(f"the data has {labels} durations, the model has duration_labels="
                             f"{config.duration_labels} (issue #81)")
        audio = manifest["settings"]["audio"]
        for key, value in audio.items():
            if getattr(config, key) != value:
                raise ValueError(f"the data was made with {key}={value}, the model has {getattr(config, key)}")
        excluded = set(manifest["excluded_ids"])
        self.shards, self.rows = [], []
        for number, name in enumerate(manifest["shard_dirs"]):
            directory = self.root / name
            rows = [json.loads(line) for line in (directory / "rows.jsonl").read_text(encoding="utf-8").splitlines()
                    if line]
            rows = [r for r in rows if r["kept"] and r["id"] not in excluded and r["split"] == split]
            if not rows:
                self.shards.append(None)
                continue
            # `condition.npy` (issue #120, data/ownpitch.py): the student's own hard prosody for the audio.
            # A timing model loads the token ids and the durations only.
            names = ("ids", "durations") if config.parts == "durations" else (*ARRAYS, "condition")
            self.shards.append({k: np.load(directory / f"{k}.npy", mmap_mode=None if preload else "r")
                                for k in names if k in ARRAYS or (directory / f"{k}.npy").is_file()})
            for row in rows:
                tokens = row["tokens"][1] - row["tokens"][0]
                frames = row["frames"][1] - row["frames"][0]
                if row["audio"][1] - row["audio"][0] != frames * config.hop:
                    raise ValueError(f"{row['id']}: the audio is not {frames} frames of {config.hop} samples")
                if not 0 < tokens <= config.max_tokens or not 0 < frames <= config.max_frames:
                    raise ValueError(f"{row['id']}: outside the model's limits")
                self.rows.append({"shard": number, "speed": float(row.get("speed", 1.0)),
                                  **{k: row[k] for k in ("id", "text", "audio", "tokens", "frames")}})
        self.lengths = [r["frames"][1] - r["frames"][0] for r in self.rows]
        # What the data is: a resumed run must read the same clips.
        self.fingerprint = hashlib.sha256(
            json.dumps([split, manifest["shard_sha256"], sorted(excluded)], sort_keys=True).encode()).hexdigest()

    def __len__(self):
        return len(self.rows)

    def leave_out(self, rows):
        """Remove clips by their index. The files of the set do not change."""
        out = set(rows)
        self.rows = [r for i, r in enumerate(self.rows) if i not in out]
        self.lengths = [n for i, n in enumerate(self.lengths) if i not in out]

    def __getitem__(self, index):
        row, c = self.rows[index], self.config
        arrays = self.shards[row["shard"]]
        ids = np.asarray(arrays["ids"][slice(*row["tokens"])], dtype=np.int64)
        durations = np.asarray(arrays["durations"][slice(*row["tokens"])], dtype=np.int64)
        if c.parts == "durations":
            frames = row["frames"][1] - row["frames"][0]
            if int(durations.sum()) != frames or durations.min() < 1:
                raise ValueError(f"{row['id']}: the durations do not cover the frames")
            if max(ids) >= c.vocab_size or min(ids) < 0:
                raise ValueError(f"{row['id']}: a token is outside the table")
            return {"tokens": torch.from_numpy(ids), "durations": torch.from_numpy(durations),
                    "speaker": 0, "speed": row["speed"]}
        labels = torch.from_numpy(np.array(arrays["prosody"][slice(*row["frames"])], dtype=np.float32))
        wave = torch.from_numpy(to_float(arrays["audio"][slice(*row["audio"])]).copy())
        frames = len(labels)
        if int(durations.sum()) != frames or durations.min() < 1:
            raise ValueError(f"{row['id']}: the durations do not cover the frames")
        if max(ids) >= c.vocab_size or min(ids) < 0:
            raise ValueError(f"{row['id']}: a token is outside the table")
        exact = self.pitch_labels != "tracker"
        # Kokoro's F0: no outlier test, every voiced frame counts fully; only unvoiced frames are filled.
        pitch, trusted = continuous_pitch(labels[:, 0], labels[:, 1], tolerance=None if exact else 0.45)
        voiced = labels[:, 1]
        if c.voiced_vowels:
            # tiny-voca: the pitch tracker misses low, creaky vowels; a vowel is voiced. Its pitch
            # stays interpolated and untrusted.
            vowel = torch.from_numpy(np.repeat(_VOWEL[ids], durations))
            voiced = torch.maximum(voiced, vowel.float())
        item = {
            "tokens": torch.from_numpy(ids),
            "durations": torch.from_numpy(durations),
            "speaker": 0,
            # Kokoro's speed for this clip: its durations are about the speed-1 durations / speed.
            "speed": row["speed"],
            "wave": wave,
            # Continuous log pitch, voiced flag, normalized log energy.
            "prosody": torch.stack((pitch, voiced, (labels[:, 2] - c.energy_mean) / c.energy_scale), dim=-1),
            "pitch_trusted": trusted,
        }
        if "condition" in arrays:
            item["condition"] = torch.from_numpy(np.array(arrays["condition"][slice(*row["frames"])], dtype=np.float32))
        return item


def collate(items, device="cpu"):
    timing = "prosody" not in items[0]
    keys = ("tokens", "durations") if timing else ("tokens", "durations", "prosody", "pitch_trusted", "wave")
    batch = {key: pad_sequence([x[key] for x in items], batch_first=True).to(device) for key in keys}
    if not timing and all("condition" in x for x in items):
        batch["condition"] = pad_sequence([x["condition"] for x in items], batch_first=True).to(device)
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items], device=device)
    if timing:
        batch["frame_lengths"] = torch.tensor([int(x["durations"].sum()) for x in items], device=device)
    else:
        batch["frame_lengths"] = torch.tensor([x["prosody"].shape[0] for x in items], device=device)
    batch["speakers"] = torch.tensor([x["speaker"] for x in items], device=device)
    batch["speeds"] = torch.tensor([float(x.get("speed", 1.0)) for x in items], device=device)
    return batch


class BucketSampler:
    """Random batches of similar length under a padded-frame budget (tiny-voca, unchanged).

    Sampling is with replacement from pools; the generator state and the batches not yet used are
    in the checkpoint, so a resumed run sees the same data.
    """

    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []

    def next(self):
        if not self.pending:
            indices = sorted(torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(),
                             key=lambda i: self.lengths[i])
            batches, current = [], []
            for index in indices:
                if current and (len(current) == self.max_batch
                                or (len(current) + 1) * self.lengths[index] > self.frame_budget):
                    batches.append(current)
                    current = []
                current.append(index)
            batches.append(current)
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]
