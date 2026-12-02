"""Pitch, voicing and energy labels at the student's frame: frame t is samples [t * hop, (t + 1) * hop).

Changed from tiny-voca's `extract` (src/tiny_voca/prepare.py, Apache-2.0): the same pYIN pitch
tracker and RMS energy, with the same settings and the same encoding, but at hop 300 and window
1,200 (docs/model.md), and with each analysis window centred on the middle of its frame
(sample t * hop + hop / 2) instead of on its first sample.

The pitch tracker is pYIN by default. A neural tracker (rmvpe.py, issue #33) can give the pitch and
voicing instead: pass it as `tracker`. The energy is always the same RMS.
"""

import time

import numpy as np

from ..config import Config

LOG_FLOOR = 1e-5
TRACKERS = ("pyin", "rmvpe")


def pad_to_frames(wave: np.ndarray, frames: int, c: Config) -> np.ndarray:
    """The clip, padded so that analysis frame t of length n_fft (hop `hop`, not centred) has its
    centre at sample t * hop + hop / 2."""
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError("expected finite mono audio")
    if len(wave) > frames * c.hop:
        raise ValueError("audio is longer than its frames")
    # Frame t covers [t*hop - (n_fft - hop)/2, t*hop + (n_fft + hop)/2): its centre is t*hop + hop/2.
    side = (c.n_fft - c.hop) // 2
    return np.pad(wave.astype(np.float32), (side, frames * c.hop - len(wave) + side))


def pyin(padded: np.ndarray, frames: int, c: Config) -> tuple[np.ndarray, np.ndarray]:
    """pYIN on the padded clip: `(f0 Hz, NaN where unvoiced [frames], voiced [frames])`."""
    import librosa

    f0, voiced, _ = librosa.pyin(
        padded, fmin=c.f0_min, fmax=c.f0_max, sr=c.sample_rate, frame_length=c.n_fft, hop_length=c.hop, center=False
    )
    if len(f0) != frames:
        raise RuntimeError(f"expected {frames} frames, got {len(f0)}")
    return f0, voiced


def energy(padded: np.ndarray, frames: int, c: Config) -> np.ndarray:
    import librosa

    rms = librosa.feature.rms(y=padded, frame_length=c.n_fft, hop_length=c.hop, center=False)[0]
    if len(rms) != frames:
        raise RuntimeError(f"expected {frames} frames, got {len(rms)}")
    return rms


def encode(f0: np.ndarray, voiced: np.ndarray, rms: np.ndarray, c: Config) -> np.ndarray:
    """`(frames, 3)` float32: log(F0 / reference) on voiced frames (else 0), voicing, log RMS."""
    voiced = np.asarray(voiced, dtype=bool)
    pitch = np.where(
        voiced, np.log(np.maximum(np.nan_to_num(f0, nan=c.pitch_reference_hz), 1) / c.pitch_reference_hz), 0
    )
    return np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, LOG_FLOOR))), axis=-1).astype(np.float32)


def prosody(wave: np.ndarray, frames: int, config: Config = Config(), tracker=None) -> np.ndarray:
    """`(frames, 3)` float32: log(F0 / 200 Hz) on voiced frames (else 0), voicing (0 or 1), and
    log RMS energy. `tracker`: None for pYIN, or an object with `f0(wave, frames) -> (f0 Hz,
    voiced)` at the same frame centres (rmvpe.Rmvpe)."""
    c = config
    padded = pad_to_frames(wave, frames, c)
    if tracker is None:
        f0, voiced = pyin(padded, frames, c)
    else:
        f0, voiced = tracker.f0(np.asarray(wave, np.float32), frames)
        if len(f0) != frames or len(voiced) != frames:
            raise RuntimeError(f"expected {frames} frames, got {len(f0)} and {len(voiced)}")
    return encode(f0, voiced, energy(padded, frames, c), c)


def timed_prosody(wave: np.ndarray, frames: int) -> tuple[np.ndarray, float]:
    """`prosody`, and the CPU seconds it took (for a process pool)."""
    started = time.process_time()
    return prosody(wave, frames), time.process_time() - started
