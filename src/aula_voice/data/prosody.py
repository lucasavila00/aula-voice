"""Pitch, voicing and energy labels at the student's frame: frame t is samples [t * hop, (t + 1) * hop).

Changed from tiny-voca's `extract` (src/tiny_voca/prepare.py, Apache-2.0): the same pYIN pitch
tracker and RMS energy, with the same settings and the same encoding, but at hop 300 and window
1,200 (docs/model.md), and with each analysis window centred on the middle of its frame
(sample t * hop + hop / 2) instead of on its first sample.
"""

import time

import numpy as np

from ..config import Config

LOG_FLOOR = 1e-5


def prosody(wave: np.ndarray, frames: int, config: Config = Config()) -> np.ndarray:
    """`(frames, 3)` float32: log(F0 / 200 Hz) on voiced frames (else 0), voicing (0 or 1), and
    log RMS energy."""
    import librosa

    c = config
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError("expected finite mono audio")
    if len(wave) > frames * c.hop:
        raise ValueError("audio is longer than its frames")
    # Frame t covers [t*hop - (n_fft - hop)/2, t*hop + (n_fft + hop)/2): its centre is t*hop + hop/2.
    side = (c.n_fft - c.hop) // 2
    padded = np.pad(wave.astype(np.float32), (side, frames * c.hop - len(wave) + side))
    f0, voiced, _ = librosa.pyin(
        padded, fmin=c.f0_min, fmax=c.f0_max, sr=c.sample_rate, frame_length=c.n_fft, hop_length=c.hop, center=False
    )
    rms = librosa.feature.rms(y=padded, frame_length=c.n_fft, hop_length=c.hop, center=False)[0]
    if len(f0) != frames or len(rms) != frames:
        raise RuntimeError(f"expected {frames} frames, got {len(f0)} and {len(rms)}")
    pitch = np.where(
        voiced, np.log(np.maximum(np.nan_to_num(f0, nan=c.pitch_reference_hz), 1) / c.pitch_reference_hz), 0
    )
    return np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, LOG_FLOOR))), axis=-1).astype(np.float32)


def timed_prosody(wave: np.ndarray, frames: int) -> tuple[np.ndarray, float]:
    """`prosody`, and the CPU seconds it took (for a process pool)."""
    started = time.process_time()
    return prosody(wave, frames), time.process_time() - started
