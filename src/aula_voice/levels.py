"""The levels of the highs of the voiced frames: an input of the sound part (Config.high_levels)."""

import torch
import torch.nn.functional as F

WINDOW, HOP = 600, 300   # the window of the head: frame t is the samples t * 300 - 150 to t * 300 + 450
FIRST_BIN, BINS, BANDS = 125, 5, 35   # bins of 40 Hz: 35 bands of 200 Hz from 5 to 12 kHz
FLOOR, MEAN, SCALE = 1e-7, -10.5, 2.9   # over the voiced frames of George's set, the levels have a mean near 0 and a spread near 1


def high_levels(wave, voicing):
    """The levels [B, frames, BANDS] of the sound `wave` [B, samples]: the log power of each band, and 0 in an unvoiced frame.
    `voicing` [B, frames] is 1 or 0."""
    frames = voicing.shape[1]
    with torch.autocast(device_type=wave.device.type, enabled=False):
        wave = F.pad(wave.float(), (WINDOW // 4, WINDOW))
        wave = F.pad(wave, (0, max(0, frames * HOP + HOP - wave.shape[1])))
        pieces = wave.unfold(1, WINDOW, HOP)[:, :frames] * torch.hann_window(WINDOW, device=wave.device)
        power = torch.fft.rfft(pieces).abs().square()[..., FIRST_BIN:FIRST_BIN + BINS * BANDS]
        levels = torch.log(power.unflatten(-1, (BANDS, BINS)).mean(-1) + FLOOR)
        return (levels - MEAN) / SCALE * (voicing > 0.5)[..., None]
