"""The levels of the highs of the voiced frames: an input of the sound part (Config.high_levels)."""

import torch
import torch.nn.functional as F

BIN_HZ = 40   # frame t has a window of 25 ms: from a quarter of it before the frame to a quarter after it
LOW = (125, 5, 35)   # (first bin, bins, bands): 35 bands of 200 Hz from 5 to 12 kHz
# A voice at 48 kHz has 8 bands of 1,000 Hz more, from 12 to 20 kHz. The ear joins about 1,400 to 2,000 Hz there, so narrower bands
# say nothing more. George's teacher has almost no sound above 20 kHz.
HIGH = (300, 25, 8)
FLOOR, MEAN, SCALE = 1e-7, -10.5, 2.9   # over the voiced frames of George's set, the levels have a mean near 0 and a spread near 1


def groups(sample_rate):
    return (LOW, HIGH) if sample_rate == 48000 else (LOW,)


def bands(sample_rate):
    """The number of levels of a voice with this sample rate."""
    return sum(count for _, _, count in groups(sample_rate))


def high_levels(wave, voicing, sample_rate=24000):
    """The levels [B, frames, bands] of the sound `wave` [B, samples]: the log power of each band, and 0 in an unvoiced frame.
    `voicing` [B, frames] is 1 or 0. The same sound has the same levels at both sample rates."""
    frames, window = voicing.shape[1], sample_rate // BIN_HZ
    hop = window // 2
    with torch.autocast(device_type=wave.device.type, enabled=False):
        wave = F.pad(wave.float(), (window // 4, window))
        wave = F.pad(wave, (0, max(0, frames * hop + hop - wave.shape[1])))
        pieces = wave.unfold(1, window, hop)[:, :frames] * torch.hann_window(window, device=wave.device)
        power = (torch.fft.rfft(pieces).abs() * (24000 / sample_rate)).square()
        power = torch.cat([power[..., first:first + bins * count].unflatten(-1, (count, bins)).mean(-1)
                           for first, bins, count in groups(sample_rate)], dim=-1)
        return (torch.log(power + FLOOR) - MEAN) / SCALE * (voicing > 0.5)[..., None]
