"""A target for the head with no metallic buzz in the "s" (`aula_voice.train --quiet-s`, issue #228).

The head makes noise only above Config.unvoiced_noise (4,000 Hz) in a frame with no voice. Between 1,500 and 4,000 Hz, a part of
its harmonics stays in an "s", at the pitch. Here those bins become noise too. It is a target of training only: the head learns
to make this sound, and no release has the rule."""

import torch
from torch.nn import functional as F

from .model import hann, istft_crop, noise_limit

NOISE_FROM = 1500.0   # Hz. Chosen by ear: from 4,000 Hz the "s" has the buzz, and from 500 Hz or 0 it has pops
AREA = (3, 9)   # the frames and the bins of the mean that gives the noise its level


def quiet_s(wave, head, condition, mask):
    """`wave` [B, samples] of a voice with Config.unvoiced_noise, with only noise from NOISE_FROM in the frames with no
    voice. Each new bin has the mean power that the sound has around it (AREA, over those frames only). The power of the head's
    own bins is not the right level: its two parts, and its frames that overlap, cancel in part. The mean also makes a p, t or k
    softer. The voice sounds better so than with a rule for the "s" only."""
    c = head.config
    size, pad = c.istft_fft, (c.istft_fft - c.hop) // 2
    window = hann(size, wave.device)
    spectrum = torch.fft.rfft(F.pad(wave, (pad, pad)).unfold(-1, size, c.hop)[:, :mask.shape[1]] * window)
    power = spectrum.abs().square()
    frequency = torch.arange(head.bins, device=wave.device) * c.sample_rate / size
    rows = ((noise_limit(c, condition, mask) == c.unvoiced_noise) & mask)[..., None].to(wave.dtype)

    def around(value):
        return F.avg_pool2d(value[:, None], AREA, stride=1, padding=(AREA[0] // 2, AREA[1] // 2))[:, 0]

    level = (around(power * rows) / around(rows.expand(power.shape)).clamp_min(1e-9)).clamp_min(0.0).sqrt()
    changed = (rows > 0) & (frequency >= NOISE_FROM) & (frequency <= c.unvoiced_noise)
    spectrum = torch.where(changed, head.noise_rows(mask.shape[1]) * level, spectrum)
    return istft_crop(torch.fft.irfft(spectrum, n=size), window, c.hop, mask.shape[1], mask)
