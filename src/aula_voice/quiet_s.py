"""A target for the head with no metallic buzz in the "s" (`aula_voice.train --quiet-s`, issue #228).

The head makes noise only above Config.unvoiced_noise (4,000 Hz) in a frame with no voice. Between 1,500 and 4,000 Hz, a part of
its harmonics stays in an "s", at the pitch. Here those bins become noise too. It is a target of training only: the head learns
to make this sound, and no release has the rule."""

import torch
from torch.nn import functional as F

from .model import hann, istft_crop, noise_limit
from .text import VOCAB

NOISE_FROM = 1500.0   # Hz. Chosen by ear: from 4,000 Hz the "s" has the buzz, and from 500 Hz or 0 it has pops
AREA = (3, 9)   # the frames and the bins of the mean that gives the noise its level
HISSES, BURSTS = [VOCAB[s] for s in "szʃʒ"], [VOCAB[s] for s in "ʧʤ"]
STARTED = 1 / 16   # of the largest power in a ʧ or ʤ: the frame of its burst


def owners(durations, frames):
    """The token of each frame [B, frames]."""
    frame = torch.arange(frames, device=durations.device).expand(len(durations), frames).contiguous()
    return torch.searchsorted(durations.cumsum(1), frame, right=True).clamp(max=durations.shape[1] - 1)


def hissing(tokens, durations, power):
    """The frames [B, T] of s, z, ʃ and ʒ, and those of ʧ and ʤ after their burst. A p, t or k is not in them: the mean over the
    frames would fill the silence before it. `power` [B, T]: that of the sound above NOISE_FROM."""
    owner = owners(durations, power.shape[1])
    symbol = tokens.gather(1, owner)
    largest = torch.zeros(durations.shape, dtype=power.dtype, device=power.device).scatter_reduce(1, owner, power, "amax")
    loud = power >= largest.gather(1, owner) * STARTED
    count = loud.long().cumsum(1)
    first = (durations.cumsum(1) - durations).gather(1, owner)   # the first frame of the token
    before = F.pad(count, (1, 0)).gather(1, first)
    started = count - loud.long() - before > 0   # a loud frame is before this one, in the same token
    return torch.isin(symbol, torch.tensor(HISSES, device=tokens.device)) | (torch.isin(symbol, torch.tensor(BURSTS, device=tokens.device)) & started)


def quiet_s(wave, head, tokens, durations, condition, mask):
    """`wave` [B, samples] of a voice with Config.unvoiced_noise, with only noise from NOISE_FROM in the hissing frames with no
    voice. Each new bin has the mean power that the sound has around it (AREA, over those frames only). The power of the head's
    own bins is not the right level: its two parts, and its frames that overlap, cancel in part."""
    c = head.config
    size, pad = c.istft_fft, (c.istft_fft - c.hop) // 2
    window = hann(size, wave.device)
    spectrum = torch.fft.rfft(F.pad(wave, (pad, pad)).unfold(-1, size, c.hop)[:, :mask.shape[1]] * window)
    power = spectrum.abs().square()
    frequency = torch.arange(head.bins, device=wave.device) * c.sample_rate / size
    rows = (noise_limit(c, condition, mask) == c.unvoiced_noise) & mask
    rows = (rows & hissing(tokens, durations, power[..., frequency >= NOISE_FROM].sum(-1)))[..., None].to(wave.dtype)

    def around(value):
        return F.avg_pool2d(value[:, None], AREA, stride=1, padding=(AREA[0] // 2, AREA[1] // 2))[:, 0]

    level = (around(power * rows) / around(rows.expand(power.shape)).clamp_min(1e-9)).clamp_min(0.0).sqrt()
    changed = (rows > 0) & (frequency >= NOISE_FROM) & (frequency <= c.unvoiced_noise)
    spectrum = torch.where(changed, head.noise_rows(mask.shape[1]) * level, spectrum)
    return istft_crop(torch.fft.irfft(spectrum, n=size), window, c.hop, mask.shape[1], mask)
