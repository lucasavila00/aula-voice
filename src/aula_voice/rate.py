"""Speech at 48 kHz cut to 24 kHz, for the models and the labels that work at 24 kHz."""

import math

import torch
from torch.nn import functional as F

WIDTH, CUT = 6, 0.99  # the zero crossings of the filter on each side, and its cutoff as a part of 12 kHz


def _filter() -> torch.Tensor:
    reach = math.ceil(WIDTH * 2 / CUT)
    t = (torch.arange(-reach, reach + 1, dtype=torch.double) / 2 * CUT).clamp(-WIDTH, WIDTH)
    return torch.sinc(t) * torch.cos(t * math.pi / WIDTH / 2) ** 2 * CUT / 2


def half_rate(wave: torch.Tensor) -> torch.Tensor:
    """`[..., samples]` at 48 kHz as `[..., ceil(samples / 2)]` at 24 kHz. The filter is that of `torchaudio.functional.resample`
    (its defaults), which made the 24 kHz clips of George's sets: the result is the stored clip."""
    kernel = _filter().to(wave)
    reach = len(kernel) // 2
    flat = F.pad(wave.reshape(-1, 1, wave.shape[-1]), (reach, reach))
    return F.conv1d(flat, kernel[None, None], stride=2).reshape(*wave.shape[:-1], -1)
