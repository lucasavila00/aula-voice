"""The rule of Config.envelope_movement: the fast movement of the spectral envelope, made larger where it is too small.

The head makes a mouth movement (from "i" to "o" in "With only") smoother than the teacher: the envelope moves too little
from 12 to 25 times a second, and a glide sounds like a pitch corrector. The rule sees only the log magnitudes of the head
and the voicing of each frame, and it changes only voiced frames. aula's engine has the same steps
(crates/aula-voice-tts/src/movement.rs), and so has the ONNX graph.

Each run of voiced frames is alone. A filter that needs a frame before or after the run takes the first or the last one of
the run.

1. The level (dB) of the head in 36 bands, 86 Hz to 9.2 kHz.
2. Its fast movement: a band-pass filter over 9 frames (KERNEL), less the mean of the bands below 4 kHz.
3. The size of this movement: the root mean square over the bands below 4 kHz and 7 frames.
4. Where the size is below Config.envelope_movement (dB), the movement gets larger, up to 3 times. The change is 6 dB at most.
5. The mean power of each band over the run stays, and the power of each frame stays.
"""

import math

import torch
from torch.nn import functional as F

BANDS = 36
LOWEST_MEL, HIGHEST_MEL = 130.0, 2990.0   # the centres of the first and the last band
HALF_WIDTH = 0.13   # of a band, as a part of its centre
MIN_HALF_WIDTH = 200.0   # Hz: a band never has one harmonic only
LOW = 4000.0   # Hz: the bands that measure the movement
TAPER = 1500.0   # Hz: above the last centre, the change falls to 0 over this
REACH, SMOOTH_REACH, EDGE = 4, 3, 3   # frames
MOST = 2.0   # the largest gain: the movement is 3 times as large
LIMIT = 6.0   # dB
QUIET = 0.2   # dB: no division by a smaller size
FLOOR = 1e-9
DB = 10 / math.log(10)   # dB of a power for each unit of its logarithm


def _gaussian(sigma):
    value = [math.exp(-0.5 * (t / sigma) ** 2) for t in range(-REACH, REACH + 1)]
    return [v / sum(value) for v in value]


def _kernel():
    """The difference of two Gaussians (0.5 and 1.6 frames): 0 for a level that stays. Its largest response up to 40 Hz is 1 (near 18 Hz)."""
    value = [a - b for a, b in zip(_gaussian(0.5), _gaussian(1.6))]
    peak = max(abs(sum(v * math.cos(2 * math.pi * hz * t / 80) for t, v in enumerate(value, -REACH))) for hz in range(41))
    return [v / peak for v in value]


KERNEL = _kernel()
SMOOTH = [(1 - math.cos(2 * math.pi * i / 8)) / 8 for i in range(1, 8)]
CENTRES = [700 * (10 ** ((LOWEST_MEL + i * (HIGHEST_MEL - LOWEST_MEL) / (BANDS - 1)) / 2595) - 1) for i in range(BANDS)]
LOW_BANDS = sum(centre < LOW for centre in CENTRES)


def bands(c):
    """(down, up): the weights of the bins in each band [bins, BANDS], and of the bands in each bin [BANDS, bins]. They are
    made as plain numbers, so the ONNX graph has two constants."""
    frequency = [k * c.sample_rate / c.istft_fft for k in range(c.istft_fft // 2 + 1)]
    down, up = [], [[0.0] * len(frequency) for _ in CENTRES]
    for centre in CENTRES:
        weights = [max(0.0, 1 - abs(hz - centre) / max(HALF_WIDTH * centre, MIN_HALF_WIDTH)) for hz in frequency]
        down.append([weight / sum(weights) for weight in weights])
    for k, hz in enumerate(frequency):
        after = sum(centre <= hz for centre in CENTRES)
        if after == 0:
            up[0][k] = 1.0
        elif after == BANDS:
            up[-1][k] = max(0.0, 1 - (hz - CENTRES[-1]) / TAPER)
        else:
            part = (hz - CENTRES[after - 1]) / (CENTRES[after] - CENTRES[after - 1])
            up[after - 1][k], up[after][k] = 1 - part, part
    return torch.tensor(list(zip(*down)), dtype=torch.float32), torch.tensor(up, dtype=torch.float32)


def neighbours(voiced, reach):
    """[B, T] for each of the offsets -reach .. reach: the index of the frame there, held at the ends of the voiced run."""
    here = torch.cumsum(torch.ones_like(voiced, dtype=torch.int64), 1) - 1
    padded = F.pad(voiced.to(torch.int64), (1, 1))   # frame t is at t + 1
    sides = []
    for step in (-1, 1):
        at, side = here, []
        for _ in range(reach):
            at = at + step * padded.gather(1, at + 1 + step)
            side.append(at)
        sides.append(side)
    return sides[0][::-1] + [here] + sides[1]


def fast_movement(level, voiced):
    """(near, moved, size) of a level in dB [B, T, BANDS]: the neighbours of each frame, the fast movement of each band and
    its size [B, T] (steps 2 and 3). Only the voiced frames mean something."""
    near = neighbours(voiced, REACH)
    moved = sum(weight * level.gather(1, at[..., None].expand_as(level)) for weight, at in zip(KERNEL, near))
    moved = moved - moved[..., :LOW_BANDS].mean(-1, keepdim=True)
    square = moved[..., :LOW_BANDS].square().mean(-1)
    first = REACH - SMOOTH_REACH
    size = torch.sqrt(sum(weight * square.gather(1, at) for weight, at in zip(SMOOTH, near[first:])) + 1e-12)
    return near, moved, size


def movement_change(c, log_magnitude, aperiodic, condition, mask=None):
    """What to add to both log magnitudes of the head [B, T, bins]: 0 in an unvoiced frame and in the padding."""
    voiced = condition[..., 1] >= 0.5
    if mask is not None:
        voiced = voiced & mask
    down, up = (weights.to(log_magnitude.device) for weights in bands(c))
    power = torch.exp(2 * log_magnitude.float()) + torch.exp(2 * aperiodic.float())
    band = power @ down + FLOOR
    level = DB * torch.log(band)
    near, moved, size = fast_movement(level, voiced)
    gain = (c.envelope_movement / size.clamp_min(QUIET) - 1).clamp(0.0, MOST)
    # The first and the last frames of a run change less: 1/3, 2/3, then all.
    before, after = near[REACH] - near[REACH - EDGE + 1], near[REACH + EDGE - 1] - near[REACH]
    gain = gain * (1 + torch.minimum(before, after)).to(gain.dtype) / EDGE
    change = LIMIT * torch.tanh(moved * gain[..., None] / LIMIT)
    # The mean power of each band over the run stays.
    start = voiced & (near[REACH - 1] == near[REACH])
    run = torch.cumsum(start.to(torch.int64), 1)[..., None].expand_as(band)
    inside = voiced[..., None].to(band.dtype)

    def total(value):
        return torch.zeros_like(F.pad(value, (0, 0, 0, 1))).scatter_add(1, run, value * inside).gather(1, run) + FLOOR

    change = change - DB * torch.log(total(band * torch.exp(change / DB)) / total(band))
    change = change @ up
    # The power of each frame stays.
    change = change - DB * torch.log((power * torch.exp(change / DB) + FLOOR).sum(-1, keepdim=True)
                                     / (power + FLOOR).sum(-1, keepdim=True))
    return change * inside / (2 * DB)
