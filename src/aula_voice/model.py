"""The student: tiny-voca's acoustic model with a ConvNeXt + inverse STFT head.

The body (text encoder, duration predictor, frame transformers A and B, pitch, voicing and energy)
is tiny-voca's (https://github.com/n4ze3m/tiny-voca, Apache-2.0, see NOTICE), changed only where the
front end changes: the tokens are Kokoro's (stress marks are tokens, so there is no stress input),
and every token has at least one frame, as in Kokoro, so the duration predictor has one output.

The head replaces tiny-voca's source-filter synthesizer: 8 ConvNeXt blocks over frame transformer
B's output with the pitch, voicing and energy, then a log magnitude and a phase per bin, then an
inverse STFT (window 1,200, hop 300, at 24 kHz). The same tokens give the same audio.
`Config.head = "convnext-src"` adds a harmonic source at F0 (issue #78): its STFT is an input of the
ConvNeXt head, and its phase is the base of the output phase (ConvNeXtSourceHead, issue #90).

Tensors: hidden [B,T,C], frame features [B,T], waveform [B,S]. Frame t covers samples
[t*hop, (t+1)*hop) of the output.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import FLOW, Config
from .levels import bands
from .text import VOWEL_IDS


class UtteranceTooLong(ValueError):
    """The utterance needs more frames than ``max_frames``: split the input."""


def length_mask(lengths, size=None):
    size = int(lengths.max()) if size is None else size
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


# --- tiny-voca's body ------------------------------------------------------------------------------


def rotary_table(size, width, device):
    inverse = 1.0 / (10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width))
    angle = torch.arange(size, device=device, dtype=torch.float32)[:, None] * inverse[None]
    return angle.cos(), angle.sin()


def rotate(x, table):
    cos, sin = table[0].to(x.dtype), table[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, channels, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(channels, 3 * channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x, mask, table):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            rotate(q, table), rotate(k, table), v,
            attn_mask=None if mask is None else mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.channels)
        self.attention = Attention(c.channels, c.heads, c.dropout)
        self.norm2 = nn.LayerNorm(c.channels)
        self.depthwise = nn.Conv1d(c.channels, c.channels, c.kernel, padding=c.kernel // 2, groups=c.channels)
        self.expand = nn.Linear(c.channels, c.feedforward)
        self.project = nn.Linear(c.feedforward, c.channels)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, mask, table):
        if mask is None:
            x = x + self.dropout(self.attention(self.norm1(x), None, table))
            y = self.depthwise(self.norm2(x).transpose(1, 2)).transpose(1, 2)
            return x + self.dropout(self.project(self.dropout(F.gelu(self.expand(y)))))
        keep = mask[..., None]
        x = (x + self.dropout(self.attention(self.norm1(x), mask, table))) * keep
        y = self.depthwise((self.norm2(x) * keep).transpose(1, 2)).transpose(1, 2)
        y = self.project(self.dropout(F.gelu(self.expand(y))))
        return (x + self.dropout(y)) * keep


class Stack(nn.Module):
    def __init__(self, c, layers):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c) for _ in range(layers))
        self.norm = nn.LayerNorm(c.channels)
        self.width = c.channels // c.heads

    def forward(self, x, mask):
        table = rotary_table(x.shape[1], self.width, x.device)
        for block in self.blocks:
            x = block(x, mask, table)
        out = self.norm(x)
        return out if mask is None else out * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, c, outputs):
        super().__init__()
        p = c.predictor_channels
        self.conv1 = nn.Conv1d(c.channels, p, 3, padding=1)
        self.conv2 = nn.Conv1d(p, p, 3, padding=1)
        self.norm1, self.norm2 = nn.LayerNorm(p), nn.LayerNorm(p)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(p, outputs)

    def forward(self, x, mask):
        if mask is None:
            x = self.conv1(x.transpose(1, 2)).transpose(1, 2)
            x = self.drop(self.norm1(F.gelu(x)))
            x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
            return self.out(self.drop(self.norm2(F.gelu(x))))
        x = self.conv1((x * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm1(F.gelu(x))) * mask[..., None]
        x = self.conv2(x.transpose(1, 2)).transpose(1, 2)
        x = self.drop(self.norm2(F.gelu(x)))
        return self.out(x) * mask[..., None]


# --- The head --------------------------------------------------------------------------------------


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels, inner, kernel, scale):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.expand = nn.Linear(channels, inner)
        self.project = nn.Linear(inner, channels)
        self.gamma = nn.Parameter(torch.full((channels,), scale))

    def forward(self, x, mask):
        y = x if mask is None else x * mask[..., None]
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        return x + self.gamma * self.project(F.gelu(self.expand(self.norm(y))))


def overlap_add(frames, hop):
    """Overlap-add of frames [B, T, K*hop] with a hop of 1/K frame: [B, (T+K-1)*hop]. K is 4 for the
    default head (window 1,200, hop 300)."""
    b, t, size = frames.shape
    parts = size // hop
    chunks = frames.reshape(b, t, parts, hop)
    out = sum(F.pad(chunks[:, :, k], (0, 0, k, parts - 1 - k)) for k in range(parts))
    return out.reshape(b, (t + parts - 1) * hop)


def hann(size, device=None):
    """The periodic Hann window, built from its formula (no stored constant in the ONNX graph)."""
    n = torch.arange(size, device=device, dtype=torch.float32)
    return 0.5 - 0.5 * torch.cos(2 * math.pi * n / size)


def istft_crop(frames, window, hop, total, mask=None):
    """Windowed frames [B,T,K*hop] to audio [B, T*hop]: overlap-add, divide by the window sum,
    and drop (window - hop) / 2 samples at each end, so frame t is centred in [t*hop, (t+1)*hop).
    With a frame mask [B,T], the window sum of each row counts only its own frames."""
    wave = overlap_add(frames * window, hop)
    ones = torch.ones_like(frames[:1, :, :1]) if mask is None else mask[..., None].to(frames.dtype)
    ones = ones * window.square()
    envelope = overlap_add(ones, hop)
    pad = (window.shape[-1] - hop) // 2
    return (wave / envelope.clamp_min(1e-8))[:, pad:pad + total * hop]


class Head(nn.Module):
    """Frame features to audio: ConvNeXt blocks, log magnitude and phase, inverse STFT."""

    outputs = 2   # values for each bin: log magnitude and phase
    row_envelope = False   # the window sum of the inverse STFT over each row's own frames (ConvNeXtSourceHead)

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.bins = c.istft_fft // 2 + 1
        self.embed = nn.Conv1d(c.channels + 3, c.head_channels, c.head_kernel, padding=c.head_kernel // 2)
        self.norm_in = nn.LayerNorm(c.head_channels)
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(c.head_channels, c.head_inner, c.head_kernel, 1.0 / c.head_blocks) for _ in range(c.head_blocks)
        )
        self.norm_out = nn.LayerNorm(c.head_channels)
        self.out = nn.Linear(c.head_channels, self.outputs * self.bins)

    def trunk(self, hidden, condition, mask, extra=None):
        """The ConvNeXt blocks and the output layer: [B, T, outputs * bins]."""
        return self.out(self.states(hidden, condition, mask, extra)).float()

    def states(self, hidden, condition, mask, extra=None):
        """What the output layer gets: [B, T, head_channels]. `extra` [B, T, head_channels] is added to the input
        layer's output (ConvNeXtSourceHead)."""
        x = torch.cat((hidden, condition), dim=-1)
        if mask is not None:
            x = x * mask[..., None]
        x = self.embed(x.transpose(1, 2)).transpose(1, 2)
        if extra is not None:
            x = x + (extra if mask is None else extra * mask[..., None])
        x = self.norm_in(x)
        for block in self.blocks:
            x = block(x, mask)
        return self.norm_out(x)

    def spectrum(self, hidden, condition, mask):
        log_magnitude, phase = self.trunk(hidden, condition, mask).split(self.bins, dim=-1)
        magnitude = torch.exp(log_magnitude.clamp(max=6.0))
        return magnitude * torch.cos(phase), magnitude * torch.sin(phase)

    def forward(self, hidden, condition, mask=None, *levels):
        """`levels`: aula_voice.levels.high_levels, only for a voice with Config.high_levels."""
        c = self.config
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            real, imaginary = self.spectrum(hidden.float(), condition.float(), mask, *levels)
            frames = torch.fft.irfft(torch.complex(real, imaginary), n=c.istft_fft, dim=-1)
            wave = istft_crop(frames, hann(c.istft_fft, hidden.device), c.hop, hidden.shape[1],
                              mask if self.row_envelope else None)
        if mask is not None:
            wave = wave * length_mask(mask.sum(1) * c.hop, wave.shape[1])
        return wave


def held(values, mask):
    """values [B, T] with each row's last real value held through its padding (mask [B, T] or None)."""
    if mask is None:
        return values
    last = (mask.sum(1) - 1).clamp_min(0)[:, None]
    return values.gather(1, torch.minimum(torch.arange(values.shape[1], device=values.device)[None], last))


SEED = 20261203
MAX_HARMONICS = 512   # enough for Config.pops at 48 kHz: 452 at the lowest F0, 50 Hz


def hash32(value):
    """A 32-bit integer hash (lowbias32, by Chris Wellons): easy to write the same in the engine."""
    value &= 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    value = (value * 0x846CA68B) & 0xFFFFFFFF
    return value ^ (value >> 16)


# The fixed start phase of harmonic k (k = 1, 2, ...): 2 pi x hash32(SEED + k) / 2^32. Index 0 is unused.
SEEDED_PHASES = tuple(2 * math.pi * hash32(SEED + k) / 2 ** 32 for k in range(MAX_HARMONICS + 1))

# The seed of the aperiodic noise in time of the head convnext-src (Config.source_aperiodic, time_noise).
NOISE_SEED = SEED + 1000003


def hash32_array(value):
    """hash32 of each integer of a numpy array (uint64)."""
    import numpy as np

    value = (value & 0xFFFFFFFF).astype(np.uint64)
    for shift, factor in ((16, 0x7FEB352D), (15, 0x846CA68B)):   # with uint64 products
        value ^= value >> np.uint64(shift)
        value = (value * np.uint64(factor)) & 0xFFFFFFFF
    return value ^ (value >> np.uint64(16))


def time_noise(start, count):
    """The aperiodic noise in time (issue #146): samples start .. start + count - 1
    (float32 [count]). Sample n is hash32(NOISE_SEED + n), scaled to zero mean and unit variance: a function of
    the sample index only. hash32 is a bijection of the 32-bit integers, so the noise does not repeat for
    2^32 samples (49 hours)."""
    import numpy as np

    value = hash32_array(NOISE_SEED + np.arange(start, start + count, dtype=np.int64))
    uniform = (value.astype(np.float64) + 0.5) / 2 ** 32   # in (0, 1), mean 1/2, variance 1/12
    return torch.from_numpy((uniform - 0.5) * math.sqrt(12.0)).float()


def time_noise_spectrum(c, frames):
    """The STFT [frames, bins] (complex64) of the noise in time, with the frames of SourcedHead.source_spectrum
    (frame t: the window over samples [t*hop - (size - hop)/2, t*hop + (size + hop)/2)), divided by the square
    root of the sum of the squared window, so each bin has a mean power of 1. The noise goes on before sample 0
    and after the end (no zero padding), so row t is the same for every length."""
    size, hop = c.istft_fft, c.hop
    pad = (size - hop) // 2
    samples = time_noise(-pad, (frames - 1) * hop + size)
    window = hann(size)
    segments = samples.unfold(0, size, hop)[:frames]
    return torch.fft.rfft(segments * window, dim=-1) / window.square().sum().sqrt()


def fade_level(k, harmonics, fade):
    """The level of harmonic k in the soft edge (Config.source_fade, issue #138): 1 up to the band limit
    (k <= harmonics, the number of harmonics below the limit), then a raised cosine on a log scale that
    falls to 0 at `fade` octaves above the limit."""
    x = (torch.log(k / harmonics) / (math.log(2) * fade)).clamp(0.0, 1.0)
    return 0.5 + 0.5 * torch.cos(math.pi * x)


def running_phase(f0, sample_rate, hop):
    """(the phase of the fundamental in [0, 2 pi), its frequency in Hz) of each sample [B, T*hop], in float64. The pitch
    goes from frame to frame in a straight line on a log scale."""
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(f0.shape[1] * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    return torch.remainder(2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1), 2 * math.pi), frequency


def harmonic_train(f0, sample_rate, hop, limit, phases, fade=0.0):
    """A sum of harmonics [B, T*hop] with a fixed start phase for each (phases[k] for harmonic k), with
    the same pitch curve, levels and band limit as pulse_train: every harmonic below
    limit x sample_rate at amplitude sqrt(2 / H) (H = limit x sample_rate / F0: unit power), the top one
    faded in and out as the pitch moves. With all phases 0 it is pulse_train. The phase of the fundamental
    is summed in float64 and reduced to [0, 2 pi); the harmonics are in float32 from it (a phase error
    below 3e-4 radians, which does not grow along the utterance).

    With `fade` > 0 (Config.source_fade, issue #138), the harmonics go on up to limit x 2^fade, at the
    level fade_level: 1 below the limit, then a raised cosine to 0. The amplitude stays sqrt(2 / H), so
    the harmonics below the limit keep their level."""
    theta, frequency = running_phase(f0, sample_rate, hop)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    # The harmonics in the source: up to the limit, or up to the end of the soft edge.
    present = (limit * 2.0 ** fade * sample_rate / frequency).clamp_min(1.0) if fade else harmonics
    top = int(math.ceil(float(present.max()))) if present.numel() else 0
    if top >= len(phases):
        raise ValueError("F0 too low for the table of start phases")
    theta, harmonics, present = theta.float(), harmonics.float(), present.float()
    return harmonic_sum(theta, harmonics, present, top, phases, fade) * torch.sqrt(2.0 / harmonics)


# The harmonics that harmonic_sum computes at once. 8 are as fast as 32, and a batch of the training at 48 kHz needs 2.7 GB less.
HARMONIC_BLOCK = 8


def harmonic_sum(theta, harmonics, present, top, phases, fade):
    """The sum over k = 1 .. top of level_k x cos(k theta + phases[k]), in float32, HARMONIC_BLOCK harmonics
    at once (a tensor [block, *theta.shape]). The level is (present - (k - 1)) clamped to [0, 1] (the top
    harmonic faded in and out as the pitch moves), times fade_level(k, harmonics, fade) with a soft edge.
    Both factors are exactly 1 below the limit and exactly 0 above `present`, so a harmonic over the limit
    adds 0. The order of the sum is the only change from one harmonic at a time: a rounding difference."""
    wave = torch.zeros_like(theta)
    shape = (-1,) + (1,) * theta.dim()
    for start in range(1, top + 1, HARMONIC_BLOCK):
        stop = min(start + HARMONIC_BLOCK, top + 1)
        k = torch.arange(start, stop, dtype=torch.float32, device=theta.device).reshape(shape)
        phase = torch.tensor(phases[start:stop], dtype=torch.float32, device=theta.device).reshape(shape)
        level = (present - (k - 1)).clamp(0.0, 1.0)
        if fade:
            level = level * fade_level(k, harmonics, fade)
        wave = wave + (level * torch.cos(k * theta + phase)).sum(0)
    return wave


def source_band(c, octaves=0.0):
    """With a band limit below the default (Config.harmonic_limit, issue #101): a bool [bins], True for the
    bins above the limit x 2^octaves plus the main lobe of the window (2 bins). None with the default
    limit: arm 16 keeps its bins as they were.

    The input band (octaves = Config.source_fade): above it the source is only rounding leakage, whose
    phase is not the same on two machines, so the head convnext-src treats those bins as bins with no
    source. The output band (octaves = 0): above it the head makes the phase itself (issue #138)."""
    if c.harmonic_limit >= Config.harmonic_limit:
        return None
    frequency = torch.arange(c.istft_fft // 2 + 1, dtype=torch.float64) * c.sample_rate / c.istft_fft
    return frequency > c.harmonic_limit * 2.0 ** octaves * c.sample_rate + 2 * c.sample_rate / c.istft_fft


# A breath is this far below the loudest frame, in the units of the energy of the condition: 1.75 is 30 dB
# (Config.energy_scale is 2 nepers a unit). In the validation texts of full-015-george (issue #201), the pauses are 1.9
# or more below it, and 95% of the frames of /s/, /ʃ/, /f/, /h/ and /t/ are less than 1.75 below it.
BREATH_BELOW = 1.75


def noise_limit(c, condition, mask=None):
    """The rule of Config.unvoiced_noise and Config.breath_noise: for each frame [B, T], the frequency (Hz) above which
    the output is the noise in time only. It is infinite in a voiced frame, and below 0 in a breath: all its bins, that
    of 0 Hz too, are the noise."""
    unvoiced, energy = condition[..., 1] < 0.5, condition[..., 2]
    limit = torch.where(unvoiced, c.unvoiced_noise, math.inf)
    if c.breath_noise:
        loudest = (energy if mask is None else energy.masked_fill(~mask, -math.inf)).amax(1, keepdim=True)
        limit = torch.where(unvoiced & (energy < loudest - BREATH_BELOW), -1.0, limit)
    return limit


# The pops of the voice (Config.pops): a sharp pulse in each period, at this phase of the period. It is where the sound of George
# has its pulses in all bands.
POP_PLACE = -1.5
POP_PHASES = tuple(-k * POP_PLACE for k in range(MAX_HARMONICS + 1))
POP_START = -1.0   # the start value of the share of the pops, before the sigmoid: 27% of the power


class SourcedHead(Head):
    """A head with a harmonic source at the F0 of the condition: the source and its STFT."""

    def frequency(self, log_f0):
        """log(F0 / reference) to Hz, in the range of the pitch tracker (as tiny-voca's source-filter head)."""
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def source(self, condition, mask):
        """The source [B, T*hop] (the harmonics with seeded start phases): zero after each row's end, and the pitch of the last real frame
        held through the padding, so a row in a batch gives the same source as alone."""
        c = self.config
        f0 = held(self.frequency(condition[..., 0]), mask)
        with torch.no_grad():   # a function of the condition only, which needs no gradient
            wave = harmonic_train(f0.detach(), c.sample_rate, c.hop, c.harmonic_limit, SEEDED_PHASES, c.source_fade)
        if mask is not None:
            wave = wave * length_mask(mask.sum(1) * c.hop, wave.shape[1])
        return wave

    def source_spectrum(self, source, frames):
        """The STFT [B, T, bins] of the source: frame t is the window over samples
        [t*hop - (size - hop)/2, t*hop + (size + hop)/2) (size: Config.istft_fft), the samples of frame t
        of istft_crop."""
        c = self.config
        size = c.istft_fft
        pad = (size - c.hop) // 2
        segments = F.pad(source, (pad, pad)).unfold(-1, size, c.hop)[:, :frames]
        return torch.fft.rfft(segments * hann(size, source.device), dim=-1)


class ConvNeXtSourceHead(SourcedHead):
    """The ConvNeXt head with the harmonic source as input (issue #90, arm 14; the NSF / HiFi-GAN pattern).

    The harmonic source (the harmonics with seeded start phases: Config.source_phase) and its
    STFT, frame for frame with the inverse STFT. For each bin, its log magnitude and the cosine and sine of
    its phase go through a linear layer and are added to the input of the ConvNeXt blocks. The trunk gives a
    log magnitude and a phase for each bin, as the ConvNeXt head; the output phase is the source's phase
    plus the trunk's phase. So the phase of each harmonic moves with F0 from frame to frame, and the head
    learns only the change to it, which is smooth in time. The head makes the whole magnitude, with no
    gain on the source and no aperiodic part. The source, its STFT and the inverse STFT are in float32
    (float64 for the running phase of F0), outside autocast. No noise: the same tokens give the same
    audio.

    With Config.source_aperiodic (issue #101), a third output for each bin is the log magnitude of an
    aperiodic part, added to the harmonic part. It multiplies the STFT of a noise in time
    (time_noise_spectrum, issue #146), as the noise branch of NSF and DDSP.

    With Config.unvoiced_noise, the bins above that frequency in an unvoiced frame are the noise only, at the
    level of the two parts together. With Config.breath_noise, all the bins of a breath are the noise
    (noise_limit).

    With Config.pops, a part of the sound above the band limit of a voiced frame is a train of sharp pulses, one in each period.
    The source of a voice with a lowered limit says nothing about the place of the pulses there, and the head alone makes them
    blurred. The head gives two more numbers for each bin: the share of the pulses in the power, and their phase. The
    magnitude stays that of the head.
    """

    # With the padded frames silent (spectrum) and their windows out of the window sum, a row in a
    # batch gives the same audio as alone.
    row_envelope = True

    def __init__(self, c):
        super().__init__(c)
        self.source_in = nn.Linear(3 * self.bins, c.head_channels)
        if c.high_levels:   # an input of the blocks, and a direct way to the log magnitudes. Both start at 0: the sound of a voice
            # that had no such input is the same at the start of the training.
            self.level_in = nn.Linear(bands(c.sample_rate), c.head_channels, bias=False)
            self.level_out = nn.Linear(bands(c.sample_rate), self.bins, bias=False)
            nn.init.zeros_(self.level_in.weight)
            nn.init.zeros_(self.level_out.weight)
        if c.source_aperiodic:
            # A third output for each bin: the log magnitude of the aperiodic part. It starts quiet
            # (Config.aperiodic_bias), so the harmonic part carries the sound at the start of training.
            self.out = nn.Linear(c.head_channels, 3 * self.bins)
            with torch.no_grad():
                self.out.bias[2 * self.bins:] = c.aperiodic_bias
            # The STFT of the noise in time, for every frame up to max_frames. Not in the state: each model
            # makes its own.
            self.register_buffer("noise", time_noise_spectrum(c, c.max_frames), persistent=False)
        if c.pops:
            self.pop_out = nn.Linear(c.head_channels, 2 * self.bins)
            nn.init.zeros_(self.pop_out.weight)
            nn.init.zeros_(self.pop_out.bias)
            with torch.no_grad():
                self.pop_out.bias[:self.bins] = POP_START

    def noise_rows(self, frames):
        """The noise spectrum of frames 0 .. frames - 1 [frames, bins]: row t of the STFT of the noise in time."""
        if frames <= self.noise.shape[0]:
            return self.noise[:frames]
        return time_noise_spectrum(self.config, frames).to(self.noise.device)

    def pop_spectrum(self, condition, mask):
        """The STFT [B, T, bins] of a train of pulses with all harmonics, one pulse in each period. The mean power of a bin is 1."""
        c = self.config
        with torch.no_grad():
            f0 = held(self.frequency(condition[..., 0]), mask)
            wave = harmonic_train(f0, c.sample_rate, c.hop, Config.harmonic_limit, POP_PHASES)
            if mask is not None:   # a row in a batch as alone
                wave = wave * length_mask(mask.sum(1) * c.hop, wave.shape[1])
            return self.source_spectrum(wave, f0.shape[1]) / hann(c.istft_fft, wave.device).square().sum().sqrt()

    def source_features(self, spectrum):
        """[B, T, 3 * bins]: the log magnitude (scaled to about -1 to 1) of each bin of the source's STFT, and
        the cosine and sine of its phase; and the unit phasor of each bin. No gradient.

        With Config.source_fade (issue #138), the features have the source up to the end of the soft edge,
        but the phasor is 1 above the band limit: there the head makes the output phase itself."""
        with torch.no_grad():
            magnitude = spectrum.abs()
            band = source_band(self.config, self.config.source_fade)
            if band is not None:   # above a lowered band limit (and its soft edge): no source
                magnitude = magnitude.masked_fill(band.to(magnitude.device), 0.0)
            # A bin with no source (above the band limit, the padding) gets phase 0, not a short phasor.
            phasor = torch.where(magnitude > 1e-7, spectrum / magnitude.clamp_min(1e-7), torch.ones_like(spectrum))
            log_magnitude = (torch.log(magnitude + 1e-4) + 4) / 5
            features = torch.cat((log_magnitude, phasor.real, phasor.imag), dim=-1)
            if self.config.source_fade:   # the output band: the source phase only up to the band limit
                output = source_band(self.config).to(phasor.device)
                phasor = torch.where(output, torch.ones_like(phasor), phasor)
            return features, phasor

    def parts(self, hidden, condition, mask, levels=None):
        """What the head says for each bin, before any rule: (log magnitude, phase on the source's phase, [log magnitude of
        the aperiodic part] or [], phasor of the source). With Config.pops the list
        also has the share of the pops, before the sigmoid, and their phase."""
        source = self.source_spectrum(self.source(condition, mask), hidden.shape[1])
        features, phasor = self.source_features(source)
        extra = self.source_in(features.to(hidden.dtype))
        if levels is not None:
            extra = extra + self.level_in(levels)
        states = self.states(hidden, condition, mask, extra)
        log_magnitude, phase, *aperiodic = self.out(states).float().split(self.bins, dim=-1)
        if levels is not None:
            log_magnitude = log_magnitude + self.level_out(levels)
        aperiodic = [part.clamp(max=6.0) for part in aperiodic]
        if self.config.pops:
            aperiodic += self.pop_out(states).float().split(self.bins, dim=-1)
        return log_magnitude.clamp(max=6.0), phase, aperiodic, phasor

    def spectrum(self, hidden, condition, mask, levels=None):
        log_magnitude, phase, aperiodic, phasor = self.parts(hidden, condition, mask, levels)
        total = torch.polar(torch.exp(log_magnitude), phase) * phasor
        if self.config.pops:
            share, turn = torch.sigmoid(aperiodic[1]), aperiodic[2]
            pops = torch.polar(torch.exp(log_magnitude) * share.sqrt(), turn) * self.pop_spectrum(condition, mask)
            where = source_band(self.config).to(total.device) & (condition[..., 1:2] >= 0.5)
            total = torch.where(where, total * (1 - share).sqrt() + pops, total)
        if aperiodic:   # Config.source_aperiodic
            noise = self.noise_rows(total.shape[1])
            total = total + torch.exp(aperiodic[0]) * noise
            if self.config.unvoiced_noise:
                # The level of the two parts together: the root of the sum of their powers.
                level = torch.exp(torch.logaddexp(2 * log_magnitude, 2 * aperiodic[0]) / 2)
                frequency = torch.arange(self.bins, device=total.device) * self.config.sample_rate / self.config.istft_fft
                total = torch.where(frequency > noise_limit(self.config, condition, mask)[..., None], level * noise, total)
        if mask is not None:
            total = total * mask[..., None]   # no sound from the padded frames: their overlap would reach the row
        return total.real, total.imag


# --- The whole model -------------------------------------------------------------------------------

# The modules of a timing model (Config.parts "durations"). A full Student has these under the same
# names and shapes, so a timing state dict loads into it.
TIMING_MODULES = ("tokens", "voices", "encoder", "duration")


class Student(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=None)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        # One output per token: log(1 + frames). Kokoro gives every token at least one frame.
        if c.durations == FLOW:   # it samples (Config.durations)
            from .flow import DurationFlow   # it needs this module
            self.duration_flow = DurationFlow(c)
        else:
            self.duration = Predictor(c, 1)
        if c.parts == "durations":
            # The text encoder and the duration predictor only. No frame position, prosody, acoustic
            # stack or head (issue #165).
            names = {name for name, _ in self.named_children()}
            if names != set(TIMING_MODULES):
                raise RuntimeError(f"a durations model has {sorted(names)}")
            return
        self.frame_voices = nn.Embedding(len(c.speakers), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        # Outputs: log(F0 / reference), voiced logit, normalized log RMS energy.
        if c.prosody == FLOW:   # a contour from noise, and not the average (Config.prosody)
            from .flow import ProsodyFlow   # it needs this module
            self.prosody_flow = ProsodyFlow(c)
        else:
            self.prosody_head = nn.Linear(c.channels, 3)
        if c.reading_encoder:   # the text part of the two networks that sample (Config.reading_encoder)
            self.reading_tokens = nn.Embedding(c.vocab_size, c.channels)
            self.reading_encoder = Stack(c, c.encoder_layers)
            self.reading_stack = Stack(c, c.prosody_layers)
        if c.text_states:   # it starts at 0: a voice that had no such input is the same at the start of the training
            self.text_states = nn.Linear(c.text_states, c.channels, bias=False)
            nn.init.zeros_(self.text_states.weight)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        # The head choice (Config.head): the ConvNeXt head, or the ConvNeXt head with a harmonic source as
        # input (#90).
        self.head = {"convnext": Head, "convnext-src": ConvNeXtSourceHead}[c.head](c)
        # The tokens whose frames are kept voiced (Config.voiced_vowels); none when the rule is off.
        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        if c.voiced_vowels:
            vowels[VOWEL_IDS] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)

    def encode(self, tokens, lengths, speakers, known=None):
        """The states of the tokens. With Config.reading_encoder they are twice as wide: `sides`. `known`: what the G2P gives for
        each token, for a voice with Config.text_states."""
        if (known is None) == bool(self.config.text_states):
            raise ValueError("a voice with Config.text_states needs the states of its words, and no other voice takes them")
        mask = length_mask(lengths, tokens.shape[1])
        parts = [(self.tokens, self.encoder)]
        if self.config.reading_encoder:
            parts.append((self.reading_tokens, self.reading_encoder))
        inputs = [table(tokens) + self.voices(speakers)[:, None] for table, _ in parts]
        if known is not None:
            inputs[-1] = inputs[-1] + self.text_states(known)
        return torch.cat([encoder(x * mask[..., None], mask) for x, (_, encoder) in zip(inputs, parts)], dim=-1), mask

    def sides(self, states):
        """The states of tokens or frames for the sound part, and those for the networks of the lengths and of the pitch."""
        return states.chunk(2, dim=-1) if self.config.reading_encoder else (states, states)

    def expand(self, hidden, durations, token_mask, speakers):
        """Repeat token states by integer durations and add each frame's place inside its token."""
        lengths = durations.sum(1)
        if bool((lengths > self.config.max_frames).any()):
            raise UtteranceTooLong("utterance exceeds max_frames; split the input")
        size = int(lengths.max())
        ends = durations.cumsum(1)
        frame = torch.arange(size, device=hidden.device)[None].expand(hidden.shape[0], size).contiguous()
        index = torch.searchsorted(ends, frame, right=True).clamp(max=durations.shape[1] - 1)
        owned = durations.gather(1, index).clamp_min(1)
        offset = frame - (ends.gather(1, index) - durations.gather(1, index))
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        mask = frame < lengths[:, None]
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        place = [self.frame_position(features), self.frame_voices(speakers)[:, None]]
        if self.config.reading_encoder:   # the same for both sides
            place = [torch.cat((x, x), dim=-1) for x in place]
        expanded = expanded + place[0] + place[1]
        return expanded * mask[..., None], mask, lengths, index

    def predict_prosody(self, frames, frame_mask, tokens, seed=0):
        """(states for the sound part, curves). A voice that samples takes its noise from `tokens`. It has the seed 0; another seed
        is for tests."""
        sound, reading = self.sides(frames)
        hidden = self.prosody_stack(sound, frame_mask)
        if self.config.prosody == FLOW:
            from .flow import text_key
            states = self.reading_stack(reading, frame_mask) if self.config.reading_encoder else hidden
            return hidden, self.prosody_flow.sample(states, frame_mask, [text_key(row, seed) for row in tokens.tolist()])
        return hidden, self.prosody_head(hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype),
                            prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def sound_inputs(self, prosody, tokens, owner, frame_mask):
        """(the condition of the sound part, the levels of the highs or None) from the curves of `predict_prosody`."""
        # A vowel is voiced: keep its frames voiced (tiny-voca's `voiced_vowels`).
        vowel = self.vowel_tokens[tokens].gather(1, owner) & frame_mask
        prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                             prosody[..., 2:]), dim=-1)
        condition = self.hard_prosody(prosody)
        return condition, prosody[..., 3:] * condition[..., 1:2] if self.config.high_levels else None

    def decode(self, prosody_hidden, condition, frame_mask, levels=None):
        """`levels`: aula_voice.levels.high_levels, for a voice with Config.high_levels."""
        hidden = self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None],
                                     frame_mask)
        return self.head(hidden, condition, frame_mask, *(() if levels is None else (levels,)))

    def predict_durations(self, hidden, mask, speed=1.0, tokens=None, seed=0):
        """The frames of each token. A voice that samples takes its noise from `tokens`, as `predict_prosody` does."""
        if self.config.durations == FLOW:
            from .flow import DURATION_SEED, text_key
            output = self.duration_flow.sample(self.sides(hidden)[1], mask, [text_key(row, seed, DURATION_SEED) for row in tokens.tolist()])[..., 0].float()
        else:
            output = self.duration(hidden, mask)[..., 0].float()
        frames = torch.round(torch.expm1(output.clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        return frames * mask

    @torch.inference_mode()
    def synthesize(self, tokens, lengths, speakers, speed=1.0, known=None):
        """Free-running synthesis: predicted durations, pitch, voicing and energy. `known` as in `encode`."""
        if self.config.parts == "durations":
            raise RuntimeError("a durations model predicts frames, not audio")
        hidden, mask = self.encode(tokens, lengths, speakers, known)
        durations = self.predict_durations(hidden, mask, speed, tokens)
        frames, frame_mask, frame_lengths, owner = self.expand(hidden, durations, mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask, tokens)
        condition, levels = self.sound_inputs(prosody, tokens, owner, frame_mask)
        wave = self.decode(prosody_hidden, condition, frame_mask, levels)
        return wave, frame_lengths * self.config.hop, durations


def parameter_counts(model):
    def present(*names):
        return [getattr(model, name) for name in names if hasattr(model, name)]

    groups = {
        "embeddings": present("tokens", "voices", "frame_voices", "frame_position"),
        "text encoder": present("encoder"),
        "text part of the reading": present("reading_tokens", "reading_encoder", "reading_stack", "text_states"),
        "duration predictor": present("duration", "duration_flow"),
        "frame transformer A + prosody": present("prosody_stack", "prosody_head", "prosody_flow", "prosody_projection"),
        "frame transformer B": present("acoustic_stack"),
        "head": present("head"),
    }
    counts = {name: sum(p.numel() for m in mods for p in m.parameters()) for name, mods in groups.items()}
    counts["total"] = sum(p.numel() for p in model.parameters())
    return counts
