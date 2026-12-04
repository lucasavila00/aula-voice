"""The student: tiny-voca's acoustic model with a ConvNeXt + inverse STFT head.

The body (text encoder, duration predictor, frame transformers A and B, pitch, voicing and energy)
is tiny-voca's (https://github.com/n4ze3m/tiny-voca, Apache-2.0, see NOTICE), changed only where the
front end changes: the tokens are Kokoro's (stress marks are tokens, so there is no stress input),
and every token has at least one frame, as in Kokoro, so the duration predictor has one output.

The head replaces tiny-voca's source-filter synthesizer: 8 ConvNeXt blocks over frame transformer
B's output with the pitch, voicing and energy, then a log magnitude and a phase per bin, then an
inverse STFT (window 1,200, hop 300). It has no noise input: the same tokens give the same audio.
`Config.head = "source-filter"` puts tiny-voca's own head there instead (source_filter.py, issue #45).
`Config.head = "harmonic"` keeps the ConvNeXt blocks and adds a pulse-train source at F0 (HarmonicHead,
issue #78).

Tensors: hidden [B,T,C], frame features [B,T], waveform [B,S]. Frame t covers samples
[t*hop, (t+1)*hop) of the output.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .source_filter import SourceFilterHead, pulse_train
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
    """Overlap-add of frames [B, T, 4*hop] with a hop of a quarter frame: [B, (T+3)*hop]."""
    b, t, _ = frames.shape
    chunks = frames.reshape(b, t, 4, hop)
    out = sum(F.pad(chunks[:, :, k], (0, 0, k, 3 - k)) for k in range(4))
    return out.reshape(b, (t + 3) * hop)


def hann(size, device=None):
    """The periodic Hann window, built from its formula (no stored constant in the ONNX graph)."""
    n = torch.arange(size, device=device, dtype=torch.float32)
    return 0.5 - 0.5 * torch.cos(2 * math.pi * n / size)


def istft_crop(frames, window, hop, total, mask=None):
    """Windowed frames [B,T,4*hop] to audio [B, T*hop]: overlap-add, divide by the window sum,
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
    row_envelope = False   # the window sum of the inverse STFT over each row's own frames (HarmonicHead)

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.bins = c.n_fft // 2 + 1
        self.embed = nn.Conv1d(c.channels + 3, c.head_channels, c.head_kernel, padding=c.head_kernel // 2)
        self.norm_in = nn.LayerNorm(c.head_channels)
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(c.head_channels, c.head_inner, c.head_kernel, 1.0 / c.head_blocks) for _ in range(c.head_blocks)
        )
        self.norm_out = nn.LayerNorm(c.head_channels)
        self.out = nn.Linear(c.head_channels, self.outputs * self.bins)

    def trunk(self, hidden, condition, mask):
        """The ConvNeXt blocks and the output layer: [B, T, outputs * bins]."""
        x = torch.cat((hidden, condition), dim=-1)
        if mask is not None:
            x = x * mask[..., None]
        x = self.norm_in(self.embed(x.transpose(1, 2)).transpose(1, 2))
        for block in self.blocks:
            x = block(x, mask)
        return self.out(self.norm_out(x)).float()

    def spectrum(self, hidden, condition, mask):
        log_magnitude, phase = self.trunk(hidden, condition, mask).split(self.bins, dim=-1)
        magnitude = torch.exp(log_magnitude.clamp(max=6.0))
        return magnitude * torch.cos(phase), magnitude * torch.sin(phase)

    def forward(self, hidden, condition, mask=None):
        c = self.config
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            real, imaginary = self.spectrum(hidden.float(), condition.float(), mask)
            frames = torch.fft.irfft(torch.complex(real, imaginary), n=c.n_fft, dim=-1)
            wave = istft_crop(frames, hann(c.n_fft, hidden.device), c.hop, hidden.shape[1],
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
MAX_HARMONICS = 256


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
ZERO_PHASES = (0.0,) * (MAX_HARMONICS + 1)


# The minimum-phase source (Config.source_phase "minphase"): the cepstrum of the log gain is kept up to this
# quefrency (40 samples: see minimum_phase).
MINPHASE_LIFTER = 40
# The "minphase-hf" source (issue #90): the minimum phase below MINPHASE_HF_FROM Hz; above, the seeded start
# phase is added in a smooth step that is complete at MINPHASE_HF_FROM + MINPHASE_HF_WIDTH Hz (it moves
# with the pitch). The seeded phases spread the peak of each period in the high band. The "seeded-hfmin"
# source is the other way round, on the same step: the seeded phases below, the minimum phase above.
MINPHASE_HF_FROM = 3000.0
MINPHASE_HF_WIDTH = 2000.0


def minimum_phase(log_magnitude, lifter=MINPHASE_LIFTER):
    """The phase [..., bins] (radians, unwrapped) of the minimum-phase filter with this natural log
    magnitude [..., bins] on an rfft grid (n = 2 (bins - 1)): the real cepstrum, folded onto the causal
    side (c[0], 2 c[1 .. lifter - 1], zeros), and back; the phase is the imaginary part (as in WORLD).
    The lifter keeps the envelope and drops the fine detail of the gain (`lifter` samples of quefrency,
    below the shortest pitch period, 1/600 Hz = 40 samples at 24 kHz). A flat magnitude gives phase 0."""
    n = 2 * (log_magnitude.shape[-1] - 1)
    cepstrum = torch.fft.irfft(log_magnitude, n=n, dim=-1)
    folded = torch.zeros_like(cepstrum)
    folded[..., 0] = cepstrum[..., 0]
    folded[..., 1:lifter] = 2 * cepstrum[..., 1:lifter]
    return torch.fft.rfft(folded, dim=-1).imag


def harmonic_train(f0, sample_rate, hop, limit, phases, frame_phase=None, cutoff=None, width=MINPHASE_HF_WIDTH,
                   high_frame=False, mix=0.0):
    """A sum of harmonics [B, T*hop] with a fixed start phase for each (phases[k] for harmonic k), with
    the same pitch curve, levels and band limit as source_filter.pulse_train: every harmonic below
    limit x sample_rate at amplitude sqrt(2 / H) (H = limit x sample_rate / F0: unit power), the top one
    faded in and out as the pitch moves. With all phases 0 it is pulse_train. The phase of the fundamental
    is summed in float64 and reduced to [0, 2 pi); the harmonics are in float32 from it (a phase error
    below 3e-4 radians, which does not grow along the utterance).

    frame_phase [B, T, bins] (optional): a phase for each frame on an rfft grid from 0 to sample_rate / 2
    (the minimum phase of the gain, "minphase"). Harmonic k then has phase k phi0(t) + theta_k(t), with
    theta_k the frame phase at k F0, between bins and between frames linearly (as the pitch).

    cutoff (Hz, optional): phases[k] is used only above it, in a smooth step over `width` Hz at k x the
    pitch of each sample (0 below the cutoff, all of phases[k] above cutoff + width). With high_frame, the
    other way round: phases[k] below the cutoff, and the frame phase only above it, on the same step; above,
    `mix` x phases[k] is added to the frame phase (0: none, 1: all)."""
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = torch.remainder(2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1), 2 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    top = int(math.ceil(float(harmonics.max()))) if harmonics.numel() else 0
    if top >= len(phases):
        raise ValueError("F0 too low for the table of start phases")
    theta, harmonics, frequency = theta.float(), harmonics.float(), frequency.float()
    full = int(math.floor(float(harmonics.min()))) if harmonics.numel() else 0   # at level 1 in every sample
    wave = torch.zeros_like(theta)
    if frame_phase is not None:
        frame_phase = frame_phase.float()
        frame_phase = torch.cat((frame_phase, frame_phase[:, -1:]), dim=1)   # held after the last frame
        bins = frame_phase.shape[-1]
        f0_knots = torch.cat((f0, f0[:, -1:]), dim=1).float()
        low_f, weight_f = low, weight.float()
    for k in range(1, top + 1):
        start, step = phases[k], None
        if cutoff is not None:
            share = ((k * frequency - cutoff) / width).clamp(0.0, 1.0)
            step = share * share * (3 - 2 * share)
            start = phases[k] * (1 - step * (1 - mix)) if high_frame else phases[k] * step
        if frame_phase is None:
            part = torch.cos(k * theta + start)
        else:
            place = (k * f0_knots * 2 * (bins - 1) / sample_rate).clamp(0, bins - 1)   # the bin of k F0
            below = place.floor().long().clamp(max=bins - 2)
            share = place - below
            at = (frame_phase.gather(2, below[..., None])[..., 0] * (1 - share)
                  + frame_phase.gather(2, below[..., None] + 1)[..., 0] * share)        # [B, T + 1]
            offset = at[:, low_f] * (1 - weight_f) + at[:, low_f + 1] * weight_f
            if high_frame and step is not None:
                offset = offset * step
            part = torch.cos(k * theta + start + offset)
        wave += part if k <= full else (harmonics - (k - 1)).clamp(0.0, 1.0) * part
    return wave * torch.sqrt(2.0 / harmonics)


class HarmonicHead(Head):
    """The ConvNeXt head with a harmonic source (issue #78).

    A band-limited pulse train at the F0 of the condition (source_filter.pulse_train: all harmonics at the
    same level up to `harmonic_limit` x the sample rate, start phase 0, no noise) runs in every frame. Its
    STFT has the window and the hop of the inverse STFT, and frame t covers the same samples as frame t of
    the inverse STFT. The trunk gives three values for each bin: a log gain of the source (a real gain,
    with no phase of its own), and the log magnitude and the phase of an aperiodic part. The spectrum is
    gain x STFT(source) + aperiodic part; then the inverse STFT, as in the ConvNeXt head. The phase of the
    harmonics comes from the source, so it moves correctly from frame to frame. The source and its STFT
    are in float32 (float64 for the phase), outside autocast.
    """

    outputs = 3   # log gain of the source, log magnitude and phase of the aperiodic part
    # With the padded frames silent (spectrum) and their windows out of the window sum, a row in a
    # batch gives the same audio as alone.
    row_envelope = True

    def __init__(self, c):
        super().__init__(c)
        with torch.no_grad():
            self.out.bias[:self.bins] = c.harmonic_gain_bias
            self.out.bias[self.bins:2 * self.bins] = c.aperiodic_bias

    def frequency(self, log_f0):
        """log(F0 / reference) to Hz, in the range of the pitch tracker (as the source-filter head)."""
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def source(self, condition, mask, log_gain=None):
        """The source [B, T*hop] (Config.source_phase: the pulse train, the harmonics with seeded start
        phases, or with the minimum phase of the gain log_gain [B, T, bins]): zero after each row's end, and the pitch of the last real frame
        held through the padding, so a row in a batch gives the same source as alone."""
        c = self.config
        f0 = held(self.frequency(condition[..., 0]), mask)
        if c.source_phase == "seeded":
            with torch.no_grad():   # a function of the condition only, which needs no gradient
                wave = harmonic_train(f0.detach(), c.sample_rate, c.hop, c.harmonic_limit, SEEDED_PHASES)
        elif c.source_phase in ("minphase", "minphase-hf", "seeded-hfmin"):
            # The phase of each harmonic: the minimum phase of the gain (log_gain [B, T, bins]; none: a flat
            # gain, phase 0). The gain is detached here: the phase follows the gain, but does not train it.
            with torch.no_grad():
                phase = None
                if log_gain is not None:
                    gain = log_gain.detach().float().clamp(max=6.0)
                    if mask is not None:   # the last real frame held through the padding
                        last = (mask.sum(1) - 1).clamp_min(0)[:, None]
                        index = torch.minimum(torch.arange(gain.shape[1], device=gain.device)[None], last)
                        gain = gain.gather(1, index[..., None].expand_as(gain))
                    phase = minimum_phase(gain)
                if c.source_phase == "minphase":
                    wave = harmonic_train(f0.detach(), c.sample_rate, c.hop, c.harmonic_limit, ZERO_PHASES, phase)
                else:   # minphase-hf: the seeded phases added above MINPHASE_HF_FROM Hz; seeded-hfmin: the seeded
                    # phases below it, and the minimum phase only above it
                    hfmin = c.source_phase == "seeded-hfmin"
                    wave = harmonic_train(f0.detach(), c.sample_rate, c.hop, c.harmonic_limit, SEEDED_PHASES,
                                          phase, c.hf_phase_from if hfmin else MINPHASE_HF_FROM, high_frame=hfmin,
                                          mix=c.hf_phase_mix)
        else:
            wave = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit)
        if mask is not None:
            wave = wave * length_mask(mask.sum(1) * c.hop, wave.shape[1])
        return wave

    def source_spectrum(self, source, frames):
        """The STFT [B, T, bins] of the source: frame t is the window over samples
        [t*hop - (n_fft - hop)/2, t*hop + (n_fft + hop)/2), the samples of frame t of istft_crop."""
        c = self.config
        pad = (c.n_fft - c.hop) // 2
        segments = F.pad(source, (pad, pad)).unfold(-1, c.n_fft, c.hop)[:, :frames]
        return torch.fft.rfft(segments * hann(c.n_fft, source.device), dim=-1)

    def voiced_limit(self, magnitude, log_magnitude, gain, source, voicing):
        """The aperiodic magnitude with the voiced limit (Config.aperiodic_cap). In a voiced frame, the
        magnitude of each bin is sigmoid(output) x cap x gain x the RMS magnitude of the source's bins
        in that frame: at most `cap` of the level of the source there, so the trunk cannot make the
        voiced sound without the source. A fixed scale would not do this: the trunk would raise its
        output to undo it. Unvoiced frames keep the free magnitude; the voicing of the condition (0 or
        1) mixes the two."""
        level = source.abs().square().mean(-1, keepdim=True).sqrt()
        limited = torch.sigmoid(log_magnitude) * self.config.aperiodic_cap * gain * level
        voiced = voicing.float().clamp(0, 1)[..., None]
        return voiced * limited + (1 - voiced) * magnitude

    def parts(self, hidden, condition, mask):
        """The two parts of the spectrum, each a complex [B, T, bins]: gain x STFT(source), and the
        aperiodic part."""
        log_gain, log_magnitude, phase = self.trunk(hidden, condition, mask).split(self.bins, dim=-1)
        source = self.source_spectrum(self.source(condition, mask, log_gain), hidden.shape[1])
        gain = torch.exp(log_gain.clamp(max=6.0))
        magnitude = torch.exp(log_magnitude.clamp(max=6.0))
        if self.config.aperiodic_cap:
            magnitude = self.voiced_limit(magnitude, log_magnitude, gain, source, condition[..., 1])
        return gain * source, torch.polar(magnitude, phase)

    def spectrum(self, hidden, condition, mask):
        harmonic, aperiodic = self.parts(hidden, condition, mask)
        total = harmonic + aperiodic
        if mask is not None:
            # No sound from the padded frames: their overlap would reach the last samples of the row.
            total = total * mask[..., None]
        return total.real, total.imag


# --- The whole model -------------------------------------------------------------------------------


class Student(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = c = config
        self.tokens = nn.Embedding(c.vocab_size, c.channels, padding_idx=None)
        self.voices = nn.Embedding(len(c.speakers), c.channels)
        self.encoder = Stack(c, c.encoder_layers)
        # One output per token: log(1 + frames). Kokoro gives every token at least one frame.
        self.duration = Predictor(c, 1)
        self.frame_voices = nn.Embedding(len(c.speakers), c.channels)
        self.frame_position = nn.Linear(3, c.channels)
        self.prosody_stack = Stack(c, c.prosody_layers)
        # Outputs: log(F0 / reference), voiced logit, normalized log RMS energy.
        self.prosody_head = nn.Linear(c.channels, 3)
        self.prosody_projection = nn.Linear(3, c.channels)
        self.acoustic_stack = Stack(c, c.acoustic_layers)
        # The head choice (Config.head): the ConvNeXt head, tiny-voca's source-filter head (issue #45), or
        # the ConvNeXt head with a harmonic source (issue #78).
        self.head = {"convnext": Head, "source-filter": SourceFilterHead, "harmonic": HarmonicHead}[c.head](c)
        # The tokens whose frames are kept voiced (Config.voiced_vowels); none when the rule is off.
        vowels = torch.zeros(c.vocab_size, dtype=torch.bool)
        if c.voiced_vowels:
            vowels[VOWEL_IDS] = True
        self.register_buffer("vowel_tokens", vowels, persistent=False)

    def encode(self, tokens, lengths, speakers):
        mask = length_mask(lengths, tokens.shape[1])
        x = (self.tokens(tokens) + self.voices(speakers)[:, None]) * mask[..., None]
        return self.encoder(x, mask), mask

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
        expanded = expanded + self.frame_position(features) + self.frame_voices(speakers)[:, None]
        return expanded * mask[..., None], mask, lengths, index

    def predict_prosody(self, frames, frame_mask):
        hidden = self.prosody_stack(frames, frame_mask)
        return hidden, self.prosody_head(hidden) * frame_mask[..., None]

    @staticmethod
    def hard_prosody(prediction):
        return torch.stack((prediction[..., 0].clamp(-2.0, 1.5), (prediction[..., 1] > 0).to(prediction.dtype),
                            prediction[..., 2].clamp(-4.5, 3.0)), dim=-1)

    def decode(self, prosody_hidden, condition, frame_mask):
        hidden = self.acoustic_stack((prosody_hidden + self.prosody_projection(condition)) * frame_mask[..., None],
                                     frame_mask)
        return self.head(hidden, condition, frame_mask)

    def predict_durations(self, hidden, mask, speed=1.0):
        output = self.duration(hidden, mask)[..., 0].float()
        frames = torch.round(torch.expm1(output.clamp(0, math.log1p(400))) / speed).long().clamp_min(1)
        return frames * mask

    @torch.inference_mode()
    def synthesize(self, tokens, lengths, speakers, speed=1.0):
        """Free-running synthesis: predicted durations, pitch, voicing and energy."""
        hidden, mask = self.encode(tokens, lengths, speakers)
        durations = self.predict_durations(hidden, mask, speed)
        frames, frame_mask, frame_lengths, owner = self.expand(hidden, durations, mask, speakers)
        prosody_hidden, prosody = self.predict_prosody(frames, frame_mask)
        # A vowel is voiced: keep its frames voiced (tiny-voca's `voiced_vowels`).
        vowel = self.vowel_tokens[tokens].gather(1, owner) & frame_mask
        prosody = torch.cat((prosody[..., :1], torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                             prosody[..., 2:]), dim=-1)
        wave = self.decode(prosody_hidden, self.hard_prosody(prosody), frame_mask)
        return wave, frame_lengths * self.config.hop, durations


def parameter_counts(model):
    groups = {
        "embeddings": [model.tokens, model.voices, model.frame_voices, model.frame_position],
        "text encoder": [model.encoder],
        "duration predictor": [model.duration],
        "frame transformer A + prosody": [model.prosody_stack, model.prosody_head, model.prosody_projection],
        "frame transformer B": [model.acoustic_stack],
        "head": [model.head],
    }
    counts = {name: sum(p.numel() for m in mods for p in m.parameters()) for name, mods in groups.items()}
    counts["total"] = sum(p.numel() for p in model.parameters())
    return counts
