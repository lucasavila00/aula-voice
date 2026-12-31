"""ONNX export of the student: one utterance, Kokoro's token ids in, audio and durations out.

    uv run --frozen python -m aula_voice.export --output exports/student.onnx [--checkpoint ckpt.pt] [--fp16]

Inputs
    input_ids  int64 [1, N]    Kokoro token ids, with the pad token 0 at both ends (as Kokoro)
    voice      int64 [1]       index into the model's voices (0 is the voice of the set: bf_emma, pf_dora, ef_dora or UK_George)
    speed      float32 [1]     1.0 = as predicted, larger is faster
Outputs
    audio      float32 [1, samples]
    durations  int64 [1, N]    frames per token, of `hop` (300) samples

A voice with Config.text_states has three more inputs (aula_voice.text_model): pieces, piece_words and words.

ONNX has no inverse STFT, so the graph does it as a matrix product with the inverse-DFT basis, an
overlap-add of the shifted hops (four for the default head), and a division by the window sum. The basis is built in the
graph from its formula at run time (cos and sin of an integer product), so it adds no bytes to the
file.

The head "convnext-src" (issue #90) also has its source in the graph (`SourceGraph`): the harmonics with the
seeded start phases at the F0 of the condition, and their STFT. The graph computes them from its inputs,
with the start phases as 226 stored numbers; there is no noise.

With `Config.source_aperiodic`, the aperiodic part multiplies the STFT of a noise in time (issue #146). The graph makes it from the sample index (`TimeNoiseGraph`, issue #147): the same samples as
model.time_noise, bit for bit, with integer arithmetic only (opset 17 has no bitwise operators). With `Config.unvoiced_noise`, the graph
has the rule of ConvNeXtSourceHead.spectrum: the highs of an unvoiced frame are this noise only, and with `Config.breath_noise` all of a breath (model.noise_limit).

With `Config.pops`, the graph also has the train of pulses (`SourceGraph.pops`), and the head mixes it into the highs of the voiced frames.

With `Config.prosody` "flow", the graph has the 8 steps of the network one after the other, and it makes the noise from
`input_ids` (`flow_noise_graph`). So the inputs are the same for each voice. `Config.durations` "flow" is the same, on tokens.
With `Config.high_levels`, the network also gives the levels of the highs, from their own noise, and the head gets them.

`export_durations` writes the timing graph (issue #165): `input_ids` and `voice` in, integer durations
out. A full student still uses `export`.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from torch.nn import functional as F

from .config import FLOW, Config
from .flow import CURVES, DURATION_SEED, FLOW_SEED, LEVEL_SEED
from .levels import bands
from .model import NOISE_SEED, POP_PHASES, SEEDED_PHASES, harmonic_sum, hash32, noise_limit, source_band, ConvNeXtSourceHead, Student, hann, istft_crop
from .text import PAD

INPUTS = ("input_ids", "voice", "speed")
OUTPUTS = ("audio", "durations")
TEXT_INPUTS = ("pieces", "piece_words", "words")
DURATION_INPUTS = ("input_ids", "voice")
DURATION_OUTPUTS = ("durations",)


class _FrameOwners(torch.autograd.Function):
    """The token that owns each frame, by a running count of token ends (tiny-voca's export)."""

    @staticmethod
    def forward(ctx, ends, frame):
        zeros = torch.cat((torch.zeros_like(frame), ends.new_zeros((1, 1))), dim=1)
        counts = zeros.scatter_add(1, ends, torch.ones_like(ends))
        return counts.cumsum(1)[:, :-1]

    @staticmethod
    def symbolic(g, ends, frame):
        def constant(value):
            return g.op("Constant", value_t=torch.tensor(value, dtype=torch.int64))
        zeros = g.op("ConstantOfShape", g.op("Shape", frame), value_t=torch.zeros(1, dtype=torch.int64))
        zeros = g.op("Concat", zeros, constant([[0]]), axis_i=1)
        ones = g.op("ConstantOfShape", g.op("Shape", ends), value_t=torch.ones(1, dtype=torch.int64))
        counts = g.op("ScatterElements", zeros, ends, ones, axis_i=1, reduction_s="add")
        owners = g.op("CumSum", counts, constant(1))
        return g.op("Slice", owners, constant([0]), constant([-1]), constant([1]))


def inverse_dft_basis(n_fft, zero):
    """[2 * bins, n_fft]: rows that turn real and imaginary parts of a one-sided spectrum into a
    frame (torch.fft.irfft). `zero` is an int64 zero that depends on an input, so the exporter does
    not fold the basis into a stored constant."""
    bins = n_fft // 2 + 1
    k = torch.arange(bins)[:, None] + zero
    n = torch.arange(n_fft)[None, :]
    angle = (2 * math.pi / n_fft) * torch.remainder(k * n, n_fft).to(torch.float32)
    weight = torch.full((bins, 1), 2.0 / n_fft)
    weight[0, 0] = weight[-1, 0] = 1.0 / n_fft
    return torch.cat((weight * torch.cos(angle), -weight * torch.sin(angle)))


def forward_dft_basis(size, zero):
    """[size, 2 * bins]: columns that turn a frame into the real and imaginary parts of its one-sided
    spectrum (torch.fft.rfft). Built in the graph from its formula, as `inverse_dft_basis`."""
    bins = size // 2 + 1
    n = torch.arange(size)[:, None] + zero
    k = torch.arange(bins)[None, :]
    angle = (2 * math.pi / size) * torch.remainder(n * k, size).to(torch.float32)
    return torch.cat((torch.cos(angle), -torch.sin(angle)), dim=1)


def xor_low(a, b, bits):
    """a ^ b for int64 a >= 0 and 0 <= b < 2^bits, with arithmetic only: the bits above `bits` are a's, and
    each bit below is the sum of the two bits mod 2."""
    out = a - torch.remainder(a, 2 ** bits)
    for i in range(bits):
        out = out + torch.remainder(a // 2 ** i + b // 2 ** i, 2) * 2 ** i
    return out


def multiply32(a, factor):
    """a x factor mod 2^32 for 0 <= a < 2^32, in int64 with no overflow: a is cut into 16-bit halves."""
    high = torch.remainder((a // 65536) * factor, 65536)
    return torch.remainder(high * 65536 + torch.remainder(a, 65536) * factor, 2 ** 32)


def hash32_graph(value):
    """model.hash32 of each int64 in [0, 2^32), with arithmetic only."""
    value = xor_low(value, value // 2 ** 16, 16)
    value = multiply32(value, 0x7FEB352D)
    value = xor_low(value, value // 2 ** 15, 17)
    value = multiply32(value, 0x846CA68B)
    return xor_low(value, value // 2 ** 16, 16)


def time_noise_graph(n):
    """model.time_noise of the int64 sample indices n (n > -2^32): the same float32 values, bit for bit."""
    value = hash32_graph(torch.remainder(n + (NOISE_SEED + 2 ** 32), 2 ** 32))
    uniform = (value.double() + 0.5) / 2 ** 32
    return ((uniform - 0.5) * math.sqrt(12.0)).float()


def flow_noise_graph(input_ids, frames, curves=CURVES, start=FLOW_SEED):
    """flow.noise of flow.text_key in the graph [1, frames, curves], from the token ids [1, N] of a text: the hash32 values
    are exact, and the logarithm and the cosine are in float64. So the graph needs no noise input."""
    ids = input_ids[0]
    place = torch.cumsum(torch.ones_like(ids), 0) - 1
    parts = hash32_graph(place * 65536 + ids) * (ids != PAD).long()
    key = torch.remainder(parts.sum() + start + hash32(0), 2 ** 32)
    index = torch.arange(frames * curves) * 2 + key
    first, second = ((hash32_graph(torch.remainder(index + i, 2 ** 32)).double() + 0.5) / 2 ** 32 for i in (0, 1))
    value = torch.sqrt(-2 * torch.log(first)) * torch.cos(2 * math.pi * second)
    return value.float().reshape(1, -1, curves)


class TimeNoiseGraph(nn.Module):
    """The aperiodic noise in time (issue #146) in the graph: the rows 0 .. T - 1
    of model.time_noise_spectrum. The samples come from their index (time_noise_graph), from sample
    -(size - hop) / 2 on; the STFT is the frames of istft_crop, the Hann window and a DFT as a matrix product,
    divided by the square root of the sum of the squared window. It is a module, so its nodes are named
    "/noise/..." in the graph: to_fp16 keeps them in float32."""

    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, frame, zero):
        """frame: int64 [T], the frame indices 0 .. T - 1. Returns the real and imaginary parts [T, bins]."""
        c = self.config
        size, hop = c.istft_fft, c.hop
        parts, pad = size // hop, (size - hop) // 2
        # The chunks of hop samples: chunk u has the samples u x hop - pad .. (u + 1) x hop - pad - 1.
        chunk = torch.cat((frame, frame[-1:] + torch.arange(1, parts) + zero[0]))
        n = chunk[:, None] * hop - pad + torch.arange(hop)[None, :]
        chunks = time_noise_graph(n)   # [T + parts - 1, hop]
        last = chunks.shape[0] - (parts - 1)
        segments = torch.cat([chunks[k:last + k] for k in range(parts)], dim=-1)   # [T, size]
        window = hann(size) + zero[0].to(torch.float32)
        spectrum = (segments * window).double() @ forward_dft_basis(size, zero).double()
        real, imaginary = (spectrum.float() / window.square().sum().sqrt()).split(size // 2 + 1, dim=-1)
        return real, imaginary


class SourceGraph(nn.Module):
    """The source of the head "convnext-src" in the graph, for one utterance: the same numbers as
    ConvNeXtSourceHead.source and .source_spectrum with the seeded start phases (model.harmonic_train).

    - The pitch curve: log F0 interpolated from frame to frame, sample by sample, in float64; the phase of
      the fundamental is its running sum (CumSum in float64), reduced to [0, 2 pi).
    - The harmonics: a fixed count, enough for the lowest F0 (f0_min). A harmonic above the band limit gets
      the weight 0, so it adds exactly 0. The sum is model.harmonic_sum, as in harmonic_train, in blocks of
      HARMONIC_BLOCK harmonics: only the rounding of the sum can differ.
    - The STFT: the frames of istft_crop (whole hops), the Hann window, and a DFT as a matrix product.
    - The features of the head and the unit phasor of each bin (ConvNeXtSourceHead.source_features).
    It is a module, so its nodes are named "/source/..." in the graph: to_fp16 keeps them in float32.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

    def hertz(self, log_f0):
        """log(F0 / reference), the pitch of the condition, in Hz. It is computed here (as SourcedHead.frequency), so that
        to_fp16 keeps it in float32."""
        c = self.config
        return (c.pitch_reference_hz * torch.exp(log_f0.float())).clamp(c.f0_min, c.f0_max)

    def wave(self, f0, limit, fade, phases):
        """f0 [1, T] in Hz to a sum of harmonics [1, T * hop] (model.harmonic_train)."""
        c = self.config
        knots = torch.log(f0.double().clamp_min(1.0))
        following = torch.cat((knots[:, 1:], knots[:, -1:]), dim=1)
        weight = torch.arange(c.hop, dtype=torch.float64) / c.hop
        frequency = torch.exp(knots[..., None] * (1 - weight) + following[..., None] * weight).reshape(1, -1)
        theta = torch.remainder(2 * math.pi * torch.cumsum(frequency / c.sample_rate, dim=1), 2 * math.pi)
        harmonics = (limit * c.sample_rate / frequency).clamp_min(1.0)
        # `fade`: the soft edge (issue #138): harmonics up to limit x 2^fade, at fade_level
        present = (limit * 2.0 ** fade * c.sample_rate / frequency).clamp_min(1.0) if fade else harmonics
        theta, harmonics, present = theta.float(), harmonics.float(), present.float()
        top = math.ceil(limit * 2.0 ** fade * c.sample_rate / c.f0_min)
        if top >= len(phases):
            raise ValueError("f0_min too low for the table of start phases")
        return harmonic_sum(theta, harmonics, present, top, phases, fade) * torch.sqrt(2.0 / harmonics)

    def spectrum(self, wave, zero):
        """The STFT of `wave`: (real, imaginary) [1, T, bins], and the window."""
        size, hop = self.config.istft_fft, self.config.hop
        parts, pad = size // hop, (size - hop) // 2
        chunks = F.pad(wave, (pad, pad)).reshape(1, -1, hop)   # [1, T + parts - 1, hop]
        last = chunks.shape[1] - (parts - 1)
        segments = torch.cat([chunks[:, k:last + k] for k in range(parts)], dim=-1)   # [1, T, size]
        window = hann(size) + zero[0].to(torch.float32)
        # The DFT in float64: the phase of a weak bin (between harmonics, where the head may still put sound)
        # then follows torch.fft.rfft as closely as its own rounding allows.
        spectrum = (segments * window).double() @ forward_dft_basis(size, zero).double()
        return (*spectrum.float().split(size // 2 + 1, dim=-1), window)

    def pops(self, log_f0, zero):
        """The STFT of the pulses of Config.pops: (real, imaginary) [1, T, bins] (ConvNeXtSourceHead.pop_spectrum)."""
        real, imaginary, window = self.spectrum(self.wave(self.hertz(log_f0), Config.harmonic_limit, 0.0, POP_PHASES), zero)
        scale = window.square().sum().sqrt()
        return real / scale, imaginary / scale

    def forward(self, log_f0, zero):
        """log(F0 / reference) [1, T] (the pitch of the condition) to (features [1, T, 3 * bins], phasor
        real, phasor imaginary [1, T, bins])."""
        c = self.config
        real, imaginary, _ = self.spectrum(self.wave(self.hertz(log_f0), c.harmonic_limit, c.source_fade, SEEDED_PHASES), zero)
        magnitude = torch.sqrt(real.square() + imaginary.square())
        band = source_band(c, c.source_fade)
        if band is not None:   # above a lowered band limit and its soft edge: no source (model.source_band)
            magnitude = magnitude * (~band).to(torch.float32)
        some = magnitude > 1e-7
        norm = magnitude.clamp_min(1e-7)
        phasor_real = torch.where(some, real / norm, torch.ones_like(real))
        phasor_imaginary = torch.where(some, imaginary / norm, torch.zeros_like(imaginary))
        log_magnitude = (torch.log(magnitude + 1e-4) + 4) / 5
        features = torch.cat((log_magnitude, phasor_real, phasor_imaginary), dim=-1)
        if c.source_fade:   # the output band: the source phase only up to the band limit (issue #138)
            inside = (~source_band(c)).to(torch.float32)
            phasor_real = phasor_real * inside + (1 - inside)
            phasor_imaginary = phasor_imaginary * inside
        return features, phasor_real, phasor_imaginary


def head_spectrum(head, source, hidden, condition, zero, noise=None, levels=None):
    """The real and imaginary parts of the head's spectrum, with real arithmetic only (no complex type in
    the graph). `source` is the SourceGraph of the head "convnext-src", else None. `noise` is the
    TimeNoiseGraph of a head with Config.source_aperiodic, else None. `levels` are those of a head with
    Config.high_levels, else None."""
    if source is None:
        return head.spectrum(hidden, condition, None)
    assert isinstance(head, ConvNeXtSourceHead)
    features, phasor_real, phasor_imaginary = source(condition[..., 0], zero)
    extra = head.source_in(features)
    if levels is not None:
        extra = extra + head.level_in(levels)
    states = head.states(hidden, condition, None, extra)
    output = head.out(states).float()
    if levels is not None:   # to the log magnitudes only, which are the first of the three parts
        output = output + F.pad(head.level_out(levels), (0, 2 * head.bins))
    log_magnitude, phase, *aperiodic = output.split(head.bins, -1)
    log_magnitude, aperiodic = log_magnitude.clamp(max=6.0), [part.clamp(max=6.0) for part in aperiodic]
    magnitude = torch.exp(log_magnitude)
    real, imaginary = magnitude * torch.cos(phase), magnitude * torch.sin(phase)
    real, imaginary = real * phasor_real - imaginary * phasor_imaginary, real * phasor_imaginary + imaginary * phasor_real
    if head.config.pops:   # as ConvNeXtSourceHead.spectrum
        share, turn = head.pop_out(states).float().split(head.bins, -1)
        share = torch.sigmoid(share)
        pop_real, pop_imaginary = source.pops(condition[..., 0], zero)
        level, old = magnitude * torch.sqrt(share), torch.sqrt(1 - share)
        where = source_band(head.config) & (condition[..., 1:2] >= 0.5)
        mixed_real = real * old + level * (torch.cos(turn) * pop_real - torch.sin(turn) * pop_imaginary)
        mixed_imaginary = imaginary * old + level * (torch.cos(turn) * pop_imaginary + torch.sin(turn) * pop_real)
        real, imaginary = torch.where(where, mixed_real, real), torch.where(where, mixed_imaginary, imaginary)
    if aperiodic:   # Config.source_aperiodic
        frame = torch.cumsum(torch.ones_like(phase[0, :, 0], dtype=torch.int64), 0) - 1
        level = torch.exp(aperiodic[0])
        noise_real, noise_imaginary = noise(frame, zero)   # the STFT of the noise in time, made in the graph
        both_real, both_imaginary = real + level * noise_real, imaginary + level * noise_imaginary
        if not head.config.unvoiced_noise:
            return both_real, both_imaginary
        # The bins above the limit of the frame: the noise only, at the level of the two parts together.
        frequency = torch.arange(head.bins) * head.config.sample_rate / head.config.istft_fft
        region = frequency > noise_limit(head.config, condition)[..., None]
        level = torch.sqrt(magnitude.square() + level.square())
        real = torch.where(region, level * noise_real, both_real)
        imaginary = torch.where(region, level * noise_imaginary, both_imaginary)
    return real, imaginary


def source_graph(model):
    return SourceGraph(model.config) if model.config.head == "convnext-src" else None


def noise_graph(model):
    c = model.config
    return TimeNoiseGraph(c) if c.head == "convnext-src" and c.source_aperiodic else None


class Exportable(nn.Module):
    """The whole model. With `given_durations`, the graph takes the durations as a fourth input
    (it still runs the duration predictor): the speed check uses Kokoro's durations, so a model with
    random weights speaks for a real length of time."""

    def __init__(self, model, given_durations=False):
        super().__init__()
        if model.config.text_states and not (model.config.reading_encoder and hasattr(model, "text_model")):
            raise ValueError("the graph of a voice with Config.text_states needs Config.reading_encoder and its language model (Student.text_model)")
        if model.config.reading_encoder and given_durations:
            raise ValueError("no graph of a voice with Config.reading_encoder takes the durations")
        self.model = model
        self.given_durations = given_durations
        self.source = source_graph(model)
        self.noise = noise_graph(model)

    def forward(self, input_ids, voice, speed, *more):
        m = self.model
        c = m.config
        hidden = m.encoder(m.tokens(input_ids) + m.voices(voice)[:, None], None)
        reading = hidden   # what the networks of the lengths and of the pitch read
        if c.reading_encoder:
            x = m.reading_tokens(input_ids) + m.voices(voice)[:, None]
            reading = m.reading_encoder(x + m.text_states(m.text_model(*more)) if c.text_states else x, None)
        if c.durations == FLOW:
            output = m.duration_flow.walk(flow_noise_graph(input_ids, input_ids.shape[1], 1, DURATION_SEED), reading, None)[..., 0]
        else:
            output = m.duration(hidden, None)[..., 0]
        durations = torch.round((torch.exp(output.clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        if self.given_durations:
            durations = more[0] + 0 * durations
        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total)[None]
        index = _FrameOwners.apply(ends, frame)
        owned = durations.gather(1, index)
        offset = frame - (ends.gather(1, index) - owned)
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        def expand(states):
            return states.gather(1, index[..., None].expand(-1, -1, states.shape[-1])) + m.frame_position(features) + m.frame_voices(voice)[:, None]
        prosody_hidden = m.prosody_stack(expand(hidden), None)
        pitch_states = m.reading_stack(expand(reading), None) if c.reading_encoder else prosody_hidden
        if c.prosody == FLOW:
            start = flow_noise_graph(input_ids, total)
            if c.high_levels:   # as ProsodyFlow.noise
                start = torch.cat((start, flow_noise_graph(input_ids, total, bands(c.sample_rate), FLOW_SEED + LEVEL_SEED)), dim=-1)
            prosody = m.prosody_flow.walk(start, pitch_states, None)
        else:
            prosody = m.prosody_head(prosody_hidden)
        vowel = m.vowel_tokens[input_ids].gather(1, index)
        voiced = (torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1]) > 0).to(prosody.dtype)
        condition = torch.stack((prosody[..., 0].clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(prosody_hidden + m.prosody_projection(condition), None)
        levels = prosody[..., 3:] * voiced[..., None] if c.high_levels else None
        zero = input_ids[0, :1, None] * 0
        real, imaginary = head_spectrum(m.head, self.source, acoustic, condition, zero, self.noise, levels)
        frames = torch.cat((real, imaginary), dim=-1) @ inverse_dft_basis(c.istft_fft, zero)
        window = hann(c.istft_fft) + zero[0].to(torch.float32)
        audio = istft_crop(frames, window, c.hop, total)
        return audio, durations


class HeadOnly(nn.Module):
    """The head alone: frame transformer B's output and the condition in, audio out."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.source = source_graph(model)
        self.noise = noise_graph(model)

    def forward(self, hidden, condition):
        c = self.model.config
        zero = torch.zeros_like(condition[0, :1, :1]).long()
        real, imaginary = head_spectrum(self.model.head, self.source, hidden, condition, zero, self.noise)
        frames = torch.cat((real, imaginary), dim=-1) @ inverse_dft_basis(c.istft_fft, zero)
        window = hann(c.istft_fft) + zero[0].to(torch.float32)
        return istft_crop(frames, window, c.hop, hidden.shape[1])


def export_head(model, path, opset=17):
    c = model.config
    inputs = (torch.randn(1, 50, c.channels), torch.randn(1, 50, 3))
    with torch.no_grad():
        torch.onnx.export(HeadOnly(model.eval()).eval(), inputs, str(path), input_names=["hidden", "condition"],
                          output_names=["audio"], dynamic_axes={"hidden": {1: "frames"}, "condition": {1: "frames"},
                                                                "audio": {1: "samples"}},
                          opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


def example_inputs(length=40):
    ids = torch.randint(16, 170, (1, length))
    ids[0, 0] = ids[0, -1] = 0
    return ids, torch.tensor([0]), torch.tensor([1.0])


class DurationExportable(nn.Module):
    """The timing model: token ids and a voice in, integer frames out (issue #165).

    The rounding is `Student.predict_durations` at speed 1. There is no speed input and no audio.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, voice):
        # predict_durations uses expm1, which ONNX opset 17 cannot export. exp(x) - 1 is the same
        # rounding the full synthesis graph uses, and it matches predict_durations at speed 1.
        m = self.model
        lengths = torch.full(
            (input_ids.shape[0],), input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        hidden, mask = m.encode(input_ids, lengths, voice)
        output = m.duration(hidden, mask)[..., 0].float()
        frames = torch.round(torch.exp(output.clamp(0, math.log1p(400))) - 1).long().clamp_min(1)
        return frames * mask.to(frames.dtype)


def export_durations(model, path, opset=17):
    """Write the timing ONNX graph: input_ids and voice in, durations out."""
    model.eval()
    wrapper = DurationExportable(model).eval()
    ids, voice, _speed = example_inputs()
    with torch.no_grad():
        torch.onnx.export(wrapper, (ids, voice), str(path), input_names=list(DURATION_INPUTS),
                          output_names=list(DURATION_OUTPUTS),
                          dynamic_axes={"input_ids": {1: "tokens"}, "durations": {1: "tokens"}},
                          opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


def export(model, path, opset=17, given_durations=False):
    wrapper = Exportable(model.eval(), given_durations).eval()
    axes = {"input_ids": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    inputs, names = example_inputs(), list(INPUTS)
    if model.config.text_states:
        # Eight words of two pieces, and the start and the end.
        piece_words = torch.cat((torch.zeros(1), torch.arange(1, 9).repeat_interleave(2), torch.zeros(1))).long()[None]
        inputs = (*inputs, torch.arange(18)[None] % model.text_model.tokens.num_embeddings, piece_words, torch.arange(inputs[0].shape[1])[None] % 9)
        names += TEXT_INPUTS
        axes |= {"pieces": {1: "pieces"}, "piece_words": {1: "pieces"}, "words": {1: "tokens"}}
    if given_durations:
        inputs = (*inputs, torch.randint(1, 20, inputs[0].shape))
        names.append("given_durations")
        axes["given_durations"] = {1: "tokens"}
    with torch.no_grad():
        torch.onnx.export(wrapper, inputs, str(path), input_names=names, output_names=list(OUTPUTS),
                          dynamic_axes=axes, opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


def to_fp16(source, target):
    """fp16 weights and compute, with float32 inputs and outputs and the inverse STFT in float32."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(source))
    # The source of the head convnext-src and the noise in time stay in float32 (a phase k x theta needs
    # more than fp16).
    keep = [n.name for n in model.graph.node if n.op_type in ("Cos", "Sin", "Exp", "Div", "Pad", "Mod")
            or n.name.startswith(("/source/", "/noise/"))]
    half = convert_float_to_float16(model, keep_io_types=True, node_block_list=keep)
    onnx.save(half, str(target))
    return target


def main():
    parser = argparse.ArgumentParser(description="Export the student to ONNX")
    parser.add_argument("--checkpoint", type=Path, help="A state dict; random weights if left out")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp16", action="store_true", help="Also write <output>.fp16.onnx")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = Student(Config())
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if "config" in state:  # a checkpoint of aula_voice.pretrain: its own model settings
            model = Student(Config.from_dict(state["config"]))
        model.load_state_dict(state.get("model", state))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if model.config.parts == "durations":
        export_durations(model, args.output)
        inputs, outputs = DURATION_INPUTS, DURATION_OUTPUTS
    else:
        export(model, args.output)
        inputs, outputs = INPUTS, OUTPUTS
    meta = {"sample_rate": model.config.sample_rate, "hop": model.config.hop, "voices": list(model.config.speakers),
            "inputs": list(inputs), "outputs": list(outputs)}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    if args.fp16:
        half = args.output.with_suffix(".fp16.onnx")
        to_fp16(args.output, half)
        print(f"wrote {half} ({half.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
