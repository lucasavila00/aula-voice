"""ONNX export of the student: one utterance, Kokoro's token ids in, audio and durations out.

    uv run --frozen python -m aula_voice.export --output exports/student.onnx [--checkpoint ckpt.pt] [--fp16]

Inputs
    input_ids  int64 [1, N]    Kokoro token ids, with the pad token 0 at both ends (as Kokoro)
    voice      int64 [1]       index into the model's voices (0 is bf_emma)
    speed      float32 [1]     1.0 = as predicted, larger is faster
Outputs
    audio      float32 [1, samples]
    durations  int64 [1, N]    frames per token, of `hop` (300) samples

ONNX has no inverse STFT, so the graph does it as a matrix product with the inverse-DFT basis, an
overlap-add of the shifted hops (four for the default head), and a division by the window sum. The basis is built in the
graph from its formula at run time (cos and sin of an integer product), so it adds no bytes to the
file.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from .config import Config
from .model import Student, hann, istft_crop

INPUTS = ("input_ids", "voice", "speed")
OUTPUTS = ("audio", "durations")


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


class Exportable(nn.Module):
    """The whole model. With `given_durations`, the graph takes the durations as a fourth input
    (it still runs the duration predictor): the speed check uses Kokoro's durations, so a model with
    random weights speaks for a real length of time."""

    def __init__(self, model, given_durations=False):
        super().__init__()
        self.model = model
        self.given_durations = given_durations

    def forward(self, input_ids, voice, speed, given=None):
        m = self.model
        c = m.config
        hidden = m.encoder(m.tokens(input_ids) + m.voices(voice)[:, None], None)
        output = m.duration(hidden, None)[..., 0]
        durations = torch.round((torch.exp(output.clamp(0, math.log1p(400))) - 1) / speed).long().clamp_min(1)
        if self.given_durations:
            durations = given + 0 * durations
        ends = durations.cumsum(1)
        total = ends[0, -1]
        frame = torch.arange(total)[None]
        index = _FrameOwners.apply(ends, frame)
        owned = durations.gather(1, index)
        offset = frame - (ends.gather(1, index) - owned)
        relative = (offset.to(hidden.dtype) + 0.5) / owned
        features = torch.stack((relative, 1 - relative, torch.log1p(owned.to(hidden.dtype)) / 4), dim=-1)
        expanded = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1]))
        expanded = expanded + m.frame_position(features) + m.frame_voices(voice)[:, None]
        prosody_hidden = m.prosody_stack(expanded, None)
        prosody = m.prosody_head(prosody_hidden)
        vowel = m.vowel_tokens[input_ids].gather(1, index)
        voiced = (torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1]) > 0).to(prosody.dtype)
        condition = torch.stack((prosody[..., 0].clamp(-2.0, 1.5), voiced, prosody[..., 2].clamp(-4.5, 3.0)), dim=-1)
        acoustic = m.acoustic_stack(prosody_hidden + m.prosody_projection(condition), None)
        real, imaginary = m.head.spectrum(acoustic, condition, None)
        zero = input_ids[0, :1, None] * 0
        frames = torch.cat((real, imaginary), dim=-1) @ inverse_dft_basis(c.istft_fft, zero)
        window = hann(c.istft_fft) + zero[0].to(torch.float32)
        audio = istft_crop(frames, window, c.hop, total)
        return audio, durations


class HeadOnly(nn.Module):
    """The head alone: frame transformer B's output and the condition in, audio out."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, hidden, condition):
        c = self.model.config
        real, imaginary = self.model.head.spectrum(hidden, condition, None)
        zero = torch.zeros_like(condition[0, :1, :1]).long()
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


def export(model, path, opset=17, given_durations=False):
    if model.config.head != "convnext":
        # The source-filter head (issue #45) is a test of the head in PyTorch only. Its graph needs the
        # fixed noise as a stored constant or an input, and the STFT filters; that is not done. The harmonic
        # head (issue #78) needs the pulse train and a forward DFT in the graph; that is done only after the
        # owner's pass on its smoke run.
        raise ValueError("only the ConvNeXt head exports to ONNX")
    wrapper = Exportable(model.eval(), given_durations).eval()
    axes = {"input_ids": {1: "tokens"}, "audio": {1: "samples"}, "durations": {1: "tokens"}}
    inputs, names = example_inputs(), list(INPUTS)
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
    keep = [n.name for n in model.graph.node if n.op_type in ("Cos", "Sin", "Exp", "Div", "Pad", "Mod")]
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
        if "config" in state:  # a checkpoint of aula_voice.train: its own model settings
            model = Student(Config.from_dict(state["config"]))
        model.load_state_dict(state.get("model", state))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(model, args.output)
    meta = {"sample_rate": model.config.sample_rate, "hop": model.config.hop, "voices": list(model.config.speakers),
            "inputs": list(INPUTS), "outputs": list(OUTPUTS)}
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    if args.fp16:
        half = args.output.with_suffix(".fp16.onnx")
        to_fp16(args.output, half)
        print(f"wrote {half} ({half.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
