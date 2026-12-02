"""The weight file of the WebAssembly engine (packages/engine), made from an ONNX export.

    uv run python -m aula_voice.engine_weights model.onnx model.avw [--fp16] [--noise-input noisy.onnx]

The engine reads one model family only: tiny-voca's released graph ("tiny-voca") or the student's
graph of aula_voice.export ("student"). The kind is found from the graph's inputs.

The file:
    "AVW1", u32 header length, a JSON header, zeros to a multiple of 16 bytes, then the tensors.
    The header: {"kind", "dtype": "f32" | "f16", "config": {...}, "tensors": [[name, shape], ...]}.
    Each tensor is little-endian, in the order of the header, padded with zeros to 16 bytes.

The order of the tensors is the order in which the engine reads them (packages/engine/assembly). The
layouts are those of the engine's kernels:
    linear weights  [in, out]           (as the ONNX MatMul)
    convolutions    [kernel, in, out]   (a depthwise convolution: [kernel, channels])
    token tables    1.0 or 0.0 for each token id

`--noise-input` also writes a copy of tiny-voca's graph where the noise of the source (the graph's one
RandomNormalLike) is a graph input `noise` [1, samples]. The engine and ONNX Runtime can then get the
same noise, for the accuracy check.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

MAGIC = b"AVW1"


def _consumers(graph):
    out = {}
    for node in graph.node:
        for name in node.input:
            out.setdefault(name, []).append(node)
    return out


def parameters(model):
    """The model's parameters by their PyTorch names. Linear weights are stored by the exporter under
    generated names (`onnx::MatMul_*`), as [in, out]: each one is named from the bias of its Add."""
    graph = model.graph
    found = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    params = {name: value for name, value in found.items() if name.startswith("model.")}
    consumers = _consumers(graph)
    for node in graph.node:
        if node.op_type == "Identity" and node.input[0] in found and node.output[0].startswith("model."):
            params[node.output[0]] = found[node.input[0]]
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in found or node.input[1].startswith("model."):
            continue
        adds = [n for n in consumers.get(node.output[0], []) if n.op_type == "Add"]
        biases = [name for n in adds for name in n.input if name.startswith("model.") and name.endswith(".bias")]
        if len(biases) != 1:
            raise ValueError(f"no bias for {node.input[1]}")
        params[biases[0][: -len("bias")] + "weight"] = found[node.input[1]]
    return params


def token_tables(model):
    """The boolean token tables of the graph: tiny-voca's phone tokens (a token with at least one
    frame) and the vowel tokens (their frames are voiced)."""
    graph = model.graph
    consumers = _consumers(graph)
    tables = {}
    for node in graph.node:
        if node.op_type != "Constant":
            continue
        value = numpy_helper.to_array(node.attribute[0].t)
        if value.dtype != bool or value.ndim != 1 or value.size < 10:
            continue
        for gather in consumers.get(node.output[0], []):
            for user in consumers.get(gather.output[0], []):
                kind = {"Or": "phone_tokens", "GatherElements": "vowel_tokens"}.get(user.op_type)
                if kind:
                    tables[kind] = value.astype(np.float32)
    return tables


def _stack(prefix, layers):
    names = []
    for b in range(layers):
        p = f"{prefix}.blocks.{b}"
        names += [f"{p}.norm1.weight", f"{p}.norm1.bias", f"{p}.attention.qkv.weight", f"{p}.attention.qkv.bias",
                  f"{p}.attention.out.weight", f"{p}.attention.out.bias", f"{p}.norm2.weight", f"{p}.norm2.bias",
                  f"{p}.depthwise.weight", f"{p}.depthwise.bias", f"{p}.expand.weight", f"{p}.expand.bias",
                  f"{p}.project.weight", f"{p}.project.bias"]
    return names + [f"{prefix}.norm.weight", f"{prefix}.norm.bias"]


def _predictor():
    p = "model.duration"
    return [f"{p}.conv1.weight", f"{p}.conv1.bias", f"{p}.norm1.weight", f"{p}.norm1.bias", f"{p}.conv2.weight",
            f"{p}.conv2.bias", f"{p}.norm2.weight", f"{p}.norm2.bias", f"{p}.out.weight", f"{p}.out.bias"]


def _frames(acoustic_layers):
    return (["model.frame_voices.weight", "model.frame_position.weight", "model.frame_position.bias"]
            + _stack("model.prosody_stack", 2)
            + ["model.prosody_head.weight", "model.prosody_head.bias", "model.prosody_projection.weight",
               "model.prosody_projection.bias"]
            + _stack("model.acoustic_stack", acoustic_layers))


def order(kind, head_blocks=8):
    """The names of the tensors, in the order of the file (and of the engine)."""
    if kind == "tiny-voca":
        return (["model.tokens.weight", "model.stress.weight", "model.voices.weight"] + _stack("model.encoder", 4)
                + _predictor() + _frames(5)
                + ["model.vocoder.harmonic.weight", "model.vocoder.harmonic.bias", "model.vocoder.noise.weight",
                   "model.vocoder.noise.bias", "phone_tokens", "vowel_tokens"])
    head = ["model.head.embed.weight", "model.head.embed.bias", "model.head.norm_in.weight", "model.head.norm_in.bias"]
    for b in range(head_blocks):
        p = f"model.head.blocks.{b}"
        head += [f"{p}.depthwise.weight", f"{p}.depthwise.bias", f"{p}.norm.weight", f"{p}.norm.bias",
                 f"{p}.expand.weight", f"{p}.expand.bias", f"{p}.project.weight", f"{p}.project.bias", f"{p}.gamma"]
    head += ["model.head.norm_out.weight", "model.head.norm_out.bias", "model.head.out.weight", "model.head.out.bias"]
    return (["model.tokens.weight", "model.voices.weight"] + _stack("model.encoder", 4) + _predictor() + _frames(5)
            + head + ["vowel_tokens"])


def _layout(name, value):
    """The engine's layout of a tensor: convolutions as [kernel, in, out] or [kernel, channels]."""
    if value.ndim == 3:   # Conv1d weight [out, in / groups, kernel]
        if value.shape[1] == 1 and "depthwise" in name:
            return value[:, 0, :].T
        return value.transpose(2, 1, 0)
    return value


def kind_of(model):
    names = [i.name for i in model.graph.input]
    if names[:2] == ["tokens", "stress"]:
        return "tiny-voca"
    if names[0] == "input_ids":
        return "student"
    raise ValueError(f"not a model of the engine: inputs {names}")


def convert(source, target, fp16=False):
    model = onnx.load(str(source))
    kind = kind_of(model)
    params = {**parameters(model), **token_tables(model)}
    head_blocks = len({n.split(".")[3] for n in params if n.startswith("model.head.blocks.")})
    names = order(kind, head_blocks)
    missing = [n for n in names if n not in params]
    if missing:
        raise ValueError(f"missing tensors: {missing}")
    tensors = [(n, np.ascontiguousarray(_layout(n, params[n]), dtype=np.float16 if fp16 else np.float32)) for n in names]
    config = {"vocab": int(params["model.tokens.weight"].shape[0]), "voices": int(params["model.voices.weight"].shape[0]),
              "channels": int(params["model.tokens.weight"].shape[1])}
    if kind == "student":
        config["head_blocks"] = head_blocks
    header = json.dumps({"kind": kind, "dtype": "f16" if fp16 else "f32", "config": config,
                         "tensors": [[n, list(t.shape)] for n, t in tensors]}).encode()
    head = MAGIC + struct.pack("<I", len(header)) + header
    parts = [head, bytes(-len(head) % 16)]
    for _, t in tensors:
        data = t.astype(t.dtype.newbyteorder("<")).tobytes()
        parts += [data, bytes(-len(data) % 16)]
    Path(target).write_bytes(b"".join(parts))
    return kind


def with_noise_input(source, target):
    """tiny-voca's graph with its RandomNormalLike replaced by a graph input `noise` [1, samples]."""
    model = onnx.load(str(source))
    graph = model.graph
    random = [n for n in graph.node if n.op_type == "RandomNormalLike"]
    if len(random) != 1:
        raise ValueError(f"expected one RandomNormalLike, found {len(random)}")
    random[0].CopyFrom(helper.make_node("Identity", ["noise"], [random[0].output[0]], name="/NoiseInput"))
    graph.input.append(helper.make_tensor_value_info("noise", onnx.TensorProto.FLOAT, [1, "samples"]))
    onnx.save(model, str(target))


def main():
    parser = argparse.ArgumentParser(description="Write the engine's weight file from an ONNX export")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--fp16", action="store_true", help="Store the weights as fp16 (the engine computes in fp32)")
    parser.add_argument("--noise-input", type=Path, help="Also write tiny-voca's graph with the noise as an input")
    args = parser.parse_args()
    kind = convert(args.source, args.target, args.fp16)
    print(f"wrote {args.target} ({kind}, {args.target.stat().st_size / 1e6:.2f} MB)")
    if args.noise_input:
        with_noise_input(args.source, args.noise_input)
        print(f"wrote {args.noise_input}")


if __name__ == "__main__":
    main()
