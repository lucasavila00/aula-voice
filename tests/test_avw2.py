import json
import struct

import numpy as np

from aula_voice.avw2 import dtype_of, quantize, read

SHAPES = [
    ("model.tokens.weight", [5, 4]),
    ("model.acoustic_stack.blocks.0.attention.qkv.weight", [4, 12]),
    ("model.acoustic_stack.blocks.0.attention.qkv.bias", [12]),
    ("model.acoustic_stack.blocks.0.depthwise.weight", [7, 4]),
    ("model.prosody_stack.blocks.0.expand.weight", [4, 6]),
    ("model.head.embed.weight", [7, 3, 8]),
    ("model.head.blocks.0.project.weight", [6, 8]),
    ("model.head.blocks.0.gamma", [8]),
    ("model.head.out.weight", [8, 9]),
    ("model.prosody_flow.out.weight", [8, 3]),
    ("vowel_tokens", [5]),
]


def weight_file(seed=0):
    """An all-f32 AVW2 file as aula's `weightFile` writes it."""
    rng = np.random.default_rng(seed)
    entries = ", ".join(f'["{n}", [{", ".join(map(str, s))}], "f32"]' for n, s in SHAPES)
    header = f'{{"kind": "student", "config": {{"vocab": 5}}, "student_config": {{"a":-3}}, "tensors": [{entries}]}}'
    data = b"AVW2" + struct.pack("<I", len(header)) + header.encode()
    data += bytes(-len(data) % 16)
    values = []
    for _, shape in SHAPES:
        v = rng.standard_normal(shape).astype("<f4")
        v[..., 0] = 0  # an output channel of zeros: its scale is 0
        values.append(v)
        data += v.tobytes() + bytes(-v.nbytes % 16)
    return data, values


def test_the_scheme_by_name():
    assert [dtype_of(n, s) for n, s in SHAPES] == ["f16", "i8", "f32", "i8", "i8", "i8", "i8", "f32", "i8", "f16", "f32"]
    assert dtype_of("model.prosody_flow.blocks.0.expand.weight", (128, 512)) == "f16"
    assert dtype_of("model.duration_flow.blocks.0.expand.weight", (128, 512)) == "f16"
    assert dtype_of("model.head.source_in.weight", (903, 256)) == "f16"
    for name in (
        "text_model.encoder.layers.0.query", "text_states", "reading_tokens", "reading_encoder.blocks.0.expand", "reading_stack.blocks.0.expand",
        "frame_position", "frame_voices", "voices",
    ):
        assert dtype_of(f"model.{name}.weight", (2, 192)) == "f16", name
    assert dtype_of("model.encoder.blocks.0.expand.weight", (192, 768)) == "i8"   # the encoder of the sound part
    assert dtype_of("model.duration_flow.blocks.0.expand.bias", (512,)) == "f32"
    assert dtype_of("model.voices.weight", (1, 192)) == "f32"


def test_the_same_input_gives_the_same_bytes_and_each_tensor_its_storage():
    data, values = weight_file()
    out = quantize(data)
    assert out == quantize(data)
    assert out[:4] == b"AVW2" and len(out) % 16 == 0
    (length,) = struct.unpack("<I", out[4:8])
    header = json.loads(out[8 : 8 + length])
    assert header["student_config"] == {"a": -3}
    at = -(-(8 + length) // 16) * 16
    for (name, shape, dtype), v in zip(header["tensors"], values):
        assert dtype == dtype_of(name, shape)
        count = v.size
        if dtype == "f32":
            size = count * 4
            assert out[at : at + size] == v.tobytes(), name
        elif dtype == "f16":
            size = count * 2
            got = np.frombuffer(out, "<f2", count, at).reshape(shape)
            assert np.array_equal(got, v.astype(np.float16)), name
        else:
            channels = shape[-1]
            size = channels * 4 + count
            scales = np.frombuffer(out, "<f4", channels, at)
            codes = np.frombuffer(out, np.int8, count, at + channels * 4).reshape(-1, channels)
            assert np.array_equal(scales, np.abs(v.reshape(-1, channels)).max(axis=0) / np.float32(127))
            assert scales[0] == 0 and not codes[:, 0].any()
            decoded = codes.astype(np.float32) * scales
            assert np.all(np.abs(decoded - v.reshape(-1, channels)) <= scales / 2 + 1e-7), name
        at += -(-size // 16) * 16
    assert at == len(out)


def test_the_input_must_be_all_f32():
    data, _ = weight_file()
    try:
        read(quantize(data))
    except ValueError as error:
        assert 'not "f32"' in str(error)
    else:
        raise AssertionError("a quantized input")
