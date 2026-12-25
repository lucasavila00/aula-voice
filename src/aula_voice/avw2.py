"""aula's quantized weight file from its float32 weight file.

    uv run --frozen python -m aula_voice.avw2 IN.avw OUT.avw

IN is the weight file that aula makes from a release (`weightFile` of aula's engine, from
model.safetensors and config.json): format "AVW2", each tensor "f32". OUT has the same header and
the same tensors, each stored by its name (`dtype_of`). aula's engine decodes each tensor to f32 at
load. The format:

    "AVW2"  u32 header length (little endian)  JSON header  zero bytes to a multiple of 16
    tensor 0  zero bytes to a multiple of 16
    tensor 1 ...

- "f32": the values, little endian.
- "f16": the values as IEEE half floats (round to nearest even), little endian.
- "i8": one f32 scale for each output channel (the last axis), then one signed byte for each
  value. scale = max |w| / 127, code = round(w / scale), value = code * scale.

The script gives the same bytes on each run: aula pins the SHA-256 of each output (aula#1693).
"""

import argparse
import json
import re
import struct

import numpy as np

MAGIC = b"AVW2"

# The head tensors that move F0 and the phase, and the matrices of the head blocks: f16, not i8.
# With i8 head blocks, the log-mel error of the UK_George voice (v0.0.1-george) is up to 0.33 dB
# at the 99th percentile; with f16 head blocks it is 0.12 dB or less.
F16 = re.compile(r"model\.head\.(out|source_in|embed|blocks\.\d+\.(expand|project))\.weight")
# The matrices of the acoustic stack. The network that samples the pitch (`model.prosody_flow`) stays f32: with i8 its
# F0 moves by 1.7 cents on average (up to 42), and with f16 by 0.03 cents, which already moves the phase too much.
# The network that samples the lengths (`model.duration_flow`) stays f32 too: a small error can move a length to the next frame.
I8 = re.compile(r"model\.acoustic_stack\.blocks\.\d+\.(attention\.qkv|attention\.out|expand|project)\.weight")


def dtype_of(name):
    """The storage of the tensor `name`: "f16", "i8" or "f32"."""
    if F16.fullmatch(name):
        return "f16"
    if I8.fullmatch(name):
        return "i8"
    return "f32"


def _pad(data):
    return data + bytes(-len(data) % 16)


def scales_and_codes(values):
    """The scales (f32) of the output channels (the last axis) of `values`, and its codes (int8). The G2P files have them too."""
    channels = values.shape[-1]
    rows = values.reshape(-1, channels)
    scales = (np.abs(rows).max(axis=0) / np.float32(127)).astype("<f4")
    safe = np.where(scales > 0, scales, np.float32(1))
    codes = np.clip(np.rint(rows / safe), -127, 127).astype(np.int8)
    return scales, codes.reshape(values.shape)


def quantize_i8(values):
    """The bytes of an "i8" tensor: the scales, then the codes."""
    scales, codes = scales_and_codes(values)
    return scales.tobytes() + codes.tobytes()


def read(data):
    """The header (as text and as JSON) and the f32 tensors of an all-f32 AVW2 file."""
    if data[:4] != MAGIC:
        raise ValueError(f"the input is not an AVW2 file: it starts with {data[:4]!r}")
    (length,) = struct.unpack("<I", data[4:8])
    text = data[8 : 8 + length].decode()
    header = json.loads(text)
    at = -(-(8 + length) // 16) * 16
    tensors = []
    for name, shape, dtype in header["tensors"]:
        if dtype != "f32":
            raise ValueError(f'the tensor "{name}" of the input is "{dtype}", not "f32"')
        count = int(np.prod(shape, dtype=np.int64))
        values = np.frombuffer(data, dtype="<f4", count=count, offset=at).reshape(shape)
        tensors.append((name, values))
        at += -(-(count * 4) // 16) * 16
    if at != len(data):
        raise ValueError(f"the input has {len(data)} bytes; its header gives {at}")
    return text, tensors


def quantize(data):
    """The bytes of the quantized file of the all-f32 AVW2 file `data`."""
    text, tensors = read(data)
    body = []
    for name, values in tensors:
        dtype = dtype_of(name)
        if dtype == "f32":
            raw = values.astype("<f4").tobytes()
        elif dtype == "f16":
            raw = values.astype("<f2").tobytes()
        else:
            raw = quantize_i8(values)
        if dtype != "f32":
            # The header keeps aula's text; only the dtype of the entry changes.
            entry = re.compile(r'(\["' + re.escape(name) + r'", \[[0-9, ]*\], )"f32"\]')
            text, found = entry.subn(rf'\1"{dtype}"]', text)
            if found != 1:
                raise ValueError(f'the header has no entry for "{name}"')
        body.append(_pad(raw))
    header = text.encode()
    return _pad(MAGIC + struct.pack("<I", len(header)) + header) + b"".join(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="aula's float32 weight file (AVW2, all tensors f32)")
    parser.add_argument("output", help="the quantized weight file")
    args = parser.parse_args()
    with open(args.input, "rb") as stream:
        data = stream.read()
    out = quantize(data)
    with open(args.output, "wb") as stream:
        stream.write(out)
    print(f"{args.output}: {len(out)} bytes (from {len(data)})")


if __name__ == "__main__":
    main()
