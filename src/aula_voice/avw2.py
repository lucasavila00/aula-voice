"""aula's quantized weight file from its float32 weight file.

    uv run --frozen python -m aula_voice.avw2 IN.avw OUT.avw

IN is the weight file that aula makes from a release (`weightFile` of aula's engine, from
model.safetensors and config.json): format "AVW2", each tensor "f32". OUT has the same header and
the same tensors, each stored by its name and its shape (`dtype_of`). aula's engine decodes each tensor to f32 at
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

# The parts that store f16. In i8 each of them changes what the voice says or how loud it is:
# - The networks that sample the pitch (and the levels of the highs) and the lengths. A small error moves a length to the next frame, or makes another
#   melody.
# - All that reads the text, because its states feed these networks: the language model, the reading and the embeddings. George in aula's engine, 44
#   sentences against float32: with these parts in i8, 23 of 2,969 lengths change and the pitch is 0.117 semitones away (mean). In f16, 1 length and 0.005
#   semitones. The file has 45.5 MB in place of 29.7 MB.
# - The layer that takes the harmonic source into the head. In i8 a voice of 48 kHz is up to 0.6 dB too quiet above 1 kHz.
F16 = re.compile(
    r"model\.(duration_flow|prosody_flow|head\.source_in"
    r"|text_model|text_states|tokens|voices|reading_tokens|reading_encoder|reading_stack|frame_position|frame_voices)(\..*)?"
)


def dtype_of(name, shape):
    """The storage of the tensor `name`: "f16", "i8" or "f32"."""
    if np.prod(shape[:-1]) <= 1:   # a vector: i8 has a scale for each channel, so it is larger than f32
        return "f32"
    return "f16" if F16.fullmatch(name) else "i8"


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
        dtype = dtype_of(name, values.shape)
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
