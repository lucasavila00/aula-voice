"""The int8 file of a model, for a release: the same weights in about half of the bytes.

    .venv/bin/python -m aula_voice.g2p.int8 <run folder>/g2p-with-list.safetensors <new file>/g2p.safetensors

Each weight with two or more axes is a tensor of the type I8, with its scales in the tensor `<name>.scale` (F32, one for each
output channel): value = code * scale. This is the "i8" of the voice files (`avw2.py`), and the same code writes it. The bias
and the weights of the norms stay fp16. The configuration, the list of pronunciations and the known words do not change.
Each run gives the same bytes: aula pins the SHA-256 of the file.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..avw2 import scales_and_codes
from .model import SCALE, is_table


def int8(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for name, values in tensors.items():
        if name == "known" or values.ndim < 2:
            out[name] = values
            continue
        table = is_table(name)
        scales, codes = scales_and_codes(values.astype(np.float32) if table else np.moveaxis(values.astype(np.float32), 0, -1))
        out[name] = np.ascontiguousarray(codes if table else np.moveaxis(codes, -1, 0))
        out[name + SCALE] = scales
    return out


def in_order(data: bytes) -> bytes:
    """The safetensors file `data` with its metadata in the order of the names: the library gives them a random order."""
    end = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:end])
    header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
    text = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + data[end:]


def main(argv=None):
    from safetensors import safe_open
    from safetensors.numpy import save

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    with safe_open(args.model, "np") as stream:
        header = stream.metadata()
        tensors = {name: stream.get_tensor(name) for name in stream.keys()}  # noqa: SIM118
    if any(name.endswith(SCALE) for name in tensors):
        raise SystemExit(f"{args.model} is an int8 file already")
    args.output.write_bytes(in_order(save(int8(tensors), metadata=header)))
    print(f"{args.output}: {args.output.stat().st_size} bytes (from {args.model.stat().st_size})")


if __name__ == "__main__":
    main()
