"""int8.py <model file> <new file>: the weights rounded to int8 with one scale for each output channel. The new file has the rounded values in
fp32 (only to measure). Prints the bytes that a file with int8 weights has: 1-D weights stay fp16."""

import sys
import json
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

a, b = map(Path, sys.argv[1:3])
size = 0
with safe_open(a, "pt") as s:
    meta = s.metadata()
    T = {k: s.get_tensor(k) for k in s.keys()}
out = {}
for k, v in T.items():
    if k == "known" or v.dim() < 2:
        out[k] = v if k == "known" else v.float()
        size += v.numel() * v.element_size()
        continue
    v = v.float()
    emb = k in ("characters.weight", "slots.weight", "passes")
    dims = tuple(range(v.dim() - 1)) if emb else tuple(range(1, v.dim()))
    scale = v.abs().amax(dims, keepdim=True) / 127
    scale[scale == 0] = 1
    out[k] = (v / scale).round().clamp(-127, 127) * scale
    size += v.numel() + 4 * scale.numel()
save_file({k: v.contiguous() for k, v in out.items()}, b, metadata=meta)
head = a.stat().st_size - sum(v.numel() * v.element_size() for v in T.values())
print(json.dumps({"file": a.parent.name, "fp16 bytes": a.stat().st_size, "int8 bytes": size + head}))
