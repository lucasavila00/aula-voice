"""The ONNX graphs of the speed check, with random weights, in exports/speed/.

    uv run --frozen python scripts/speed_graphs.py

- student.onnx: the whole model, durations given (Kokoro's), so a random model speaks for a real time.
- student-head.onnx: the head alone. Smaller heads too, in case the full head is too slow.
"""

from dataclasses import replace
from pathlib import Path

import torch

from aula_voice.config import Config
from aula_voice.export import export, export_head, to_fp16
from aula_voice.model import Student, parameter_counts

OUT = Path("exports/speed")
VARIANTS = {
    "": {},
    "-b4": {"head_blocks": 4},
    "-c192": {"head_channels": 192, "head_inner": 576},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, change in VARIANTS.items():
        torch.manual_seed(0)
        model = Student(replace(Config(), **change))
        counts = parameter_counts(model)
        export(model, OUT / f"student{suffix}.onnx", given_durations=True)
        export_head(model, OUT / f"student-head{suffix}.onnx")
        to_fp16(OUT / f"student{suffix}.onnx", OUT / f"student{suffix}.fp16.onnx")
        sizes = {p.name: round(p.stat().st_size / 1e6, 1) for p in OUT.glob(f"student{suffix}*.onnx")}
        print(suffix or "full", f"head {counts['head']:,}", f"total {counts['total']:,}", sizes)


if __name__ == "__main__":
    main()
