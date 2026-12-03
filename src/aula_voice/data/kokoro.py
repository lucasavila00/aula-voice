"""Kokoro v1.0 `bf_emma`, called as aula calls it: one run per batch of at most 510 tokens, with the
pad token 0 at both ends, the style row of the token count, and the speed.

The ONNX export returns each token's duration as a float, in frames of 600 samples. Kokoro rounds
them inside the model, and the audio is exactly the sum of the rounded durations times 600 samples.
The student's frame is 300 samples, so its durations are the rounded ones times 2.

On CUDA, ONNX Runtime picks its cuDNN algorithms by timing them, and the audio then changes from
run to run. Deterministic compute and the default algorithms (no timing) give the same bytes on
every run on one machine. The bytes still differ between the CPU and CUDA, and can differ between
GPU models.
"""

from pathlib import Path

import numpy as np

from .pins import KOKORO_VOICE, kokoro_files

FRAME = 600
MAX_TOKENS = 510
STYLE = 256


class Kokoro:
    def __init__(self, directory: Path, device: str = "cuda"):
        import onnxruntime as ort

        files = kokoro_files(directory)
        self.styles = np.fromfile(files[f"{KOKORO_VOICE}.bin"], dtype="<f4").reshape(-1, STYLE)
        options = ort.SessionOptions()
        options.use_deterministic_compute = True
        options.log_severity_level = 3
        # Without algorithm timing, cuDNN warns that some convolutions run "in fallback mode" on each
        # new input length. They are about 1.5 times slower; the warnings are hidden.
        ort.set_default_logger_severity(3)
        if device == "cuda":
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(files["model.onnx"]), options, providers=providers)
        if device == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                "CUDA is not available to ONNX Runtime: uv sync --locked --no-default-groups --group gpu --group dev"
            )
        self.device = device
        self.version = ort.__version__

    def __call__(self, ids: list[int], speed: float) -> tuple[np.ndarray, np.ndarray]:
        """The audio (float32, 24 kHz) and the duration of each token in Kokoro frames (ints, the
        pads included). `ids` has no pads."""
        if not 0 < len(ids) <= MAX_TOKENS:
            raise ValueError(f"{len(ids)} tokens; Kokoro takes 1 to {MAX_TOKENS}")
        style = self.styles[min(len(ids), len(self.styles)) - 1][None]
        audio, durations = self.session.run(
            None,
            {
                "input_ids": np.array([[0, *ids, 0]], dtype=np.int64),
                "style": style,
                "speed": np.array([speed], dtype=np.float32),
            },
        )
        audio = np.ascontiguousarray(audio[0], dtype=np.float32)
        frames = np.maximum(np.rint(durations[0]), 1).astype(np.int64)
        if int(frames.sum()) * FRAME != len(audio):
            raise RuntimeError(f"durations sum to {int(frames.sum()) * FRAME} samples, the audio has {len(audio)}")
        return audio, frames
