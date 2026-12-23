"""Kokoro v1.0 `bf_emma`, called as aula calls it: one run per batch of at most 510 tokens, with the
pad token 0 at both ends, the style row of the token count, and the speed.

The ONNX export returns each token's duration as a float, in frames of 600 samples. Kokoro rounds
them inside the model, and the audio is exactly the sum of the rounded durations times 600 samples.
The student's frame is 300 samples, so its durations are the rounded ones times 2.

On CUDA, ONNX Runtime picks its cuDNN algorithms by timing them, and the audio then changes from
run to run. Deterministic compute and the default algorithms (no timing) give the same bytes on
every run on one machine. The bytes still differ between the CPU and CUDA, and can differ between
GPU models.

With `f0=True`, the graph has one more output: Kokoro's F0 curve (issue #63), the tensor that its
decoder makes the sound from. The weights and the other nodes stay the same; only the list of
graph outputs grows. The curve has one value per 300 samples (two per Kokoro frame): the decoder
repeats each value 300 times (`f0_upsamp`, nearest) before its sine source, so value t is the F0 of
samples [300 t, 300 t + 300), the student's frame t. The sine source calls a sample voiced when its
F0 is above 10 Hz (`l_sin_gen`, a strict `Greater`).
"""

from pathlib import Path

import numpy as np

from .pins import KOKORO_VOICE, kokoro_files

FRAME = 600
MAX_TOKENS = 510
STYLE = 256
# Kokoro's F0 curve in the pinned graph: [1, frames], in Hz, before the decoder's `f0_upsamp`.
F0_TENSOR = "/encoder/Reshape_output_0"
F0_HOP = 300
# The voicing threshold of Kokoro's sine source (`l_sin_gen`): voiced when F0 > 10 Hz.
F0_VOICED_HZ = 10.0


def with_f0_output(path: Path) -> bytes:
    """The graph at `path` with Kokoro's F0 curve as a third output, serialized."""
    import onnx

    model = onnx.load(str(path))
    if F0_TENSOR not in {o for n in model.graph.node for o in n.output}:
        raise RuntimeError(f"{path} has no tensor {F0_TENSOR}")
    model.graph.output.append(onnx.helper.make_tensor_value_info(F0_TENSOR, onnx.TensorProto.FLOAT, [1, "f0_frames"]))
    return model.SerializeToString()


class Kokoro:
    def __init__(self, directory: Path, device: str = "cuda", f0: bool = False, voice: str = KOKORO_VOICE):
        import onnxruntime as ort

        files = kokoro_files(directory, voice)
        self.voice = voice
        self.styles = np.fromfile(files[f"{voice}.bin"], dtype="<f4").reshape(-1, STYLE)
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
            options.enable_cpu_mem_arena = False  # the arena keeps memory for each new length: 6 GB after 100 clips
        graph = with_f0_output(files["model.onnx"]) if f0 else str(files["model.onnx"])
        self.session = ort.InferenceSession(graph, options, providers=providers)
        self.f0 = f0
        if device == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                "CUDA is not available to ONNX Runtime: uv sync --locked --no-default-groups --group gpu --group dev"
            )
        self.device = device
        self.version = ort.__version__
        self.last_f0 = None

    def __call__(self, ids: list[int], speed: float) -> tuple[np.ndarray, np.ndarray]:
        """The audio (float32, 24 kHz) and the duration of each token in Kokoro frames (ints, the
        pads included). `ids` has no pads. With `f0=True`, `last_f0` then holds the F0 curve
        (float32 Hz, one value per 300 samples of the audio)."""
        if not 0 < len(ids) <= MAX_TOKENS:
            raise ValueError(f"{len(ids)} tokens; Kokoro takes 1 to {MAX_TOKENS}")
        style = self.styles[min(len(ids), len(self.styles)) - 1][None]
        audio, durations, *f0 = self.session.run(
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
        if self.f0:
            self.last_f0 = np.ascontiguousarray(f0[0][0], dtype=np.float32)
            if len(self.last_f0) * F0_HOP != len(audio):
                raise RuntimeError(f"the F0 curve has {len(self.last_f0)} values for {len(audio)} samples")
        return audio, frames
