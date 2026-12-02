"""ONNX Runtime CPU on the calls of the native bench (bench/src/main.rs): one thread, the best of N
runs of all calls, as x real time. Pin both to one core for the comparison:

    taskset -c 2 python packages/engine-rs/scripts/ort-native.py <model.onnx> <cues.json> [repeats]
    taskset -c 2 packages/engine-rs/target/release/aula-voice-bench <weights.avw> <cues.json>

The models: exports/speed/tiny-voca.onnx and exports/speed/student.onnx (it takes `given_durations`).
"""

import json
import sys
import time

import numpy as np
import onnxruntime as ort

model, cues_path = sys.argv[1], sys.argv[2]
repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 3
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

i64 = lambda xs: np.asarray([xs], dtype=np.int64)  # noqa: E731
one = lambda dtype, x: np.asarray([x], dtype=dtype)  # noqa: E731
calls = []
for cue in json.load(open(cues_path)):
    if "sentences" in cue:
        for s in cue["sentences"]:
            calls.append({"tokens": i64(s["ids"]), "stress": i64(s["stress"]), "voice": one(np.int64, 1),
                          "speed": one(np.float32, 1), "pitch_shift": one(np.float32, 0),
                          "pitch_range": one(np.float32, 1)})
    else:
        calls.append({"input_ids": i64(cue["input_ids"]), "voice": one(np.int64, 0), "speed": one(np.float32, 1),
                      "given_durations": i64(cue["student_durations"])})


def run() -> int:
    return sum(session.run(["audio"], call)[0].shape[-1] for call in calls)


run()  # warm up
best = float("inf")
for _ in range(repeats):
    start = time.perf_counter()
    samples = run()
    best = min(best, time.perf_counter() - start)
seconds = samples / 24000
print(f"ONNX Runtime {ort.__version__} CPU, 1 thread: {len(calls)} calls, {seconds:.1f} s of audio in {best:.3f} s: "
      f"{seconds / best:.1f}x real time")
