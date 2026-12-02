"""Candidate references for byte parity: which one could the engine match bit for bit?

    uv run python packages/engine/scripts/references.py <dump folder> <tiny-voca-noise.onnx> <random.onnx> [--evaluator N]

The dump folder is written by `scripts/parity.ts --dump`: for each call its inputs, the engine's audio
and ONNX Runtime Web's audio. This script runs the same calls on:
    ort-native-all   ONNX Runtime (Python, CPU, one thread), all graph optimizations
    ort-native-none  the same, graph optimizations disabled
    onnx-reference   onnx.reference.ReferenceEvaluator (numpy), on the first N calls only (slow)
and prints, for each pair of runtimes: the share of bit-identical samples, the largest error, the
largest ULP distance and the lowest SNR. It also runs each native session twice (determinism).
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator


def ulp_line(x):
    bits = x.astype(np.float32).view(np.int32).astype(np.int64)
    return np.where(bits < 0, -(2**31) - bits, bits)


def compare(ours, ref):
    if ours.shape != ref.shape:
        return None
    error = ours.astype(np.float64) - ref.astype(np.float64)
    signal = float(np.sum(ref.astype(np.float64) ** 2))
    noise = float(np.sum(error**2))
    return {
        "identical": float(np.mean(ours.view(np.int32) == ref.view(np.int32))),
        "max_abs": float(np.max(np.abs(error))),
        "max_ulp": int(np.max(np.abs(ulp_line(ours) - ulp_line(ref)))),
        "snr": float("inf") if noise == 0 else 10 * np.log10(signal / noise),
    }


def session(path, level):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = level
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def feeds(call):
    if call["kind"] == "tiny-voca":
        out = {"tokens": np.array([call["ids"]], np.int64), "stress": np.array([call["stress"]], np.int64),
               "voice": np.array([call["voice"]], np.int64), "speed": np.array([call["speed"]], np.float32),
               "pitch_shift": np.array([0], np.float32), "pitch_range": np.array([1], np.float32)}
    else:
        out = {"input_ids": np.array([call["ids"]], np.int64), "voice": np.array([call["voice"]], np.int64),
               "speed": np.array([call["speed"]], np.float32)}
    return out


def main():
    folder, tiny, student = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    evaluator_calls = int(sys.argv[sys.argv.index("--evaluator") + 1]) if "--evaluator" in sys.argv else 2
    graphs = {"tiny-voca": tiny, "student": student}
    sessions = {kind: {"ort-native-all": session(path, ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
                       "ort-native-none": session(path, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)}
                for kind, path in graphs.items()}
    evaluators = {}
    print(f"onnxruntime {ort.__version__} (native CPU), onnx {onnx.__version__}")
    results = {}
    done = {"tiny-voca": 0, "student": 0}
    for meta in sorted(folder.glob("*.json")):
        call = json.loads(meta.read_text())
        kind = call["kind"]
        base = str(meta)[: -len(".json")]
        outputs = {"engine": np.fromfile(base + ".engine.f32", np.float32),
                   "ort-web-all": np.fromfile(base + ".ortweb.f32", np.float32)}
        f = feeds(call)
        if call["noise"]:
            f["noise"] = np.fromfile(base + ".noise.f32", np.float32)[None, :]
        for name, s in sessions[kind].items():
            first = s.run(["audio"], f)[0].reshape(-1)
            second = s.run(["audio"], f)[0].reshape(-1)
            outputs[name] = first
            deterministic = bool(np.array_equal(first.view(np.int32), second.view(np.int32)))
            results.setdefault(f"{kind} {name} run1 = run2", []).append(deterministic)
        if done[kind] < evaluator_calls:
            if kind not in evaluators:
                evaluators[kind] = ReferenceEvaluator(str(graphs[kind]))
            try:
                outputs["onnx-reference"] = evaluators[kind].run(["audio"], f)[0].reshape(-1).astype(np.float32)
            except Exception as error:  # noqa: BLE001 - the evaluator fails on some ops: say which
                results.setdefault(f"{kind} onnx-reference fails", []).append(f"{type(error).__name__}: {error}"[:120])
        done[kind] += 1
        names = list(outputs)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                c = compare(outputs[a], outputs[b])
                if c:
                    results.setdefault(f"{kind} {a} vs {b}", []).append(c)
    print(f"{'pair':58} {'identical':>9} {'max abs':>9} {'max ULP':>11} {'min SNR':>8}")
    for key, rows in results.items():
        if isinstance(rows[0], str):
            print(f"{key:58} {len(rows)} calls: {rows[0]}")
            continue
        if isinstance(rows[0], bool):
            print(f"{key:58} {sum(rows)}/{len(rows)} calls bit-identical")
            continue
        identical = np.mean([r["identical"] for r in rows])
        print(f"{key:58} {100 * identical:8.2f}% {max(r['max_abs'] for r in rows):9.2e} "
              f"{max(r['max_ulp'] for r in rows):11d} {min(r['snr'] for r in rows):7.1f}  ({len(rows)} calls)")


if __name__ == "__main__":
    main()
