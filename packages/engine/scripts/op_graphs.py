"""One-op ONNX graphs, in the shapes and patterns of our exports, for the op-by-op parity check
(scripts/ops.ts): which float32 formula gives ONNX Runtime Web's bytes for each op?

    uv run python packages/engine/scripts/op_graphs.py <out folder>

The constant weights come from the same seeded generator as test/parity/fixtures.ts `random`, so
scripts/ops.ts makes the same weights without reading them from the graph.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROWS = 37   # an odd number of rows, for the tails of the kernels


def lcg(seed, count):
    """test/parity/fixtures.ts `random`: floats in [-0.5, 0.5), as float32."""
    s = (seed & 0xFFFFFFFF) or 1
    out = np.empty(count, np.float64)
    for i in range(count):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = s / 4294967296 - 0.5
    return out.astype(np.float32)


def save(folder, name, nodes, inputs, outputs, initializers):
    graph = helper.make_graph(nodes, name, inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(folder / f"{name}.onnx"))


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    # Linear layers: Add(bias, MatMul(x, W)), as the exporter writes them.
    for k, n in [(192, 576), (192, 192), (192, 640), (640, 192), (128, 2), (128, 1), (256, 1202), (3, 192), (256, 768),
                 (768, 256), (192, 98), (192, 36), (192, 3)]:
        w = numpy_helper.from_array(0.2 * lcg(1000 * k + n, k * n).reshape(k, n), "W")
        b = numpy_helper.from_array(0.2 * lcg(7 + n, n), "b")
        save(folder, f"linear_{k}x{n}", [helper.make_node("MatMul", ["x", "W"], ["m"]), helper.make_node("Add", ["b", "m"], ["y"])],
             [value("x", [1, ROWS, k])], [value("y", [1, ROWS, n])], [w, b])
    # MatMul of two activations (attention).
    save(folder, "matmul_48", [helper.make_node("MatMul", ["a", "c"], ["y"])],
         [value("a", [4, ROWS, 48]), value("c", [4, 48, ROWS])], [value("y", [4, ROWS, ROWS])], [])
    save(folder, "matmul_values", [helper.make_node("MatMul", ["a", "c"], ["y"])],
         [value("a", [4, ROWS, ROWS]), value("c", [4, ROWS, 48])], [value("y", [4, ROWS, 48])], [])
    for c in (128, 192, 256):
        w = numpy_helper.from_array(1 + 0.2 * lcg(31 + c, c), "w")
        b = numpy_helper.from_array(0.2 * lcg(37 + c, c), "b")
        save(folder, f"layernorm_{c}", [helper.make_node("LayerNormalization", ["x", "w", "b"], ["y"], axis=-1, epsilon=1e-5)],
             [value("x", [1, ROWS, c])], [value("y", [1, ROWS, c])], [w, b])
    save(folder, "softmax", [helper.make_node("Softmax", ["x"], ["y"], axis=-1)], [value("x", [4, ROWS, ROWS])],
         [value("y", [4, ROWS, ROWS])], [])
    # GELU as torch exports it: x * (erf(x / sqrt 2) + 1) * 0.5.
    def const(name, v):
        return numpy_helper.from_array(np.array(v, np.float32), name)

    save(folder, "gelu", [helper.make_node("Div", ["x", "r2"], ["d"]), helper.make_node("Erf", ["d"], ["e"]),
                          helper.make_node("Add", ["e", "one"], ["a"]), helper.make_node("Mul", ["x", "a"], ["m"]),
                          helper.make_node("Mul", ["m", "half"], ["y"])],
         [value("x", ["n"])], [value("y", ["n"])], [const("r2", 1.4142135381698608), const("one", 1.0), const("half", 0.5)])
    for op in ("Exp", "Sin", "Cos", "Log", "Sqrt", "Erf"):
        save(folder, op.lower(), [helper.make_node(op, ["x"], ["y"])], [value("x", ["n"])], [value("y", ["n"])], [])
    # The duration predictor's convolution (kernel 3) and a depthwise one (kernel 7), NCW.
    w = numpy_helper.from_array(0.2 * lcg(3, 128 * 192 * 3).reshape(128, 192, 3), "W")
    b = numpy_helper.from_array(0.2 * lcg(5, 128), "b")
    save(folder, "conv3", [helper.make_node("Conv", ["x", "W", "b"], ["y"], pads=[1, 1], kernel_shape=[3])],
         [value("x", [1, 192, ROWS])], [value("y", [1, 128, ROWS])], [w, b])
    w = numpy_helper.from_array(0.2 * lcg(9, 192 * 7).reshape(192, 1, 7), "W")
    b = numpy_helper.from_array(0.2 * lcg(11, 192), "b")
    save(folder, "depthwise7", [helper.make_node("Conv", ["x", "W", "b"], ["y"], pads=[3, 3], kernel_shape=[7], group=192)],
         [value("x", [1, 192, ROWS])], [value("y", [1, 192, ROWS])], [w, b])
    print(f"wrote the op graphs to {folder}")


if __name__ == "__main__":
    main()
