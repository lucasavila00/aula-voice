"""Copies of an ONNX export for the engine's parity check (scripts/parity.ts).

    uv run python packages/engine/scripts/stages.py <model.onnx> <out folder>

Writes two graphs:
    <name>.stages.onnx      the model, with the output of each stage as an extra graph output
    <name>.durations.onnx   only the part that gives the durations (fast to run many times), with the
                            duration logits and the encoder's output as extra outputs

The stage names are the tensors of the exports (tiny-voca's `Exportable`, aula_voice.export). The
engine's values at the same stages are read from its memory (scripts/parity.ts).
"""

import sys
from pathlib import Path

import onnx
from onnx import helper

STAGES = {
    "tiny-voca": {
        "encoder": "/encoder/norm/LayerNormalization_output_0",
        "logits": "/duration/out/Add_output_0",
        "prosody": "/prosody_head/Add_output_0",
        "acoustic_in": "/Add_7_output_0",
        "acoustic": "/acoustic_stack/norm/LayerNormalization_output_0",
        "harmonic": "/harmonic/Add_output_0",
        "noise_filter": "/noise/Add_output_0",
    },
    "student": {
        "encoder": "/encoder/norm/LayerNormalization_output_0",
        "logits": "/duration/out/Add_output_0",
        "prosody": "/prosody_head/Add_output_0",
        "acoustic_in": "/Add_5_output_0",
        "acoustic": "/acoustic_stack/norm/LayerNormalization_output_0",
        "head_in": "/norm_in/LayerNormalization_output_0",
        "head_out": "/norm_out/LayerNormalization_output_0",
        "spectrum": "/out/Add_output_0",
    },
}


def kind_of(model):
    return "tiny-voca" if model.graph.input[0].name == "tokens" else "student"


def prune(model, outputs):
    """The part of the graph that the named outputs need: the other nodes, inputs and outputs go."""
    graph = model.graph
    producer = {o: n for n in graph.node for o in n.output}
    keep, todo, seen = set(), list(outputs), set()
    while todo:
        name = todo.pop()
        if name in seen or name not in producer:
            continue
        seen.add(name)
        node = producer[name]
        keep.add(id(node))
        todo.extend(node.input)
    needed = {i for n in graph.node if id(n) in keep for i in n.input}
    nodes = [n for n in graph.node if id(n) in keep]
    del graph.node[:]
    graph.node.extend(nodes)
    inputs = [i for i in graph.input if i.name in needed]
    del graph.input[:]
    graph.input.extend(inputs)
    del graph.output[:]
    graph.output.extend(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT if name != "durations"
                                                      else onnx.TensorProto.INT64, None) for name in outputs)
    initializers = [i for i in graph.initializer if i.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    return model


def main():
    source, folder = Path(sys.argv[1]), Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(source))
    kind = kind_of(model)
    produced = {o for n in model.graph.node for o in n.output}
    stages = STAGES[kind]
    missing = [name for name in stages.values() if name not in produced]
    if missing:
        raise SystemExit(f"tensors not in the graph: {missing}")
    stem = source.name.removesuffix(".onnx")
    staged = onnx.load(str(source))
    for stage, name in stages.items():
        staged.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    onnx.save(staged, str(folder / f"{stem}.stages.onnx"))
    if any(i.name == "given_durations" for i in model.graph.input):
        print("note: the graph takes given_durations; its durations output is the given durations")
    path = folder / f"{stem}.durations.onnx"
    onnx.save(prune(model, ["durations", stages["logits"], stages["encoder"]]), str(path))
    print(f"{kind}: wrote {folder / f'{stem}.stages.onnx'} and {path}")


if __name__ == "__main__":
    main()
