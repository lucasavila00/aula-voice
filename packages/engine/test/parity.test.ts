// Parity tests of the two builds of the engine (asconfig.json):
//   parity     must give the bytes of the reference: ONNX Runtime Web 1.31.1, one WASM thread, graph
//              optimizations disabled. In CI the reference is test/parity/reference.ts, a plain copy of
//              ONNX Runtime's arithmetic that gives its bytes (scripts/reference-check.ts checks this on
//              the real models). With the model files, the tests also compare with ONNX Runtime Web itself.
//   optimized  may break parity for speed, where the owner agrees. Its durations must equal the parity
//              build's; its audio must stay within TOLERANCE of the parity build's.
//
// Tests marked `todo` show where the engine does not match yet. Remove `todo` when it does.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import * as ort from "onnxruntime-web";
import { createEngine, type Kind } from "../src/engine.ts";
import { bufferOf, difference, integers, modelFiles, randomWeights, sha256, wasmBytes } from "./parity/fixtures.ts";
import { probedEngine, readStages } from "./parity/probe.ts";
import { durations, encoderAndLogits, weightsFrom, type Trig } from "./parity/reference.ts";

const parityBytes = await readFile(resolve(import.meta.dirname, "../build/engine-parity.wasm"));
const mathf = (await WebAssembly.instantiate(await readFile(resolve(import.meta.dirname, "../build/mathf.wasm")),
  { env: { abort: () => {} } })).instance.exports as any;
const apply = (op: number) => (x: Float32Array) => {
  const at = mathf.buffer(x.length);
  new Float32Array(mathf.memory.buffer, at, x.length).set(x);
  mathf.apply(op, at, x.length);
  return new Float32Array(mathf.memory.buffer, at, x.length).slice();
};
const trig: Trig = { sin: apply(1), cos: apply(2) };

/** How far the optimized build may be from the parity build (audio against audio, the same durations).
 * tiny-voca's pulse train turns a small pitch change into a phase shift, so its audio moves more. */
export const TOLERANCE: Record<Kind, { snr: number; maxAbs: number }> = {
  "tiny-voca": { snr: 40, maxAbs: 3e-2 },
  student: { snr: 100, maxAbs: 1e-5 },
};

/** Fixed inputs: lengths 1, 2, 5, 17, 37 and 70, ids over the whole table, some speeds. */
function inputs(kind: Kind) {
  const n = integers(kind === "tiny-voca" ? 21 : 22);
  const vocab = kind === "tiny-voca" ? 76 : 178;
  return [1, 2, 5, 17, 37, 70].map((length, i) => {
    const ids = Array.from({ length }, () => n(vocab));
    return { ids, stress: ids.map(() => n(3)), speed: [1, 0.9, 1.3, 1, 0.5, 2][i] };
  });
}

const weightsOf = (kind: Kind) => randomWeights(kind, { durationBias: Math.log1p(3) });

for (const kind of ["tiny-voca", "student"] as Kind[]) {
  test(`${kind}: the optimized build has the parity build's durations, and its audio within the tolerance`, async () => {
    const optimized = await createEngine(wasmBytes, weightsOf(kind));
    const parity = await createEngine(parityBytes, weightsOf(kind));
    for (const input of inputs(kind)) {
      const options = { stress: kind === "tiny-voca" ? input.stress : undefined, speed: input.speed, seed: 5 };
      const a = optimized.speak(input.ids, options);
      const b = parity.speak(input.ids, options);
      assert.deepEqual(a.durations, b.durations, `durations of ${input.ids.length} tokens`);
      if (sha256(a.audio) === sha256(b.audio)) continue;
      const d = difference(a.audio, b.audio);
      assert.ok(d.snr >= TOLERANCE[kind].snr && d.maxAbs <= TOLERANCE[kind].maxAbs,
        `${input.ids.length} tokens: SNR ${d.snr.toFixed(1)} dB, max error ${d.maxAbs.toExponential(2)}`);
    }
  });

  test(`${kind}: the parity build's encoder, logits and durations are ONNX Runtime's bytes (reference copy)`,
    { todo: "the engine does not follow ONNX Runtime's order of operations yet" }, async () => {
      const file = weightsOf(kind);
      const weights = weightsFrom(file);
      const { engine, raw } = await probedEngine(parityBytes, file);
      for (const input of inputs(kind)) {
        const stress = kind === "tiny-voca" ? input.stress : undefined;
        const voice = kind === "tiny-voca" ? 1 : 0;
        const expected = encoderAndLogits(weights, trig, input.ids, input.stress, voice);
        const expectedDurations = durations(weights, input.ids, expected.logits, input.speed);
        const out = engine.speak(input.ids, { stress, voice, speed: input.speed, seed: 1 });
        assert.deepEqual(Array.from(out.durations), expectedDurations, `durations of ${input.ids.length} tokens`);
        const total = expectedDurations.reduce((x, y) => x + y, 0);
        const stages = readStages(raw, kind, input.ids.length, total, false, out.audio);
        assert.ok(stages, "the engine's memory layout changed: update test/parity/probe.ts");
        assert.equal(sha256(stages.logits), sha256(expected.logits), `logits of ${input.ids.length} tokens`);
        assert.equal(sha256(stages.encoder), sha256(expected.encoder), `encoder of ${input.ids.length} tokens`);
      }
    });
}

// --- With the model files (not in CI) -----------------------------------------------------------------

const files = modelFiles();
const real = { skip: files ? false : "set AULA_VOICE_EXPORTS and AULA_VOICE_RESULTS (the model files)" };

test("the reference copy gives ONNX Runtime Web's durations on the real models (scripts/reference-check.ts checks all bytes)", real, async () => {
  ort.env.wasm.numThreads = 1;
  for (const kind of ["tiny-voca", "student"] as Kind[]) {
    const weights = weightsFrom(await bufferOf(kind === "tiny-voca" ? files!.tinyWeights : files!.studentWeights));
    const graph = kind === "tiny-voca" ? files!.tinyOnnx : resolve(process.env.AULA_VOICE_EXPORTS!, "random.onnx");
    const session = await ort.InferenceSession.create(graph, { executionProviders: ["wasm"], graphOptimizationLevel: "disabled" });
    const cues = JSON.parse(await readFile(kind === "tiny-voca" ? files!.tinyCues : files!.studentCues, "utf8"));
    const calls = kind === "tiny-voca" ? cues[0].sentences : [{ ids: cues[0].input_ids, stress: cues[0].input_ids.map(() => 0) }];
    for (const call of calls) {
      const i64 = (xs: number[]) => new ort.Tensor("int64", BigInt64Array.from(xs, (x) => BigInt(x)), [1, xs.length]);
      const expected = encoderAndLogits(weights, trig, call.ids, call.stress, kind === "tiny-voca" ? 1 : 0);
      const ours = durations(weights, call.ids, expected.logits, 1);
      const total = ours.reduce((a, b) => a + b, 0);
      const feeds: Record<string, ort.Tensor> = kind === "tiny-voca"
        ? { tokens: i64(call.ids), stress: i64(call.stress), voice: new ort.Tensor("int64", BigInt64Array.of(1n), [1]),
          speed: new ort.Tensor("float32", Float32Array.of(1), [1]), pitch_shift: new ort.Tensor("float32", Float32Array.of(0), [1]),
          pitch_range: new ort.Tensor("float32", Float32Array.of(1), [1]),
          noise: new ort.Tensor("float32", new Float32Array(total * 256), [1, total * 256]) }
        : { input_ids: i64(call.ids), voice: new ort.Tensor("int64", BigInt64Array.of(0n), [1]),
          speed: new ort.Tensor("float32", Float32Array.of(1), [1]) };
      const out = await session.run(feeds);
      assert.deepEqual(Array.from(out.durations.data as BigInt64Array, Number), ours, `${kind} durations`);
    }
    await session.release();
  }
});

test("the parity build gives ONNX Runtime Web's audio bytes on the real models", {
  ...real, todo: "the engine does not follow ONNX Runtime's order of operations yet",
}, async () => {
  ort.env.wasm.numThreads = 1;
  const kind: Kind = "student";
  const engine = await createEngine(parityBytes, await bufferOf(files!.studentWeights));
  const session = await ort.InferenceSession.create(resolve(process.env.AULA_VOICE_EXPORTS!, "random.onnx"),
    { executionProviders: ["wasm"], graphOptimizationLevel: "disabled" });
  const cues = JSON.parse(await readFile(files!.studentCues, "utf8"));
  for (const cue of cues.slice(0, 3)) {
    const ids: number[] = cue.input_ids;
    const out = await session.run({ input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, (x) => BigInt(x)), [1, ids.length]),
      voice: new ort.Tensor("int64", BigInt64Array.of(0n), [1]), speed: new ort.Tensor("float32", Float32Array.of(1), [1]) });
    const ours = engine.speak(ids, { voice: 0 });
    assert.deepEqual(Array.from(ours.durations), Array.from(out.durations.data as BigInt64Array, Number), `${kind} durations`);
    assert.equal(sha256(ours.audio), sha256(out.audio.data as Float32Array), `${kind} audio bytes`);
  }
});
