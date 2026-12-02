// Is byte parity with ONNX Runtime Web reachable? src/reference.ts follows ONNX Runtime's
// arithmetic op by op (the recipes of packages/engine/scripts/ops.ts). This script compares its encoder output, duration
// logits and durations with ONNX Runtime Web (one thread) on the cues and on random inputs, bit for bit.
//
//   node packages/engine-tests/scripts/reference-check.ts <graphs> [count]
//
// <graphs> holds the *.durations.onnx graphs of packages/engine/scripts/stages.py. AULA_VOICE_EXPORTS and
// AULA_VOICE_RESULTS name the model files (src/fixtures.ts).
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import * as ort from "onnxruntime-web";
import { difference, integers, modelFiles } from "../src/fixtures.ts";
import { durations, encoderAndLogits, loadWeights, musl as trig } from "../src/reference.ts";

ort.env.wasm.numThreads = 1;
const [graphs, countArg] = process.argv.slice(2);
const count = Number(countArg ?? 20);
const files = modelFiles();
if (!files || !graphs) throw new Error("set AULA_VOICE_EXPORTS and AULA_VOICE_RESULTS, and give the graphs folder");



const i64 = (xs: number[]) => new ort.Tensor("int64", BigInt64Array.from(xs, (x) => BigInt(x)), [1, xs.length]);
const ENCODER = "/encoder/norm/LayerNormalization_output_0", LOGITS = "/duration/out/Add_output_0";

for (const kind of ["tiny-voca", "student"] as const) {
  const weights = await loadWeights(kind === "tiny-voca" ? files.tinyWeights : files.studentWeights);
  const path = resolve(graphs, kind === "tiny-voca" ? "tiny-voca-noise.durations.onnx" : "random.durations.onnx");
  const cues = JSON.parse(await readFile(kind === "tiny-voca" ? files.tinyCues : files.studentCues, "utf8"));
  const inputs: { ids: number[]; stress: number[]; speed: number; label: string }[] = kind === "tiny-voca"
    ? cues.flatMap((c: any, i: number) => c.sentences.map((s: any) => ({ ids: s.ids, stress: s.stress, speed: 1, label: `cue ${i}` })))
    : cues.map((c: any, i: number) => ({ ids: c.input_ids, stress: c.input_ids.map(() => 0), speed: 1, label: `cue ${i}` }));
  const n = integers(kind === "tiny-voca" ? 5 : 6);
  for (let i = 0; i < count; i++) {
    const length = i % 4 === 3 ? 128 + n(200) : 1 + n(127);
    const ids = Array.from({ length }, () => n(weights.vocab));
    inputs.push({ ids, stress: ids.map(() => n(3)), speed: [0.5, 0.9, 1, 1.3, 2, 3.7][i % 6], label: `random ${i}` });
  }
  for (const level of ["disabled", "all"] as const) {
    const session = await ort.InferenceSession.create(path, { executionProviders: ["wasm"], graphOptimizationLevel: level });
    let calls = 0, encoderSame = 0, logitsSame = 0, durationsSame = 0, tokens = 0;
    let worstEncoder = 1, worstLogits = 1;
    for (const input of inputs) {
      const feeds: Record<string, ort.Tensor> = kind === "tiny-voca"
        ? { tokens: i64(input.ids), stress: i64(input.stress), voice: new ort.Tensor("int64", BigInt64Array.of(1n), [1]),
          speed: new ort.Tensor("float32", Float32Array.of(input.speed), [1]) }
        : { input_ids: i64(input.ids), voice: new ort.Tensor("int64", BigInt64Array.of(0n), [1]),
          speed: new ort.Tensor("float32", Float32Array.of(input.speed), [1]) };
      const out = await session.run(Object.fromEntries(session.inputNames.map((name) => [name, feeds[name]])));
      const ours = encoderAndLogits(weights, trig, input.ids, input.stress, kind === "tiny-voca" ? 1 : 0);
      const e = difference(ours.encoder, out[ENCODER].data as Float32Array);
      const l = difference(ours.logits, out[LOGITS].data as Float32Array);
      const d = durations(weights, input.ids, ours.logits, input.speed);
      const theirs = Array.from(out.durations.data as BigInt64Array, Number);
      calls++;
      tokens += input.ids.length;
      encoderSame += +(e.identical === e.samples);
      logitsSame += +(l.identical === l.samples);
      durationsSame += +(d.every((v, i) => v === theirs[i]));
      worstEncoder = Math.min(worstEncoder, e.identical / e.samples);
      worstLogits = Math.min(worstLogits, l.identical / l.samples);
    }
    console.log(`${kind}, ORT ${level}: ${calls} calls (${tokens} tokens, up to ${Math.max(...inputs.map((x) => x.ids.length))} in one call): ` +
      `encoder bit-identical ${encoderSame}/${calls} (worst call ${(100 * worstEncoder).toFixed(2)}%), logits ${logitsSame}/${calls} ` +
      `(worst ${(100 * worstLogits).toFixed(2)}%), durations ${durationsSame}/${calls}`);
    await session.release();
  }
}
