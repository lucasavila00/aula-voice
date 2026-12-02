// The accuracy check: the engine against ONNX Runtime (onnxruntime-web, one thread, in Node) on the
// same inputs. Prints, for each model call, whether the durations are equal, and the audio's largest
// error and signal-to-noise ratio.
//
//   ENGINES=rust node packages/engine-tests/scripts/compare.ts <model.onnx> <weights.avw> <cues.json> [out.json]
//
// ENGINES picks the engine (src/engines.ts; default: the first that is built). PARITY=1 uses its parity
// build; ORT_LEVEL sets ONNX Runtime's graph optimization level (default "all").
//
// tiny-voca: <model.onnx> is the graph with the noise as an input (engine_weights --noise-input), and
// <cues.json> is results/tiny-voca.json (scripts/tiny_voca_cues.py). Both get the same noise.
// student: <cues.json> is results/kokoro.json. Each cue is run twice: with the predicted durations,
// and with Kokoro's durations (`student_durations`) as given durations, if the graph takes them.
import { readFile, writeFile } from "node:fs/promises";
import * as ort from "onnxruntime-web";
import { engines } from "../src/engines.ts";

ort.env.wasm.numThreads = 1;

const [onnxPath, weightsPath, cuesPath, outPath] = process.argv.slice(2);
const build = engines[0];
const weights = await readFile(weightsPath);
const engine = await build.create(process.env.PARITY === "1" ? build.parityWasm : build.wasm,
  weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));
const level = (process.env.ORT_LEVEL ?? "all") as "all" | "disabled";
const session = await ort.InferenceSession.create(onnxPath, { executionProviders: ["wasm"], graphOptimizationLevel: level });
console.log(`engine ${build.name}${process.env.PARITY === "1" ? " (parity build)" : ""} against ONNX Runtime Web (${level})`);
const cues = JSON.parse(await readFile(cuesPath, "utf8"));

const i64 = (xs: ArrayLike<number>) => new ort.Tensor("int64", BigInt64Array.from(Array.from(xs), BigInt), [1, xs.length]);
const f32 = (x: number) => new ort.Tensor("float32", Float32Array.of(x), [1]);

/** Standard normal noise from a fixed seed, the same for both runtimes. */
function gaussian(count: number, seed: number): Float32Array {
  const out = new Float32Array(count);
  let s = seed >>> 0 || 1;
  const next = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0), (s + 1) / 4294967297);
  for (let i = 0; i < count; i += 2) {
    const r = Math.sqrt(-2 * Math.log(next()));
    const a = 2 * Math.PI * next();
    out[i] = r * Math.cos(a);
    if (i + 1 < count) out[i + 1] = r * Math.sin(a);
  }
  return out;
}

interface Row { cue: number; call: number; tokens: number; equal: boolean; frames: number; maxError: number; snr: number;
  peak: number; given: boolean }
const rows: Row[] = [];

function compare(cue: number, call: number, tokens: number, given: boolean, ours: { audio: Float32Array; durations: Int32Array },
  audio: Float32Array, durations: BigInt64Array) {
  const equal = ours.durations.length === durations.length && ours.durations.every((d, i) => BigInt(d) === durations[i]);
  let maxError = 0, signal = 0, error = 0, peak = 0;
  if (equal && audio.length === ours.audio.length) {
    for (let i = 0; i < audio.length; i++) {
      const e = ours.audio[i] - audio[i];
      maxError = Math.max(maxError, Math.abs(e));
      peak = Math.max(peak, Math.abs(audio[i]));
      signal += audio[i] * audio[i];
      error += e * e;
    }
  }
  const snr = equal ? 10 * Math.log10(signal / Math.max(error, 1e-30)) : NaN;
  const frames = ours.durations.reduce((a, b) => a + b, 0);
  rows.push({ cue, call, tokens, equal, frames, maxError, snr, peak, given });
  console.log(`cue ${cue} call ${call}${given ? " (given durations)" : ""}: ${tokens} tokens, ${frames} frames, ` +
    `durations ${equal ? "equal" : "DIFFER"}, max error ${maxError.toExponential(2)} (peak ${peak.toFixed(3)}), SNR ${snr.toFixed(1)} dB`);
  if (!equal) console.log("  ours", Array.from(ours.durations).join(" "), "\n  onnx", Array.from(durations).join(" "));
}

for (const [c, cue] of cues.entries()) {
  if (engine.kind === "tiny-voca") {
    for (const [s, sentence] of cue.sentences.entries()) {
      let noise = new Float32Array(0);
      const ours = engine.speak(sentence.ids, { stress: sentence.stress, voice: 1,
        noise: (frames) => (noise = gaussian(frames * engine.hop, 1000 * c + s)) });
      const out = await session.run({ tokens: i64(sentence.ids), stress: i64(sentence.stress), voice: new ort.Tensor("int64",
        BigInt64Array.of(1n), [1]), speed: f32(1), pitch_shift: f32(0), pitch_range: f32(1),
        noise: new ort.Tensor("float32", noise, [1, noise.length]) }).catch(() => null);
      if (!out) {
        // The graph needs noise of its own length: the total frames differ.
        compare(c, s, sentence.ids.length, false, ours, new Float32Array(0), new BigInt64Array(0));
        continue;
      }
      compare(c, s, sentence.ids.length, false, ours, out.audio.data as Float32Array, out.durations.data as BigInt64Array);
    }
  } else {
    const givenInput = session.inputNames.includes("given_durations");
    for (const given of givenInput ? [false, true] : [false]) {
      const ids = cue.input_ids;
      const ours = engine.speak(ids, { voice: 0, durations: given ? cue.student_durations : undefined });
      const feeds: Record<string, ort.Tensor> = { input_ids: i64(ids), voice: new ort.Tensor("int64", BigInt64Array.of(0n), [1]),
        speed: f32(1) };
      if (givenInput) feeds.given_durations = i64(given ? cue.student_durations : ours.durations);
      const out = await session.run(feeds);
      compare(c, 0, ids.length, given, ours, out.audio.data as Float32Array, out.durations.data as BigInt64Array);
    }
  }
}
const worst = Math.max(...rows.map((r) => r.maxError));
const lowest = Math.min(...rows.filter((r) => r.equal).map((r) => r.snr));
console.log(`${rows.filter((r) => r.equal).length}/${rows.length} calls with equal durations; (of those) ` +
  `largest error ${worst.toExponential(2)}; lowest SNR ${lowest.toFixed(1)} dB`);
if (outPath) await writeFile(outPath, JSON.stringify({ kind: engine.kind, rows }, null, 1));
process.exitCode = rows.every((r) => r.equal) ? 0 : 1;
