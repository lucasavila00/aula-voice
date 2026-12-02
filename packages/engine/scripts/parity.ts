// The parity check: the engine against ONNX Runtime Web (one WASM thread, in Node) on the same ONNX
// model, at three levels:
//   1. durations (integers): must be equal. A seeded fuzz of inputs and speeds, plus speeds chosen to
//      put a token's frames right at a rounding edge (k + 0.5).
//   2. audio and the stages before it: the share of bit-identical float32 values, the largest error,
//      the largest ULP distance and the SNR. ONNX Runtime with all graph optimizations against none is
//      the baseline (how much the reference moves by itself).
//   3. the engine's own determinism is in test/adversarial.test.ts and bench/parity-chrome.mjs.
//
//   uv run python packages/engine/scripts/stages.py <model.onnx> <graphs>     (once for each model)
//   node packages/engine/scripts/parity.ts <graphs> [out.json] [--fuzz N] [--dump folder]
//
// AULA_VOICE_EXPORTS and AULA_VOICE_RESULTS name the model files (see test/parity/fixtures.ts).
// <graphs> holds tiny-voca-noise.{stages,durations}.onnx and random.{stages,durations}.onnx.
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import * as ort from "onnxruntime-web";
import { readFileSync } from "node:fs";
import { bufferOf, difference, integers, modelFiles, random, sha256, type Difference } from "../../engine-tests/src/fixtures.ts";
import { layout, probedEngine, readStages } from "../test/parity/probe.ts";

const wasmBytes = readFileSync(resolve(import.meta.dirname, "../build/engine.wasm"));

ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const args = process.argv.slice(2);
const flag = (name: string, fallback: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : fallback;
};
const fuzzCount = Number(flag("--fuzz", "300"));
const dump = flag("--dump", "");
const [graphs, outPath] = args;
const files = modelFiles();
if (!files || !graphs) throw new Error("set AULA_VOICE_EXPORTS and AULA_VOICE_RESULTS, and give the graphs folder");

const i64 = (xs: ArrayLike<number>) => new ort.Tensor("int64", BigInt64Array.from(Array.from(xs), (x) => BigInt(x)), [1, xs.length]);
const f32 = (x: number) => new ort.Tensor("float32", Float32Array.of(x), [1]);
const voiceOf = (v: number) => new ort.Tensor("int64", BigInt64Array.of(BigInt(v)), [1]);

/** Standard normal noise from a seed, the same for both runtimes (as scripts/compare.ts). */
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

const session = (path: string, level: "all" | "disabled") =>
  ort.InferenceSession.create(path, { executionProviders: ["wasm"], graphOptimizationLevel: level });

interface Model {
  kind: "tiny-voca" | "student";
  vocab: number;
  stages: Record<"all" | "disabled", ort.InferenceSession>;
  durations: ort.InferenceSession;
  durationsNone: ort.InferenceSession;
  probe: Awaited<ReturnType<typeof probedEngine>>;
}

async function load(kind: "tiny-voca" | "student"): Promise<Model> {
  const stem = kind === "tiny-voca" ? "tiny-voca-noise" : "random";
  const weights = await bufferOf(kind === "tiny-voca" ? files!.tinyWeights : files!.studentWeights);
  const probe = await probedEngine(wasmBytes, weights);
  return {
    kind,
    vocab: probe.engine.header.config.vocab,
    stages: { all: await session(resolve(graphs, `${stem}.stages.onnx`), "all"),
      disabled: await session(resolve(graphs, `${stem}.stages.onnx`), "disabled") },
    durations: await session(resolve(graphs, `${stem}.durations.onnx`), "all"),
    durationsNone: await session(resolve(graphs, `${stem}.durations.onnx`), "disabled"),
    probe,
  };
}

interface Input { ids: number[]; stress: number[]; speed: number; voice: number; seed: number; label: string }

function feeds(m: Model, input: Input, noise?: Float32Array): Record<string, ort.Tensor> {
  const out: Record<string, ort.Tensor> = m.kind === "tiny-voca"
    ? { tokens: i64(input.ids), stress: i64(input.stress), voice: voiceOf(input.voice), speed: f32(input.speed),
      pitch_shift: f32(0), pitch_range: f32(1) }
    : { input_ids: i64(input.ids), voice: voiceOf(input.voice), speed: f32(input.speed) };
  if (noise) out.noise = new ort.Tensor("float32", noise, [1, noise.length]);
  return out;
}

async function onnxDurations(m: Model, input: Input) {
  const f = feeds(m, input);
  const wanted = Object.fromEntries(m.durations.inputNames.map((n) => [n, f[n]]));
  const out = await m.durations.run(wanted);
  const logits = out[m.durations.outputNames[1]].data as Float32Array;
  return { durations: Array.from(out.durations.data as BigInt64Array, Number), logits };
}

function engineDurations(m: Model, input: Input): number[] {
  return Array.from(m.probe.engine.durations(input.ids, { stress: m.kind === "tiny-voca" ? input.stress : undefined,
    voice: input.voice, speed: input.speed }));
}

// --- Level 1: durations ------------------------------------------------------------------------------

interface Flip { model: string; label: string; ids: number[]; stress: number[]; speed: number; token: number;
  engine: number; onnx: number; logit: number }

/** The frames before rounding, (exp(clamp(x, 0, log 401)) - 1) / speed, in float64. */
const unrounded = (x: number, speed: number) => Math.expm1(Math.min(Math.max(x, 0), Math.log1p(400))) / speed;

const tally = { expected: 0, referenceFlips: 0 };
const refusals: { model: string; label: string; ids: number[]; stress: number[]; speed: number; error: string; onnx: number[] }[] = [];

async function durationFlips(m: Model, input: Input, flips: Flip[]): Promise<number> {
  const theirs = await onnxDurations(m, input);
  let ours: number[];
  try {
    ours = engineDurations(m, input);
  } catch (error) {
    // The engine refuses an input that ONNX Runtime takes (for example only punctuation: no frames).
    refusals.push({ model: m.kind, label: input.label, ids: input.ids, stress: input.stress, speed: input.speed,
      error: (error as Error).message, onnx: theirs.durations });
    return 0;
  }
  // The chance of a flip of each token: the gap between the engine's and ONNX Runtime's unrounded
  // frames (a rounding edge falls in the gap with this probability, for a random speed).
  const stride = m.kind === "tiny-voca" ? 2 : 1;
  const base = m.probe.raw.begin(1);
  const [at] = layout(m.kind, base, input.ids.length, 0, false).logits;
  const logits = new Float32Array(m.probe.raw.memory.buffer, at, input.ids.length * stride);
  for (let t = 0; t < ours.length; t++) {
    tally.expected += Math.min(1, Math.abs(unrounded(logits[t * stride], input.speed) - unrounded(theirs.logits[t * stride], input.speed)));
  }
  // The reference against itself: ONNX Runtime without graph optimizations.
  const f = feeds(m, input);
  const none = await m.durationsNone.run(Object.fromEntries(m.durationsNone.inputNames.map((n) => [n, f[n]])));
  const noneDurations = none.durations.data as BigInt64Array;
  for (let t = 0; t < ours.length; t++) if (Number(noneDurations[t]) !== theirs.durations[t]) tally.referenceFlips++;
  let differ = 0;
  for (let t = 0; t < ours.length; t++) {
    if (ours[t] !== theirs.durations[t]) {
      differ++;
      flips.push({ model: m.kind, label: input.label, ids: input.ids, stress: input.stress, speed: input.speed, token: t,
        engine: ours[t], onnx: theirs.durations[t], logit: theirs.logits[t * (m.kind === "tiny-voca" ? 2 : 1)] });
    }
  }
  return differ;
}

/** Random inputs: lengths from 1 to `longest`, ids over the whole table (pad and edge ids too). */
function fuzzInputs(m: Model, count: number, seed: number, longest: number): Input[] {
  const n = integers(seed);
  const next = random(seed + 1);
  const speeds = [0.25, 0.5, 0.9, 1, 1.1, 1.5, 2, 4, 0.7777777, 1.0000001, 0.99999994, 3.14159];
  const inputs: Input[] = [];
  for (let i = 0; i < count; i++) {
    const shape = i % 5;
    const length = shape === 0 ? 1 + n(3) : shape === 1 ? longest - n(4) : 1 + n(longest);
    let ids = Array.from({ length }, () => n(m.vocab));
    if (i % 7 === 0) ids = new Array(length).fill(n(m.vocab));           // one token repeated
    if (i % 11 === 0) ids = ids.map((_, j) => [0, m.vocab - 1, 1, 2][j % 4]); // pad and edge ids
    const speed = i % 3 === 0 ? speeds[n(speeds.length)] : Math.fround(0.25 + (next() + 0.5) * 3.75);
    inputs.push({ ids, stress: ids.map(() => n(3)), speed, voice: m.kind === "tiny-voca" ? 1 : 0, seed: i, label: `fuzz ${i}` });
  }
  return inputs;
}

/** Speeds that put a token's frames right at a rounding edge: (exp(x) - 1) / speed = k + 0.5, and
 * float32 neighbours of that speed. */
function edgeSpeeds(logits: Float32Array, stride: number, tokens: number, want: number): number[] {
  const out = new Set<number>();
  const f = new Float32Array(1);
  const u = new Uint32Array(f.buffer);
  for (let t = 0; t < tokens && out.size < want; t++) {
    const x = Math.min(Math.max(logits[t * stride], 0), Math.fround(Math.log1p(400)));
    const frames = Math.expm1(x);
    for (let k = 0; k < 40 && out.size < want; k++) {
      const speed = frames / (k + 0.5);
      if (speed < 0.25 || speed > 4) continue;
      f[0] = speed;
      const base = u[0];
      for (const d of [-2, -1, 0, 1, 2]) {
        u[0] = base + d;
        out.add(f[0]);
      }
    }
  }
  return [...out];
}

// --- Level 2: audio and stages -----------------------------------------------------------------------

const STAGE_NAMES: Record<string, Record<string, string>> = {
  "tiny-voca": { encoder: "/encoder/norm/LayerNormalization_output_0", logits: "/duration/out/Add_output_0",
    prosody: "/prosody_head/Add_output_0", acoustic: "/acoustic_stack/norm/LayerNormalization_output_0",
    harmonic: "/harmonic/Add_output_0", noise_filter: "/noise/Add_output_0", audio: "audio" },
  student: { encoder: "/encoder/norm/LayerNormalization_output_0", logits: "/duration/out/Add_output_0",
    prosody: "/prosody_head/Add_output_0", acoustic: "/acoustic_stack/norm/LayerNormalization_output_0",
    head_out: "/norm_out/LayerNormalization_output_0", spectrum: "/out/Add_output_0", audio: "audio" },
};

interface StageRow { model: string; label: string; tokens: number; frames: number; equalDurations: boolean;
  stages: Record<string, Difference>; baseline: Record<string, Difference>; engineSha: string; onnxSha: string }

async function stageRow(m: Model, input: Input, dumpTo: string): Promise<StageRow | null> {
  const { durations } = await onnxDurations(m, input);
  const total = durations.reduce((a, b) => a + b, 0);
  const hop = m.kind === "tiny-voca" ? 256 : 300;
  const noise = m.kind === "tiny-voca" ? gaussian(total * hop, 7919 * input.seed + 1) : undefined;
  const ours = m.probe.engine.speak(input.ids, { stress: m.kind === "tiny-voca" ? input.stress : undefined, voice: input.voice,
    speed: input.speed, noise: noise ? () => noise : undefined });
  const equalDurations = ours.durations.every((d, i) => d === durations[i]);
  if (!equalDurations) return { model: m.kind, label: input.label, tokens: input.ids.length, frames: total, equalDurations,
    stages: {}, baseline: {}, engineSha: "", onnxSha: "" };
  const stages = readStages(m.probe.raw, m.kind, input.ids.length, total, !!noise, ours.audio);
  if (!stages) throw new Error("the engine's memory layout changed: update test/parity/probe.ts");
  const all = await m.stages.all.run(feeds(m, input, noise));
  const none = await m.stages.disabled.run(feeds(m, input, noise));
  const row: StageRow = { model: m.kind, label: input.label, tokens: input.ids.length, frames: total, equalDurations,
    stages: {}, baseline: {}, engineSha: sha256(ours.audio), onnxSha: sha256(all.audio.data as Float32Array) };
  for (const [stage, name] of Object.entries(STAGE_NAMES[m.kind])) {
    const reference = all[name].data as Float32Array;
    row.stages[stage] = difference(stages[stage], reference);
    row.baseline[stage] = difference(none[name].data as Float32Array, reference);
  }
  if (dumpTo) {
    const base = resolve(dumpTo, `${m.kind}-${input.seed}`);
    await writeFile(`${base}.json`, JSON.stringify({ ...input, kind: m.kind, durations, noise: !!noise }));
    if (noise) await writeFile(`${base}.noise.f32`, noise);
    await writeFile(`${base}.engine.f32`, ours.audio);
    await writeFile(`${base}.ortweb.f32`, all.audio.data as Float32Array);
  }
  return row;
}

// --- Main ----------------------------------------------------------------------------------------------

const report: Record<string, unknown> = { ortWeb: ort.env.versions, fuzzCount };
const flips: Flip[] = [];
const rows: StageRow[] = [];
if (dump) await mkdir(dump, { recursive: true });
const tinyCues = JSON.parse(await readFile(files.tinyCues, "utf8"));
const studentCues = JSON.parse(await readFile(files.studentCues, "utf8"));

for (const kind of ["tiny-voca", "student"] as const) {
  const m = await load(kind);
  const cueInputs: Input[] = kind === "tiny-voca"
    ? tinyCues.flatMap((cue: { sentences: { ids: number[]; stress: number[] }[] }, c: number) =>
      cue.sentences.map((s, j) => ({ ids: s.ids, stress: s.stress, speed: 1, voice: 1, seed: 100 * c + j, label: `cue ${c}.${j}` })))
    : studentCues.map((cue: { input_ids: number[] }, c: number) =>
      ({ ids: cue.input_ids, stress: cue.input_ids.map(() => 0), speed: 1, voice: 0, seed: 100 * c, label: `cue ${c}` }));
  // Level 2 on the cues (speed 1) and on a few speeds.
  for (const input of cueInputs) {
    for (const speed of [1, 0.9, 1.5]) {
      const row = await stageRow(m, { ...input, speed, label: `${input.label} speed ${speed}` }, dump);
      if (row) rows.push(row);
    }
  }
  // Level 1: the cues at many speeds, the rounding edges, and the fuzz.
  let tokens = 0, calls = 0, differ = 0;
  tally.expected = 0;
  tally.referenceFlips = 0;
  const count = async (input: Input) => {
    differ += await durationFlips(m, input, flips);
    tokens += input.ids.length;
    calls++;
  };
  for (const input of cueInputs) {
    for (let s = 0; s <= 60; s++) await count({ ...input, speed: Math.fround(0.25 + s * 0.0625), label: `${input.label} sweep` });
    const { logits } = await onnxDurations(m, input);
    for (const speed of edgeSpeeds(logits, kind === "tiny-voca" ? 2 : 1, input.ids.length, 60)) {
      await count({ ...input, speed, label: `${input.label} edge` });
    }
  }
  for (const input of fuzzInputs(m, fuzzCount, kind === "tiny-voca" ? 3 : 4, 400)) await count(input);
  report[`${kind} durations`] = { calls, tokens, differ, expectedFromGap: tally.expected, ortAllVsNone: tally.referenceFlips };
  console.log(`${kind}: ${calls} calls, ${tokens} tokens, ${differ} durations differ (the logit gap predicts ` +
    `${tally.expected.toFixed(2)}); ORT all vs none: ${tally.referenceFlips} differ`);
}

function summary(list: StageRow[], key: "stages" | "baseline") {
  const by: Record<string, { identical: number; samples: number; maxAbs: number; maxUlp: number; p99Ulp: number; minSnr: number }> = {};
  for (const row of list) {
    for (const [stage, d] of Object.entries(row[key])) {
      const s = (by[`${row.model} ${stage}`] ??= { identical: 0, samples: 0, maxAbs: 0, maxUlp: 0, p99Ulp: 0, minSnr: Infinity });
      s.identical += d.identical;
      s.samples += d.samples;
      s.maxAbs = Math.max(s.maxAbs, d.maxAbs);
      s.maxUlp = Math.max(s.maxUlp, d.maxUlp);
      s.p99Ulp = Math.max(s.p99Ulp, d.p99Ulp);
      s.minSnr = Math.min(s.minSnr, d.snr);
    }
  }
  return by;
}

const equalRows = rows.filter((r) => r.equalDurations);
report.stages = summary(equalRows, "stages");
report.baseline = summary(equalRows, "baseline");
report.callsWithDifferentDurations = rows.filter((r) => !r.equalDurations).map((r) => `${r.model} ${r.label}`);
report.flips = flips;
report.refusals = refusals;
console.log(`${refusals.length} inputs that the engine refuses and ONNX Runtime takes`);
for (const r of refusals.slice(0, 5)) console.log(JSON.stringify(r));
report.rows = rows;
console.log("\nengine vs ORT Web (all optimizations): identical share, max abs, p99 ULP (worst call), lowest SNR");
for (const [stage, s] of Object.entries(report.stages as ReturnType<typeof summary>)) {
  const b = (report.baseline as ReturnType<typeof summary>)[stage];
  console.log(`${stage.padEnd(24)} ${(100 * s.identical / s.samples).toFixed(2).padStart(6)}%  ${s.maxAbs.toExponential(2)}  ` +
    `${String(s.p99Ulp).padStart(10)}  ${s.minSnr.toFixed(1)} dB   | ORT none vs all: ${(100 * b.identical / b.samples).toFixed(2)}%  ` +
    `${b.maxAbs.toExponential(2)}  ${String(b.p99Ulp).padStart(8)}  ${b.minSnr.toFixed(1)} dB`);
}
console.log(`\n${flips.length} duration flips`);
for (const f of flips.slice(0, 20)) console.log(JSON.stringify({ ...f, ids: f.ids.length > 12 ? `${f.ids.length} ids` : f.ids }));
if (outPath) await writeFile(outPath, JSON.stringify(report, null, 1));
