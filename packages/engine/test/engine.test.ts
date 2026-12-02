// Unit tests of the engine: the kernels against plain JavaScript, and whole models with random
// weights (the same output on every run). The check against ONNX Runtime on the real models is
// scripts/compare.ts (it needs the model files, so it does not run in CI).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { createEngine, tensorNames, type Kind } from "../src/engine.ts";

const wasmBytes = await readFile(resolve(import.meta.dirname, "../build/engine.wasm"));

/** A fresh instance of the WebAssembly module, for the kernel tests. */
async function raw() {
  const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { abort: () => { throw new Error("abort"); } } });
  return instance.exports as any;
}

function random(seed: number) {
  let s = seed >>> 0 || 1;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0), s / 4294967296 - 0.5);
}

function floats(w: any, values: ArrayLike<number>): number {
  const at = w.testBuffer(values.length);
  new Float32Array(w.memory.buffer, at, values.length).set(values);
  return at;
}

test("rfft and irfft match the plain DFT", async () => {
  const w = await raw();
  for (const size of [256, 512, 1200]) {
    const next = random(size);
    const x = Float64Array.from({ length: size }, next);
    const plan = w.testPlan(size);
    const work = w.realWork(plan);
    const input = floats(w, x);
    const out = w.testBuffer(size + 2);
    w.rfft(plan, input, out, work);
    const spectrum = new Float32Array(w.memory.buffer, out, size + 2).slice();
    let worst = 0;
    for (let k = 0; k <= size / 2; k++) {
      let re = 0, im = 0;
      for (let n = 0; n < size; n++) {
        re += x[n] * Math.cos((2 * Math.PI * k * n) / size);
        im -= x[n] * Math.sin((2 * Math.PI * k * n) / size);
      }
      worst = Math.max(worst, Math.abs(re - spectrum[2 * k]), Math.abs(im - spectrum[2 * k + 1]));
    }
    assert.ok(worst < 1e-4, `rfft ${size}: error ${worst}`);
    const back = w.testBuffer(size);
    w.irfft(plan, out, back, work);
    const y = new Float32Array(w.memory.buffer, back, size);
    const error = Math.max(...Array.from(y, (v, i) => Math.abs(v - x[i])));
    assert.ok(error < 1e-6, `irfft ${size}: error ${error}`);
  }
});

test("linear matches the plain product, with a bias and an added output", async () => {
  const w = await raw();
  const next = random(7);
  for (const [rows, n, m] of [[7, 5, 13], [4, 192, 8], [9, 3, 1202]]) {
    const x = Float32Array.from({ length: rows * n }, next);
    const wt = Float32Array.from({ length: n * m }, next);
    const b = Float32Array.from({ length: m }, next);
    const y0 = Float32Array.from({ length: rows * m }, next);
    const py = floats(w, y0);
    w.linear(floats(w, x), rows, n, floats(w, wt), floats(w, b), m, py, 1);
    const y = new Float32Array(w.memory.buffer, py, rows * m);
    for (let r = 0; r < rows; r++) {
      for (let j = 0; j < m; j++) {
        let s = y0[r * m + j] + b[j];
        for (let k = 0; k < n; k++) s += x[r * n + k] * wt[k * m + j];
        assert.ok(Math.abs(s - y[r * m + j]) < 1e-5, `linear ${rows}x${n}x${m} at ${r},${j}`);
      }
    }
  }
});

test("gelu is the exact GELU", async () => {
  const w = await raw();
  const erf = (z: number) => {
    // Taylor series: enough for |z| < 4 in float64.
    let sum = 0, term = z;
    for (let n = 0; n < 200; n++) {
      sum += term / (2 * n + 1);
      term *= (-z * z) / (n + 1);
    }
    return (2 / Math.sqrt(Math.PI)) * sum;
  };
  const xs = Float32Array.from({ length: 601 }, (_, i) => -5 + i / 60);
  const at = floats(w, xs);
  w.gelu(at, xs.length);
  const ys = new Float32Array(w.memory.buffer, at, xs.length);
  xs.forEach((x, i) => {
    const exact = 0.5 * x * (1 + erf(x / Math.SQRT2));
    assert.ok(Math.abs(ys[i] - exact) < 1e-6 * Math.max(1, Math.abs(x)), `gelu(${x}) = ${ys[i]}, not ${exact}`);
  });
});

/** The shape of a tensor of a weight file, from its name. */
function shape(name: string, kind: Kind, vocab: number): number[] {
  const C = 192;
  const rules: [RegExp, number[]][] = [
    [/^model\.tokens\.weight$/, [vocab, C]], [/^model\.stress\.weight$/, [3, C]], [/voices\.weight$/, [2, C]],
    [/qkv\.weight$/, [C, 3 * C]], [/qkv\.bias$/, [3 * C]], [/attention\.out\.weight$/, [C, C]],
    [/head\.blocks\.\d+\.depthwise\.weight$/, [7, 256]], [/head\.blocks\.\d+\.expand\.weight$/, [256, 768]],
    [/head\.blocks\.\d+\.expand\.bias$/, [768]], [/head\.blocks\.\d+\.project\.weight$/, [768, 256]],
    [/^model\.head\.(blocks\.\d+\.\w+|norm_in|norm_out|embed)\.?(bias|weight)?$/, [256]],
    [/head\.blocks\.\d+\.gamma$/, [256]], [/head\.out\.weight$/, [256, 1202]], [/head\.out\.bias$/, [1202]],
    [/depthwise\.weight$/, [7, C]], [/expand\.weight$/, [C, 640]], [/expand\.bias$/, [640]], [/project\.weight$/, [640, C]],
    [/duration\.conv1\.weight$/, [3, C, 128]], [/duration\.conv2\.weight$/, [3, 128, 128]],
    [/duration\.(conv\d|norm\d)\.(bias|weight)$/, [128]], [/duration\.out\.weight$/, [128, kind === "tiny-voca" ? 2 : 1]],
    [/duration\.out\.bias$/, [kind === "tiny-voca" ? 2 : 1]], [/frame_position\.weight$/, [3, C]],
    [/prosody_head\.weight$/, [C, 3]], [/prosody_head\.bias$/, [3]], [/prosody_projection\.weight$/, [3, C]],
    [/harmonic\.weight$/, [C, 98]], [/harmonic\.bias$/, [98]], [/vocoder\.noise\.weight$/, [C, 36]],
    [/vocoder\.noise\.bias$/, [36]], [/_tokens$/, [vocab]], [/./, [C]],
  ];
  if (name === "model.head.embed.weight") return [7, C + 3, 256];
  return rules.find(([pattern]) => pattern.test(name))![1];
}

/** A weight file with random weights. */
function randomWeights(kind: Kind, vocab: number): ArrayBuffer {
  const next = random(kind === "tiny-voca" ? 1 : 2);
  const tensors = tensorNames(kind).map((name) => [name, shape(name, kind, vocab)] as [string, number[]]);
  const header = new TextEncoder().encode(JSON.stringify({ kind, dtype: "f32",
    config: { vocab, voices: 2, channels: 192, ...(kind === "student" ? { head_blocks: 8 } : {}) }, tensors }));
  const start = Math.ceil((8 + header.length) / 16) * 16;
  const sizes = tensors.map(([, s]) => s.reduce((a, b) => a * b, 1));
  const total = start + sizes.reduce((a, n) => a + Math.ceil(n / 4) * 16, 0);
  const file = new ArrayBuffer(total);
  new Uint8Array(file).set(new TextEncoder().encode("AVW1"));
  new DataView(file).setUint32(4, header.length, true);
  new Uint8Array(file).set(header, 8);
  let at = start;
  tensors.forEach(([name], i) => {
    const data = new Float32Array(file, at, sizes[i]);
    const gain = name.endsWith("norm1.weight") || name.endsWith("norm2.weight") || /norm(_in|_out)?\.weight$/.test(name) ? 0 : 0.2;
    for (let j = 0; j < sizes[i]; j++) data[j] = name.endsWith("_tokens") ? j % 2 : gain ? gain * next() : 1;
    at += Math.ceil(sizes[i] / 4) * 16;
  });
  return file;
}

for (const kind of ["tiny-voca", "student"] as Kind[]) {
  test(`${kind} with random weights gives the same audio on every run`, async () => {
    const vocab = kind === "tiny-voca" ? 76 : 178;
    const engine = await createEngine(wasmBytes, randomWeights(kind, vocab));
    const ids = [1, 20, 31, 44, 52, 60, 3, 18, 2].map((id) => id % vocab);
    const stress = ids.map((_, i) => i % 3);
    const durations = ids.map((_, i) => 1 + (i % 5));
    const a = engine.speak(ids, { stress, durations });
    const b = engine.speak(ids, { stress, durations });
    assert.equal(a.audio.length, durations.reduce((x, y) => x + y, 0) * engine.hop);
    assert.deepEqual(Array.from(a.durations), durations);
    assert.ok(a.audio.every(Number.isFinite), "finite audio");
    assert.ok(a.audio.some((x) => x !== 0), "some sound");
    assert.deepEqual(a.audio, b.audio);
    const predicted = engine.durations(ids, { stress });
    assert.equal(predicted.length, ids.length);
    assert.deepEqual(engine.durations(ids, { stress }), predicted);
  });
}
