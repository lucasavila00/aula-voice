// Adversarial tests of the engine, with random weights (no model files, so they run in CI):
// - the WebAssembly file: no imports (no host Math), no relaxed SIMD, so the bytes are the same everywhere;
// - determinism: the same bytes from fresh and reused instances, in any call order, after longer inputs;
// - bad inputs and bad weight files: a clear error, never a wrong result, a crash or a hang;
// - golden hashes: SHA-256 of the output on fixed inputs (a change of any output byte shows here).
//
// A test marked `todo` shows a known fault of the engine: node:test runs it and prints the failure, but
// CI stays green. Remove `todo` when the engine is fixed.
import { test } from "node:test";
import assert from "node:assert/strict";
import binaryen from "binaryen";
import { createEngine, readHeader, type Engine, type Kind } from "../src/engine.ts";
import { integers, randomWeights, sha256, wasmBytes } from "./parity/fixtures.ts";

const IDS = [1, 20, 31, 44, 52, 60, 3, 18, 2];
const STRESS = IDS.map((_, i) => i % 3);
const options = (kind: Kind, extra = {}) => ({ ...(kind === "tiny-voca" ? { stress: STRESS } : {}), ...extra });

/** An engine with random weights whose durations are about `frames` frames a token. */
function engine(kind: Kind, frames = 4): Promise<Engine> {
  return createEngine(wasmBytes, randomWeights(kind, { durationBias: Math.log1p(frames) }));
}

// --- The WebAssembly file ---------------------------------------------------------------------------

test("engine.wasm imports nothing from the host and uses no relaxed SIMD", () => {
  const module = binaryen.readBinary(new Uint8Array(wasmBytes));
  try {
    const imports: string[] = [];
    for (let i = 0; i < module.getNumFunctions(); i++) {
      const info = binaryen.getFunctionInfo(module.getFunctionByIndex(i));
      if (info.module) imports.push(`${info.module}.${info.base}`);
    }
    // The only allowed import is AssemblyScript's abort (it holds no math).
    assert.deepEqual(imports.filter((name) => name !== "env.abort"), [], "host imports (for example Math)");
    const text = module.emitText();
    assert.doesNotMatch(text, /relaxed/, "relaxed SIMD gives results that depend on the CPU");
    assert.ok(!(module.getFeatures() & binaryen.Features.RelaxedSIMD), "the relaxed SIMD feature is on");
  } finally {
    module.dispose();
  }
});

// --- Determinism ----------------------------------------------------------------------------------

for (const kind of ["tiny-voca", "student"] as Kind[]) {
  test(`${kind}: the same bytes from fresh and reused instances, in any call order`, async () => {
    const a = await engine(kind);
    const short = a.speak(IDS, options(kind));
    const next = integers(11);
    const long = Array.from({ length: 160 }, () => 1 + next(60));
    const longStress = long.map(() => next(3));
    const longOptions = kind === "tiny-voca" ? { stress: longStress } : {};
    const first = a.speak(long, longOptions);
    // The work area is now sized for the long input: the short one must not see its old values.
    const again = a.speak(IDS, options(kind));
    assert.equal(sha256(again.audio), sha256(short.audio), "the short input after a long one");
    assert.deepEqual(again.durations, short.durations);
    const b = await engine(kind);
    assert.equal(sha256(b.speak(long, longOptions).audio), sha256(first.audio), "a fresh instance");
    assert.equal(sha256(b.speak(IDS, options(kind)).audio), sha256(short.audio), "a fresh instance, after");
    // `durations` alone, then `speak`, give the same durations.
    assert.deepEqual(b.durations(IDS, options(kind)), short.durations);
    // The engine's own memory does not keep growing on the same input.
    const bytes = b.memoryBytes;
    for (let i = 0; i < 3; i++) b.speak(long, longOptions);
    assert.equal(b.memoryBytes, bytes);
  });
}

test("tiny-voca: the noise of a seed is the same on every run; seeds give other noise", async () => {
  const e = await engine("tiny-voca");
  const a = sha256(e.speak(IDS, { stress: STRESS, seed: 7 }).audio);
  assert.equal(sha256(e.speak(IDS, { stress: STRESS, seed: 7 }).audio), a);
  assert.notEqual(sha256(e.speak(IDS, { stress: STRESS, seed: 8 }).audio), a);
});

// --- Golden hashes --------------------------------------------------------------------------------
// The SHA-256 of the output of the build on fixed inputs and random weights. Any change of an output
// byte changes them. If a change of the engine is meant to change the output, check it against ONNX
// Runtime first (scripts/parity.ts), then write the new hashes: GOLDEN=print pnpm test.

const GOLDEN: Record<string, { durations: string; audio: string }> = {
  "tiny-voca": { durations: "d48f88fde4d1b683144c84006a932c3ef82498c198168e3aa9d47d5fa98d1125",
    audio: "b8488de4c29c8ed4ea2bbc494ed85edc4c70a6e3d14a36f3d1d22188113b6ebe" },
  student: { durations: "36adfec4f5d3dc52f8356928c2d2aa60d5043f79a92c86199853dfd0ba8684ed",
    audio: "03dd7f383482b8429e0518f961c9fe6f090b0d8a0edb31a0a13d540e3ab0ed4f" },
};

for (const kind of ["tiny-voca", "student"] as Kind[]) {
  test(`${kind}: golden hashes of the output`, async () => {
    const e = await engine(kind);
    const out = e.speak(IDS, options(kind, { seed: 3 }));
    const got = { durations: sha256(out.durations), audio: sha256(out.audio) };
    if (process.env.GOLDEN === "print") console.log(kind, JSON.stringify(got));
    assert.deepEqual(got, GOLDEN[kind]);
  });
}

// --- Bad inputs: a clear error ----------------------------------------------------------------------

test("bad inputs that the engine refuses with a clear error", async () => {
  const e = await engine("tiny-voca");
  const s = await engine("student");
  const refuse = (call: () => unknown, pattern: RegExp) => assert.throws(call, pattern);
  refuse(() => e.speak([], { stress: [] }), /no tokens/);
  refuse(() => e.speak([1, 76], { stress: [0, 0] }), /out of range/);
  refuse(() => e.speak([1, -1], { stress: [0, 0] }), /out of range/);
  refuse(() => e.speak([1, NaN], { stress: [0, 0] }), /out of range/);
  refuse(() => e.speak([1, 2], { stress: [0, 3] }), /stress/);
  refuse(() => e.speak([1, 2], {}), /stress/);
  refuse(() => e.speak([1, 2], { stress: [0, 0], voice: 2 }), /voice/);
  refuse(() => s.speak([1, 178], {}), /out of range/);
  for (const speed of [NaN, 0, -1, 0.2, 4.5, Infinity]) refuse(() => e.speak([1, 2], { stress: [0, 0], speed }), /speed/);
  refuse(() => e.speak([1, 2], { stress: [0, 0], durations: [1] }), /duration/);
  refuse(() => e.speak([1, 2], { stress: [0, 0], durations: [0, 0] }), /no frames/);
  refuse(() => e.speak([1, 2], { stress: [0, 0], noise: () => new Float32Array(3) }), /noise/);
});

// Known faults: inputs that the engine takes without an error but should refuse.
const faults: [string, (e: Engine, s: Engine) => unknown][] = [
  ["a token id that is not an integer (1.5 is read as 1)", (e) => e.speak([1, 1.5, 2], { stress: [0, 0, 0] })],
  ["a token id that is a string", (e) => e.speak(["1", "2"] as unknown as number[], { stress: [0, 0] })],
  ["a stress that is not an integer (1.5 is read as 1)", (e) => e.speak([1, 2], { stress: [0, 1.5] })],
  ["fewer stress values than tokens (the rest are read as 0)", (e) => e.speak([1, 2, 3], { stress: [0] })],
  ["a voice that is not an integer (0.5 is read as 0)", (e) => e.speak([1, 2], { stress: [0, 0], voice: 0.5 })],
  ["a negative given duration (it writes past the frame table)", (e) => e.speak([1, 2, 3], { stress: [0, 0, 0], durations: [-1, 3, 1] })],
  ["a given duration that is not an integer (2.7 is read as 2)", (e) => e.speak([1, 2], { stress: [0, 0], durations: [2.7, 3] })],
  ["a NaN given duration (read as 0)", (e) => e.speak([1, 2], { stress: [0, 0], durations: [NaN, 3] })],
  ["a NaN pitch shift (all the audio is NaN)", (e) => e.speak([1, 2], { stress: [0, 0], pitchShift: NaN, durations: [2, 2] })],
  ["an infinite pitch range", (e) => e.speak([1, 2], { stress: [0, 0], pitchRange: Infinity, durations: [2, 2] })],
];
for (const [name, call] of faults) {
  test(`refuses ${name}`, { todo: "the engine takes this input without an error" }, async () => {
    const e = await engine("tiny-voca");
    const s = await engine("student");
    assert.throws(() => call(e, s));
  });
}

test("too many frames: a clear error, not a memory fault, and the engine still works after it",
  { todo: "the engine traps with 'memory access out of bounds'" }, async () => {
    const e = await engine("tiny-voca");
    const before = sha256(e.speak(IDS, { stress: STRESS }).audio);
    // 2^23 frames of 256 samples overflow a 32-bit sample count.
    assert.throws(() => e.speak([1, 2], { stress: [0, 0], durations: [2 ** 23, 1] }),
      (error) => !(error instanceof WebAssembly.RuntimeError) && /frames|long/i.test((error as Error).message));
    assert.equal(sha256(e.speak(IDS, { stress: STRESS }).audio), before);
  });

test("the engine still gives the same bytes after a failed call", async () => {
  const e = await engine("tiny-voca");
  const before = sha256(e.speak(IDS, { stress: STRESS }).audio);
  assert.throws(() => e.speak([1, 2], { stress: [0, 0], durations: [2 ** 23, 1] }));
  assert.equal(sha256(e.speak(IDS, { stress: STRESS }).audio), before);
});

test("the output is finite at the speed limits and with extreme pitch settings", async () => {
  for (const kind of ["tiny-voca", "student"] as Kind[]) {
    const e = await engine(kind);
    for (const extra of [{ speed: 0.25 }, { speed: 4 }, { speed: 0.9 }, { speed: 1.0000001 }, { pitchShift: 30 },
      { pitchShift: -30 }, { pitchRange: 0 }, { pitchRange: 1e6 }]) {
      const out = e.speak(IDS, options(kind, extra));
      assert.ok(out.audio.every(Number.isFinite), `${kind} ${JSON.stringify(extra)}: NaN or Inf in the audio`);
    }
  }
});

// --- Bad weight files: a clear error ----------------------------------------------------------------

test("weight files that are truncated, padded or not weight files fail with a clear error", {
  todo: "they fail, but most with a RangeError or a SyntaxError of the JavaScript runtime that does not say what is wrong",
}, async () => {
  const good = randomWeights("student");
  const { data } = readHeader(good);
  const cuts = [0, 3, 4, 7, 8, 20, data - 1, data, data + 4, data + 1000, good.byteLength / 2, good.byteLength - 16,
    good.byteLength - 1];
  for (const cut of cuts) {
    await assert.rejects(createEngine(wasmBytes, good.slice(0, cut)), /weight file|header|size|truncated|short/i,
      `cut at ${cut} of ${good.byteLength} bytes`);
  }
  const longer = new Uint8Array(good.byteLength + 16);
  longer.set(new Uint8Array(good));
  await assert.rejects(createEngine(wasmBytes, longer.buffer), /size/);
  const wrongMagic = good.slice(0);
  new Uint8Array(wrongMagic)[0] = 0x41 + 1;
  await assert.rejects(createEngine(wasmBytes, wrongMagic), /not an engine weight file/);
  const badLength = good.slice(0);
  new DataView(badLength).setUint32(4, 0xffffffff, true);
  await assert.rejects(createEngine(wasmBytes, badLength), /weight file|header/i);
});

test("a header whose shapes or config do not match the model fails with a clear error",
  { todo: "the engine does not check the shapes and the config: it reads past the tensors" }, async () => {
    // A vocabulary in the config larger than the token table: ids past the table read other weights.
    await assert.rejects(createEngine(wasmBytes, randomWeights("tiny-voca", { config: { vocab: 500, voices: 2, channels: 192 } })),
      /vocab|shape/);
    // More voices in the config than in the voice table.
    await assert.rejects(createEngine(wasmBytes, randomWeights("tiny-voca", { config: { vocab: 76, voices: 9, channels: 192 } })),
      /voice|shape/);
    // A tensor of the wrong shape (with data of that shape).
    await assert.rejects(createEngine(wasmBytes, randomWeights("tiny-voca", {
      shapes: (name, shape) => (name === "model.encoder.blocks.0.qkv.weight" ? [192, 192] : shape) })), /shape/);
    // Another channel count.
    await assert.rejects(createEngine(wasmBytes, randomWeights("tiny-voca", { config: { vocab: 76, voices: 2, channels: 256 } })),
      /channels|shape/);
  });
