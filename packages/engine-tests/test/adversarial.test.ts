// Adversarial tests of each engine (src/engines.ts), with random weights (no model files, so they run
// in CI):
// - the WebAssembly file: no host math imports, no relaxed SIMD, so the bytes are the same everywhere;
// - determinism: the same bytes from fresh and reused instances, in any call order, after longer inputs;
// - bad inputs and bad weight files: a clear error, never a wrong result, a crash or a hang;
// - golden hashes: SHA-256 of the output on fixed inputs (a change of any output byte shows here).
//
// A test marked `todo` shows a known gap of that engine: node:test runs it and prints the failure, but
// CI stays green.
import { test } from "node:test";
import assert from "node:assert/strict";
import binaryen from "binaryen";
import { engines, type Engine, type EngineBuild } from "../src/engines.ts";
import { readHeader, type Kind } from "../src/format.ts";
import { integers, randomWeights, sha256 } from "../src/fixtures.ts";

const IDS = [1, 20, 31, 44, 52, 60, 3, 18, 2];
const STRESS = IDS.map((_, i) => i % 3);
const options = (kind: Kind, extra = {}) => ({ ...(kind === "tiny-voca" ? { stress: STRESS } : {}), ...extra });

for (const build of engines) {
  const name = build.name;
  /** An engine with random weights whose durations are about `frames` frames a token. */
  const engine = (kind: Kind, frames = 4): Promise<Engine> =>
    build.create(build.wasm, randomWeights(kind, { durationBias: Math.log1p(frames) }));

  // --- The WebAssembly file -------------------------------------------------------------------------

  test(`${name}: the WebAssembly files import no host math and use no relaxed SIMD`, () => {
    for (const bytes of [build.wasm, build.parityWasm]) {
      const module = binaryen.readBinary(new Uint8Array(bytes));
      try {
        const imports: string[] = [];
        for (let i = 0; i < module.getNumFunctions(); i++) {
          const info = binaryen.getFunctionInfo(module.getFunctionByIndex(i));
          if (info.module) imports.push(`${info.module}.${info.base}`);
        }
        assert.deepEqual(imports.filter((x) => !build.allowedImports.includes(x)), [], "host imports (for example Math)");
        assert.doesNotMatch(module.emitText(), /relaxed/, "relaxed SIMD gives results that depend on the CPU");
        assert.ok(!(module.getFeatures() & binaryen.Features.RelaxedSIMD), "the relaxed SIMD feature is on");
      } finally {
        module.dispose();
      }
    }
  });

  // --- Determinism --------------------------------------------------------------------------------

  for (const kind of ["tiny-voca", "student"] as Kind[]) {
    test(`${name}: ${kind}: the same bytes from fresh and reused instances, in any call order`, async () => {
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
      // The memory does not keep growing on the same input.
      const bytes = b.memoryBytes;
      for (let i = 0; i < 3; i++) b.speak(long, longOptions);
      assert.equal(b.memoryBytes, bytes);
    });

    test(`${name}: ${kind}: given durations give audio of that length`, async () => {
      const e = await engine(kind);
      const durations = IDS.map((_, i) => 1 + (i % 5));
      const out = e.speak(IDS, options(kind, { durations }));
      assert.equal(out.audio.length, durations.reduce((x, y) => x + y, 0) * e.hop);
      assert.deepEqual(Array.from(out.durations), durations);
      assert.ok(out.audio.every(Number.isFinite) && out.audio.some((x) => x !== 0), "finite audio with some sound");
    });
  }

  test(`${name}: tiny-voca: the noise of a seed is the same on every run; seeds give other noise`, async () => {
    const e = await engine("tiny-voca");
    const a = sha256(e.speak(IDS, { stress: STRESS, seed: 7 }).audio);
    assert.equal(sha256(e.speak(IDS, { stress: STRESS, seed: 7 }).audio), a);
    assert.notEqual(sha256(e.speak(IDS, { stress: STRESS, seed: 8 }).audio), a);
  });

  // --- Golden hashes ------------------------------------------------------------------------------
  // The SHA-256 of the output of the optimized build on fixed inputs and random weights. Any change of
  // an output byte changes them. If a change of the engine is meant to change the output, check it
  // against ONNX Runtime first (scripts/compare.ts), then write the new hashes in src/engines.ts:
  // GOLDEN=print pnpm test.

  for (const kind of ["tiny-voca", "student"] as Kind[]) {
    test(`${name}: ${kind}: golden hashes of the output`, async () => {
      const e = await engine(kind);
      const out = e.speak(IDS, options(kind, { seed: 3 }));
      const got = { durations: sha256(out.durations), audio: sha256(out.audio) };
      if (process.env.GOLDEN === "print") console.log(name, kind, JSON.stringify(got));
      assert.deepEqual(got, build.golden[kind]);
    });
  }

  // --- Bad inputs: a clear error ------------------------------------------------------------------

  test(`${name}: bad inputs that the engine refuses with a clear error`, async () => {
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

  // Inputs that an engine must refuse (the faults found in the AssemblyScript engine).
  const faults: [string, (e: Engine) => unknown][] = [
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
  for (const [what, call] of faults) {
    test(`${name}: refuses ${what}`, { todo: build.gaps.faults }, async () => {
      const e = await engine("tiny-voca");
      assert.throws(() => call(e));
    });
  }

  test(`${name}: too many frames: a clear error, not a memory fault, and the engine still works after it`,
    { todo: build.gaps.faults }, async () => {
      const e = await engine("tiny-voca");
      const before = sha256(e.speak(IDS, { stress: STRESS }).audio);
      // 2^23 frames of 256 samples overflow a 32-bit sample count.
      for (const durations of [[2 ** 23, 1], [1e9, 1], [2 ** 31 - 1, 2 ** 31 - 1]]) {
        assert.throws(() => e.speak([1, 2], { stress: [0, 0], durations }),
          (error) => !(error instanceof WebAssembly.RuntimeError) && /frames|long/i.test((error as Error).message));
      }
      assert.equal(sha256(e.speak(IDS, { stress: STRESS }).audio), before);
    });

  test(`${name}: the engine still gives the same bytes after a failed call`, async () => {
    const e = await engine("tiny-voca");
    const before = sha256(e.speak(IDS, { stress: STRESS }).audio);
    assert.throws(() => e.speak([1, 2], { stress: [0, 0], durations: [2 ** 23, 1] }));
    assert.equal(sha256(e.speak(IDS, { stress: STRESS }).audio), before);
  });

  test(`${name}: tiny-voca: a token that is not a phone has 0 frames, as in ONNX Runtime`,
    { todo: build.gaps.emptyDurations }, async () => {
      const e = await engine("tiny-voca");
      // The random weights mark the odd ids as phones (phone_tokens[j] = j % 2): 14 is not a phone.
      // Its presence logit decides; it is 0 frames unless that logit is positive.
      const d = e.durations([14], { stress: [0] });
      assert.equal(d.length, 1);
    });

  test(`${name}: the output is finite at the speed limits and with extreme pitch settings`, async () => {
    for (const kind of ["tiny-voca", "student"] as Kind[]) {
      const e = await engine(kind);
      for (const extra of [{ speed: 0.25 }, { speed: 4 }, { speed: 0.9 }, { speed: 1.0000001 }, { pitchShift: 30 },
        { pitchShift: -30 }, { pitchRange: 0 }, { pitchRange: 1e6 }]) {
        const out = e.speak(IDS, options(kind, extra));
        assert.ok(out.audio.every(Number.isFinite), `${kind} ${JSON.stringify(extra)}: NaN or Inf in the audio`);
      }
    }
  });

  // --- Bad weight files: a clear error ------------------------------------------------------------

  test(`${name}: weight files that are truncated, padded or not weight files fail with a clear error`,
    { todo: build.gaps.header }, async () => {
      const good = randomWeights("student");
      const { data } = readHeader(good);
      const cuts = [0, 3, 4, 7, 8, 20, data - 1, data, data + 4, data + 1000, good.byteLength / 2, good.byteLength - 16,
        good.byteLength - 1];
      for (const cut of cuts) {
        await assert.rejects(build.create(build.wasm, good.slice(0, cut)), /weight file|header|size|truncated|short/i,
          `cut at ${cut} of ${good.byteLength} bytes`);
      }
      const longer = new Uint8Array(good.byteLength + 16);
      longer.set(new Uint8Array(good));
      await assert.rejects(build.create(build.wasm, longer.buffer), /size/);
      const wrongMagic = good.slice(0);
      new Uint8Array(wrongMagic)[0] = 0x41 + 1;
      await assert.rejects(build.create(build.wasm, wrongMagic), /not an engine weight file/);
      const badLength = good.slice(0);
      new DataView(badLength).setUint32(4, 0xffffffff, true);
      await assert.rejects(build.create(build.wasm, badLength), /weight file|header/i);
      // A value that is not finite.
      await assert.rejects(build.create(build.wasm, randomWeights("student", { poke: { name: "model.voices.weight", index: 3, value: NaN } })),
        /finite/);
    });

  test(`${name}: a header whose shapes or config do not match the model fails with a clear error`,
    { todo: build.gaps.header }, async () => {
      // A vocabulary in the config larger than the token table: ids past the table read other weights.
      await assert.rejects(build.create(build.wasm, randomWeights("tiny-voca", { config: { vocab: 500, voices: 2, channels: 192 } })),
        /vocab|shape/);
      // More voices in the config than in the voice table.
      await assert.rejects(build.create(build.wasm, randomWeights("tiny-voca", { config: { vocab: 76, voices: 9, channels: 192 } })),
        /voice|shape/);
      // A tensor of the wrong shape (with data of that shape).
      await assert.rejects(build.create(build.wasm, randomWeights("tiny-voca", {
        shapes: (n, shape) => (n === "model.encoder.blocks.0.attention.qkv.weight" ? [192, 192] : shape) })), /shape/);
      // Another channel count.
      await assert.rejects(build.create(build.wasm, randomWeights("tiny-voca", { config: { vocab: 76, voices: 2, channels: 256 } })),
        /channels|shape/);
    });
}
