// The calls of the determinism check, the same in Node and in the browser (see parity-chrome.mjs).
// For each model and cue: the SHA-256 of the engine's durations and audio, and of ONNX Runtime Web's.
// tiny-voca gets the same noise in both runtimes (the graph with the noise as an input).

/** Standard normal noise from a seed (as packages/engine/scripts/parity.ts). */
export function gaussian(count, seed) {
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

async function hash(array) {
  const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** models: [{ kind, wasm (Module), weights (ArrayBuffer), onnx (path or bytes), cues }]. Returns
 * { [kind]: [{ cue, engine: {durations, audio}, engineSeed: audio, ort: {durations, audio} }] }. */
export async function runAll(ort, createEngine, models, repeat = 2) {
  const i64 = (xs) => new ort.Tensor("int64", BigInt64Array.from(Array.from(xs), (x) => BigInt(x)), [1, xs.length]);
  const one = (type, x) => new ort.Tensor(type, type === "int64" ? BigInt64Array.of(BigInt(x)) : Float32Array.of(x), [1]);
  const out = {};
  for (const model of models) {
    const engine = await createEngine(model.wasm, model.weights);
    const session = await ort.InferenceSession.create(model.onnx, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    const calls = model.kind === "tiny-voca"
      ? model.cues.flatMap((cue) => cue.sentences.map((s) => ({ ids: s.ids, stress: s.stress })))
      : model.cues.map((cue) => ({ ids: cue.input_ids }));
    const rows = [];
    for (let r = 0; r < repeat; r++) {
      for (const [i, call] of calls.entries()) {
        const voice = model.kind === "tiny-voca" ? 1 : 0;
        const durations = engine.durations(call.ids, { stress: call.stress, voice });
        const total = durations.reduce((a, b) => a + b, 0);
        const noise = model.kind === "tiny-voca" ? gaussian(total * engine.hop, 1 + i) : undefined;
        const ours = engine.speak(call.ids, { stress: call.stress, voice, noise: noise ? () => noise : undefined });
        const seeded = model.kind === "tiny-voca" ? engine.speak(call.ids, { stress: call.stress, voice, seed: i }).audio : ours.audio;
        const feeds = model.kind === "tiny-voca"
          ? { tokens: i64(call.ids), stress: i64(call.stress), voice: one("int64", 1), speed: one("float32", 1),
            pitch_shift: one("float32", 0), pitch_range: one("float32", 1), noise: new ort.Tensor("float32", noise, [1, noise.length]) }
          : { input_ids: i64(call.ids), voice: one("int64", 0), speed: one("float32", 1) };
        let theirs = null;
        try {
          theirs = await session.run(feeds);
        } catch {
          // The noise has the engine's length: if the durations differ, the graph refuses it.
        }
        rows.push({ run: r, call: i, engine: { durations: await hash(ours.durations), audio: await hash(ours.audio) },
          engineSeed: await hash(seeded),
          ort: theirs ? { durations: await hash(theirs.durations.data), audio: await hash(theirs.audio.data) } : null });
      }
    }
    await session.release();
    out[model.kind] = rows;
  }
  return out;
}
