// A quick speed check in Node (one thread): each engine of src/engines.ts on the cues, as x real time.
// The browser check is bench/engine.mjs.
//
//   node packages/engine-tests/scripts/speed.ts <weights.avw> <cues.json> [repeats]
import { readFile } from "node:fs/promises";
import { engines } from "../src/engines.ts";

const [weightsPath, cuesPath, repeatsArg] = process.argv.slice(2);
const repeats = Number(repeatsArg ?? 3);
const bytes = await readFile(weightsPath);
const weights = () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
const cues = JSON.parse(await readFile(cuesPath, "utf8"));
const calls: [number[], { stress?: number[] }][] = cues[0].sentences
  ? cues.flatMap((c: any) => c.sentences.map((s: any) => [s.ids, { stress: s.stress }]))
  : cues.map((c: any) => [c.input_ids, {}]);

for (const build of engines) {
  for (const [label, wasm] of [["optimized", build.wasm], ["parity", build.parityWasm]] as const) {
    const engine = await build.create(wasm, weights());
    for (const [ids, o] of calls) engine.speak(ids, o);     // warm up
    let best = Infinity, seconds = 0;
    for (let r = 0; r < repeats; r++) {
      const start = performance.now();
      let samples = 0;
      for (const [ids, o] of calls) samples += engine.speak(ids, o).audio.length;
      best = Math.min(best, (performance.now() - start) / 1000);
      seconds = samples / engine.sampleRate;
    }
    console.log(`${build.name} ${label}: ${(seconds / best).toFixed(1)}x real time (${seconds.toFixed(1)} s of audio in ${best.toFixed(2)} s)`);
  }
}
