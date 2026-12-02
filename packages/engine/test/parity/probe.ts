// Reads the engine's values at each stage of a model call from its WebAssembly memory, for the
// comparison with ONNX Runtime stage by stage. The engine keeps no stage pointers, but its memory is a
// bump allocator: `layout` follows the same allocations as assembly/index.ts in the same order. If the
// engine changes its allocations, `check` finds that the computed durations and audio are not where the
// engine has them, and the stages are not used.
import { createEngine, type Engine } from "../../src/engine.ts";

export interface Exports {
  memory: WebAssembly.Memory;
  begin(count: number): number;
  durationsPointer(): number;
}

/** An engine and its raw WebAssembly exports. */
export async function probedEngine(wasm: BufferSource, weights: ArrayBuffer): Promise<{ engine: Engine; raw: Exports }> {
  const instantiate = WebAssembly.instantiate;
  let raw: Exports | null = null;
  // @ts-expect-error: a wrapper of the same function, to keep the instance's exports.
  WebAssembly.instantiate = async (...args: Parameters<typeof instantiate>) => {
    const result = await (instantiate as (...a: unknown[]) => Promise<unknown>)(...args);
    raw = ((result as WebAssembly.Instance).exports ?? (result as WebAssembly.WebAssemblyInstantiatedSource).instance.exports) as unknown as Exports;
    return result;
  };
  try {
    const engine = await createEngine(wasm, weights);
    return { engine, raw: raw! };
  } finally {
    WebAssembly.instantiate = instantiate;
  }
}

const C = 192;

/** The pointers of the engine's stages for the last call of `speak` (floats, unless said). */
export function layout(kind: "tiny-voca" | "student", base: number, count: number, total: number, noiseGiven: boolean) {
  let top = base;
  const take = (floats: number) => {
    const at = top;
    top = (top + floats * 4 + 15) & ~15;
    return at;
  };
  const stack = (rows: number) => {
    const padded = (rows + 3) & ~3;
    take(2 * rows * 24);
    take(rows * C);
    take(rows * 3 * C);
    take(rows * 640);
    take(2 * rows * 48 + 2 * 48 * padded + 64 * padded);
  };
  const p: Record<string, [number, number]> = {};   // name: [pointer, floats]
  take(3 * count);
  take(count * C);
  p.encoder = [take(count * C), count * C];
  stack(count);
  const outputs = kind === "tiny-voca" ? 2 : 1;
  p.logits = [take(count * outputs), count * outputs];
  take(count * 128);
  take(count * 128);
  p.durations = [take(count), count];
  if (noiseGiven) take(total * 256);
  take(total);                       // owners
  take(total * 4);                   // features
  take(total * C);                   // expanded frames (changed in place by the stack)
  p.prosody = [take(total * 3), total * 3];
  take(total * C);                   // prosody hidden (changed in place by the acoustic stack)
  stack(total);
  take(total);                       // voiced
  p.condition = [take(total * 3), total * 3];
  take(total);                       // pitch
  p.acoustic = [take(total * C), total * C];
  stack(total);
  if (kind === "tiny-voca") {
    take(total);                     // f0
    if (!noiseGiven) take(total * 256);
    p.harmonic = [take(total * 98), total * 98];
    p.noise_filter = [take(total * 36), total * 36];
    take(total * 256);               // the pulse train
    take(256);
    take(256);
    p.audio = [take(total * 256), total * 256];
  } else {
    take(total * (C + 3));
    p.head_out = [take(total * 256), total * 256];   // the head's x, after norm_out (in place)
    take(total * 256);
    take(total * 768);
    take(total * 256);
    p.spectrum = [take(total * 1202), total * 1202];
    take(2400);
    take(1202);
    take(1200);
    take((total + 3) * 300);
    take((total + 3) * 300);
    p.audio = [take(total * 300), total * 300];
  }
  return p;
}

/** The engine's stages after its last `speak` call, or null if the layout does not match. */
export function readStages(raw: Exports, kind: "tiny-voca" | "student", count: number, total: number, noiseGiven: boolean,
  audio: Float32Array): Record<string, Float32Array> | null {
  const base = raw.begin(1);          // the start of the work area (begin only moves the top back)
  const p = layout(kind, base, count, total, noiseGiven);
  if (p.durations[0] !== raw.durationsPointer()) return null;
  const read = ([at, n]: [number, number]) => new Float32Array(raw.memory.buffer, at, n).slice();
  const stages: Record<string, Float32Array> = {};
  for (const [name, place] of Object.entries(p)) if (name !== "durations") stages[name] = read(place);
  const same = stages.audio.length === audio.length && stages.audio.every((v, i) => Object.is(v, audio[i]));
  return same ? stages : null;
}
