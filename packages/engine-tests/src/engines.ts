// The engines under test. Each has the same API (createEngine, speak, durations), two WebAssembly
// builds (optimized and parity), and its own known gaps. The tests run on each engine of ENGINES
// (a comma list of names; default: every engine that is built).
//
// To add an engine, add an entry here. To remove one, remove its entry.
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import type { Kind } from "./format.ts";

export interface SpeakOptions {
  stress?: ArrayLike<number>;
  voice?: number;
  speed?: number;
  pitchShift?: number;
  pitchRange?: number;
  noise?: (frames: number) => Float32Array;
  seed?: number;
  durations?: ArrayLike<number>;
}

/** The common API of the engines. */
export interface Engine {
  readonly kind: Kind;
  readonly hop: number;
  readonly sampleRate: number;
  readonly memoryBytes: number;
  speak(ids: ArrayLike<number>, options?: SpeakOptions): { audio: Float32Array; durations: Int32Array };
  durations(ids: ArrayLike<number>, options?: SpeakOptions): Int32Array;
  /** The encoder output and the duration logits (engines that can give them). */
  encode?(ids: ArrayLike<number>, options?: SpeakOptions): { encoder: Float32Array; logits: Float32Array };
}

export interface EngineBuild {
  name: string;
  create(wasm: BufferSource, weights: ArrayBuffer): Promise<Engine>;
  /** The optimized build. */
  wasm: Uint8Array;
  /** The parity build. */
  parityWasm: Uint8Array;
  /** Host imports that the WebAssembly file may have (no math). */
  allowedImports: string[];
  /** Known gaps: the tests of these show as `todo`. */
  gaps: {
    /** Inputs that it takes but should refuse (non-integer ids, negative durations, ...). */
    faults?: string;
    /** Weight files that it takes but should refuse (a header that does not match the tensors). */
    header?: string;
    /** Its parity build does not follow ONNX Runtime's order of operations. */
    parity?: string;
    /** tiny-voca's [14] (a token that is not a phone): durations() fails, where ONNX Runtime gives [0]. */
    emptyDurations?: string;
  };
  /** SHA-256 of its output on fixed inputs (test/adversarial.test.ts). */
  golden: Record<Kind, { durations: string; audio: string }>;
}

const file = (specifier: string) => fileURLToPath(import.meta.resolve(specifier));

const candidates: { name: string; module: string; wasm: string; parity: string; rest: Omit<EngineBuild, "name" | "create" | "wasm" | "parityWasm"> }[] = [
  {
    name: "rust",
    module: "@aula-voice/engine-rs",
    wasm: "@aula-voice/engine-rs/engine.wasm",
    parity: "@aula-voice/engine-rs/engine-parity.wasm",
    rest: {
      allowedImports: [],
      gaps: {},
      golden: {
        "tiny-voca": { durations: "d48f88fde4d1b683144c84006a932c3ef82498c198168e3aa9d47d5fa98d1125",
          audio: "e8b2fe8d6d06b24b45439ee1ed5e83a52f7f7475be4920d34ec1498f30683795" },
        student: { durations: "36adfec4f5d3dc52f8356928c2d2aa60d5043f79a92c86199853dfd0ba8684ed",
          audio: "c75813e325606cad69e2fefebe4f8e37d72e0a4a53e971213b71c23f53fd89d7" },
      },
    },
  },
  {
    name: "as",
    module: "@aula-voice/engine",
    wasm: "@aula-voice/engine/engine.wasm",
    parity: "@aula-voice/engine/engine-parity.wasm",
    rest: {
      allowedImports: ["env.abort"],
      gaps: {
        faults: "the AssemblyScript engine takes this input without an error",
        header: "the AssemblyScript engine checks only the tensor names",
        parity: "the AssemblyScript engine does not follow ONNX Runtime's order of operations",
        emptyDurations: "the AssemblyScript engine throws 'the utterance has no frames' in durations()",
      },
      golden: {
        "tiny-voca": { durations: "d48f88fde4d1b683144c84006a932c3ef82498c198168e3aa9d47d5fa98d1125",
          audio: "b8488de4c29c8ed4ea2bbc494ed85edc4c70a6e3d14a36f3d1d22188113b6ebe" },
        student: { durations: "36adfec4f5d3dc52f8356928c2d2aa60d5043f79a92c86199853dfd0ba8684ed",
          audio: "03dd7f383482b8429e0518f961c9fe6f090b0d8a0edb31a0a13d540e3ab0ed4f" },
      },
    },
  },
];

async function load(): Promise<EngineBuild[]> {
  const wanted = process.env.ENGINES?.split(",").map((s) => s.trim()).filter(Boolean);
  const builds: EngineBuild[] = [];
  for (const c of candidates) {
    if (wanted && !wanted.includes(c.name)) continue;
    let wasmPath: string, parityPath: string;
    try {
      wasmPath = file(c.wasm);
      parityPath = file(c.parity);
    } catch {
      continue;     // the package is not installed
    }
    if (!existsSync(wasmPath) || !existsSync(parityPath)) {
      if (wanted) throw new Error(`engine ${c.name} is not built: ${wasmPath}`);
      continue;
    }
    const module = await import(c.module);
    builds.push({ name: c.name, create: module.createEngine, wasm: await readFile(wasmPath), parityWasm: await readFile(parityPath),
      ...c.rest });
  }
  if (builds.length === 0) throw new Error("no engine is built: run pnpm -r build");
  return builds;
}

/** The engines under test. */
export const engines: EngineBuild[] = await load();
