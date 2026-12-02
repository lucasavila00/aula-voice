// Builds the two WebAssembly files of the Rust engine with cargo, then shrinks them with Binaryen:
//   build/engine.wasm         the default (optimized) build
//   build/engine-parity.wasm  the parity build (cargo feature `parity`)
// Binaryen keeps IEEE float semantics (no fast-math), so the bytes of the output do not change.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import binaryen from "binaryen";

const root = resolve(import.meta.dirname, "..");
const built = resolve(root, "target/wasm32-unknown-unknown/release/aula_voice_engine_wasm.wasm");
mkdirSync(resolve(root, "build"), { recursive: true });

const F = binaryen.Features;
const features = F.MVP | F.SIMD128 | F.BulkMemory | F.SignExt | F.NontrappingFPToInt | F.MutableGlobals | F.Multivalue
  | F.ReferenceTypes | F.BulkMemoryOpt | F.CallIndirectOverlong;

for (const [name, extra] of [["engine.wasm", []], ["engine-parity.wasm", ["--features", "parity"]]] as const) {
  execFileSync("cargo", ["build", "--release", "--target", "wasm32-unknown-unknown", "-p", "aula-voice-engine-wasm", ...extra],
    { cwd: root, stdio: "inherit" });
  const module = binaryen.readBinary(readFileSync(built));
  module.setFeatures(features);
  binaryen.setOptimizeLevel(3);
  binaryen.setShrinkLevel(1);
  module.optimize();
  if (!module.validate()) throw new Error(`${name}: Binaryen's output is not valid`);
  const out = module.emitBinary();
  module.dispose();
  writeFileSync(resolve(root, "build", name), out);
  console.log(`${name}: ${out.length} bytes`);
}
