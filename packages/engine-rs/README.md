# The aula-voice engine in Rust

An inference engine for two models only: tiny-voca's released model and the aula-voice student. The plan is in [issue #24](https://github.com/lucasavila00/aula-voice/issues/24).

- One thread. Fused kernels for each block, with no graph.
- The same inputs give the same bytes on every run and on every target: WebAssembly, and native x86_64 (also with `-C target-cpu=native`). There is no fast-math, no fused multiply-add, and no relaxed SIMD.
- Safe Rust only in the core crate (`unsafe_code = "deny"`).

## Crates

| Folder | Crate | What it is |
| --- | --- | --- |
| `core` | `aula-voice-engine` | The library: `Engine::new(&[u8])`, `speak`, `durations`. No I/O, no globals, no WebAssembly code. The tests are here. |
| `wasm` | `aula-voice-engine-wasm` | A thin C ABI for the browser. It holds no model logic. |
| `bench` | `aula-voice-engine-bench` | The native speed check (`aula-voice-bench`). |

The npm package `@aula-voice/engine-rs` (`src/engine.ts`) has the same API as `@aula-voice/engine`.

The workspace uses aula's toolchain (1.97.0), edition 2024, aula's lints and aula's `rustfmt.toml`. The core crate depends only on `libm` 0.2.16, which aula already has. So the core crate can go into aula's workspace without changes.

## Use

```rust
use aula_voice_engine::{Engine, Options};

let mut engine = Engine::new(&weight_file_bytes)?;
let speech = engine.speak(&ids, &Options { stress: Some(&stress), voice: Some(1), ..Options::default() })?;
// speech.audio: 24,000 samples a second. speech.durations: the frames of each token.
```

```ts
import { createEngine } from "@aula-voice/engine-rs";

const engine = await createEngine(wasmBytes, weightFileBytes);
const { audio, durations } = engine.speak(ids, { stress, voice: 1 });
```

Bad inputs and bad weight files give an `Error` with a clear message. They never give a wrong result or a crash. The weight file header is checked strictly: the kind, the config, and the name and shape of each tensor.

## The two builds

- **optimized** (the default): the STFT and the iSTFT use an FFT.
- **parity** (cargo feature `parity`): the same order of float operations as ONNX Runtime Web 1.31.1 (one WASM thread, graph optimizations disabled). The student's iSTFT is a DFT as a MatMul, as in the graph. On the student, the parity build gives the bytes of ONNX Runtime Web.

The tests check that `optimized` gives the same durations as `parity`, and audio with an SNR of 100 dB or more and a largest error of 1e-5 or less.

## Checks

- `cargo test --release --workspace` and `cargo test --release --workspace --features aula-voice-engine/parity`: random weights, golden hashes (the same hashes as the WebAssembly build), optimized against parity, reuse, bad inputs and bad weight files. CI runs these, `cargo fmt --check` and `cargo clippy -D warnings`.
- `pnpm build`: the two WebAssembly files, `build/engine.wasm` and `build/engine-parity.wasm`.
- `packages/engine-tests`: the tests shared by the engines (parity against ONNX Runtime Web and `reference.ts`, golden hashes, faults). `ENGINES=rust pnpm test` runs only this engine.
- `taskset -c 2 target/release/aula-voice-bench <weights.avw> <cues.json>` and `scripts/ort-native.py`: the native speed check against ONNX Runtime CPU.
- `node ../../bench/engine.mjs <job.json>`: the speed check in headless Chrome against the AssemblyScript engine and ONNX Runtime Web.
