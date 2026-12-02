# @aula-voice/engine

A WebAssembly inference engine for two models only: tiny-voca's released model and the aula-voice student. It is written in [AssemblyScript](https://www.assemblyscript.org/). The plan is in [issue #24](https://github.com/lucasavila00/aula-voice/issues/24).

- One thread. No workers, no SharedArrayBuffer. It uses WebAssembly SIMD128, which Chrome, Firefox and Safari have.
- Fused kernels for each block, with no graph. Memory grows to the longest input, then the engine uses it again.
- The same inputs give the same output on every run.

## Use

```ts
import { createEngine } from "@aula-voice/engine";

const engine = await createEngine(wasmBytes, weightFileBytes);
const { audio, durations } = engine.speak(ids, { stress, voice: 1 });   // tiny-voca
const frames = engine.durations(ids, { stress });                         // the durations only
```

`audio` has 24,000 samples a second. `durations` has the frames of each token: 256 samples (tiny-voca) or 300 samples (the student). The student takes no `stress`. Its voice is 0.

## The weight file

`aula_voice.engine_weights` writes it from an ONNX export:

```sh
uv run python -m aula_voice.engine_weights model.onnx model.avw [--fp16]
```

The file has a JSON header and then the tensors, in the order that the engine reads them. The engine always computes in float32. An fp16 file is half the size, but see "Accuracy".

## Noise in tiny-voca

tiny-voca's ONNX graph makes the noise of its source with `RandomNormalLike`, so ONNX Runtime gives different audio on each run. The engine makes this noise from a fixed seed (xorshift32 and Box-Muller), so its audio is the same on every run. The durations do not use the noise. To compare with ONNX Runtime, `engine_weights --noise-input` writes a copy of the graph where the noise is an input, and both runtimes get the same noise (the `noise` option of `speak`).

## Checks

- `pnpm build` then `pnpm test`: the kernels against plain JavaScript, and both models with random weights (the same audio twice). These run in CI.
- `node scripts/compare.ts <model.onnx> <weights.avw> <cues.json>`: the engine against onnxruntime-web on the cues of one chapter. It needs the model files, so it does not run in CI.
- `node ../../bench/engine.mjs <job.json>`: the speed check in headless Chrome, one thread, against ONNX Runtime Web.

## Accuracy

On the 7 cues of one chapter (results of 1 December 2026):

| Model | Weights | Calls with equal durations | Largest audio error | Lowest SNR |
| --- | --- | --- | --- | --- |
| tiny-voca M2 | fp32 | 17 of 17 | 8.8e-3 | 50.6 dB |
| student, random weights | fp32 | 14 of 14 | 3.0e-7 | 111 dB |
| student, random weights | fp16 | 14 of 14 | 4.6e-5 | 66.5 dB |
| tiny-voca M2 | fp16 | 15 of 17 | (0.9) | (3 dB) |

tiny-voca's error comes from its pulse train: a small change of the pitch moves the phase of the pulses. ONNX Runtime itself differs by the same amount from one setting to another: its own audio with all graph optimizations and with none differs by up to 1.7e-2 (50.8 dB). So tiny-voca needs the fp32 weights. The student's head has no oscillator, so fp16 weights are good for it.
