// The student's head (aula_voice.model `Head`): ConvNeXt blocks over frame transformer B's output and
// the condition, a log magnitude and a phase per bin, then the inverse STFT (window 1200, hop 300).

import { conv, depthwise, layerNorm, linear, weight } from "./kernels";
import { gelu } from "./math";
import { f, floats, scratch, setf } from "./memory";
import { irfft, realPlan, realWork } from "./fft";
import { CHANNELS } from "./body";

export const HOP = 300;
const FFT = 1200;
const BINS = FFT / 2 + 1;
const HEAD = 256;
const INNER = 768;
const KERNEL = 7;
const BLOCK = 9;           // tensors of a ConvNeXt block

let plan: usize = 0;
let window: usize = 0;

export function prepare(): void {
  plan = realPlan(FFT);
  window = floats(FFT);
  // aula_voice.model `hann`: 0.5 - 0.5 cos(2 pi n / N), in float32 as the graph computes it.
  for (let i = 0; i < FFT; i++) {
    const angle = <f32>(2 * Math.PI) * <f32>i / <f32>FFT;
    setf(window, i, <f32>0.5 - <f32>0.5 * Mathf.cos(angle));
  }
}

/** The index of the vowel table: after the head's tensors. */
export function vowelIndex(first: i32, blocks: i32): i32 {
  return first + 4 + blocks * BLOCK + 4;
}

/** The head: acoustic [frames, CHANNELS] and condition [frames, 3] to audio [frames * HOP]. */
export function head(table: usize, first: i32, blocks: i32, acoustic: usize, condition: usize, frames: i32): usize {
  const IN = CHANNELS + 3;
  const input = scratch(frames * IN);
  for (let t = 0; t < frames; t++) {
    memory.copy(input + (<usize>(t * IN) << 2), acoustic + (<usize>(t * CHANNELS) << 2), CHANNELS << 2);
    memory.copy(input + (<usize>(t * IN + CHANNELS) << 2), condition + (<usize>(t * 3) << 2), 12);
  }
  const x = scratch(frames * HEAD);
  conv(input, frames, IN, weight(table, first), weight(table, first + 1), HEAD, KERNEL, x);
  layerNorm(x, frames, HEAD, weight(table, first + 2), weight(table, first + 3), x);
  const y = scratch(frames * HEAD);
  const inner = scratch(frames * INNER);
  const update = scratch(frames * HEAD);
  for (let b = 0; b < blocks; b++) {
    const t = first + 4 + b * BLOCK;
    depthwise(x, frames, HEAD, weight(table, t), weight(table, t + 1), KERNEL, y);
    layerNorm(y, frames, HEAD, weight(table, t + 2), weight(table, t + 3), y);
    linear(y, frames, HEAD, weight(table, t + 4), weight(table, t + 5), INNER, inner, false);
    gelu(inner, frames * INNER);
    linear(inner, frames, INNER, weight(table, t + 6), weight(table, t + 7), HEAD, update, false);
    // x = x + gamma * update
    const gamma = weight(table, t + 8);
    for (let r = 0; r < frames; r++) {
      const xr = x + (<usize>(r * HEAD) << 2);
      const ur = update + (<usize>(r * HEAD) << 2);
      for (let c = 0; c < HEAD; c += 4) {
        const o = <usize>c << 2;
        v128.store(xr + o, f32x4.add(v128.load(xr + o), f32x4.mul(v128.load(gamma + o), v128.load(ur + o))));
      }
    }
  }
  const last = first + 4 + blocks * BLOCK;
  layerNorm(x, frames, HEAD, weight(table, last), weight(table, last + 1), x);
  const out = scratch(frames * 2 * BINS);
  linear(x, frames, HEAD, weight(table, last + 2), weight(table, last + 3), 2 * BINS, out, false);
  return istft(out, frames);
}

/** Log magnitude and phase [frames, 2 * BINS] to audio [frames * HOP]: exp(min(log magnitude, 6)),
 * the inverse real FFT, the window, the overlap-add, the division by the window sum, and the crop of
 * (FFT - HOP) / 2 samples at each end. */
function istft(out: usize, frames: i32): usize {
  const work = realWork(plan);
  const spectrum = scratch(2 * BINS);
  const frame = scratch(FFT);
  const length = (frames + 3) * HOP;
  const wave = floats(length);
  const envelope = floats(length);
  for (let t = 0; t < frames; t++) {
    const row = out + (<usize>(t * 2 * BINS) << 2);
    for (let k = 0; k < BINS; k++) {
      const magnitude = Mathf.exp(min(f(row, k), <f32>6));
      const phase = f(row, BINS + k);
      setf(spectrum, 2 * k, magnitude * Mathf.cos(phase));
      setf(spectrum, 2 * k + 1, magnitude * Mathf.sin(phase));
    }
    irfft(plan, spectrum, frame, work);
    const at = t * HOP;
    for (let i = 0; i < FFT; i++) {
      const w = f(window, i);
      setf(wave, at + i, f(wave, at + i) + f(frame, i) * w);
      setf(envelope, at + i, f(envelope, at + i) + w * w);
    }
  }
  const samples = frames * HOP;
  const pad = (FFT - HOP) / 2;
  const audio = scratch(samples);
  for (let s = 0; s < samples; s++) setf(audio, s, f(wave, s + pad) / max(f(envelope, s + pad), <f32>1e-8));
  return audio;
}
