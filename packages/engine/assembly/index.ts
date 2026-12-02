// The engine's entry points. One model call is three steps, so the caller can stop after the
// durations (to time words) or give its own noise (to compare with ONNX Runtime):
//
//   begin(count)        the work area for `count` tokens; returns where to write the inputs:
//                       token ids (i32 [count]), then stress (i32 [count]), then given durations
//                       (i32 [count], used when `durations` is called with `given`)
//   durations(...)      the encoder and the duration predictor; returns the number of frames
//   noise()             (tiny-voca) the noise buffer [frames * 256]: write it, or let `audio` fill it
//   audio(...)          the rest; returns the audio pointer (frames * hop samples)

import { durationOutputs, encode, expand, frames as framesOf, isVowel, layoutIndex, owners, prosodyOf,
  acousticOf, AFTER } from "./body";
import { weight } from "./kernels";
import { f, fix, n, restart, scratch, setf, setn, take } from "./memory";
import * as tiny from "./tinyvoca";
import * as student from "./student";

// For the unit tests.
export { testBuffer, testPlan, rfft, irfft, realWork } from "./fft";
export { linear, layerNorm } from "./kernels";
export { gelu } from "./math";

export const TINY_VOCA = 0;
export const STUDENT = 1;

let kind = -1;
let table: usize = 0;
let headBlocks = 0;

// The state of the current call.
let count = 0;
let inputs: usize = 0;
let hidden: usize = 0;
let durationTable: usize = 0;
let total = 0;
let noiseBuffer: usize = 0;

/** `bytes` of lasting memory (for the weights and their table). */
export function alloc(bytes: usize): usize {
  return take(bytes);
}

/** Sets the model: `pointers` is the table of tensor pointers (u32), in the order of the weight file. */
export function bind(modelKind: i32, pointers: usize, blocks: i32): void {
  kind = modelKind;
  table = pointers;
  headBlocks = blocks;
  if (kind == TINY_VOCA) tiny.prepare();
  else student.prepare();
  fix();
}

export function hop(): i32 {
  return kind == TINY_VOCA ? tiny.HOP : student.HOP;
}

export function begin(tokens: i32): usize {
  restart();
  count = tokens;
  inputs = scratch(3 * tokens);
  return inputs;
}

/** The encoder and the durations. `given`: take the durations of the inputs instead of the predicted
 * ones (the predictor still runs). Returns the number of frames. */
export function durations(voice: i32, speed: f32, given: bool): i32 {
  const stressed = kind == TINY_VOCA;
  const tokens = inputs;
  hidden = encode(table, stressed, tokens, inputs + (<usize>count << 2), count, voice);
  const outputs = stressed ? 2 : 1;
  const out = durationOutputs(table, stressed, hidden, count, outputs);
  durationTable = scratch(count);
  const phones = stressed ? weight(table, layoutIndex(true, AFTER) + 4) : 0;
  total = 0;
  for (let t = 0; t < count; t++) {
    let d = framesOf(f(out, t * outputs), speed);
    // tiny-voca: a token that is not a phone has frames only when its presence logit is positive.
    if (stressed && !(f(phones, n(tokens, t)) > 0.5 || f(out, t * outputs + 1) > 0)) d = 0;
    if (given) d = n(inputs, 2 * count + t);
    setn(durationTable, t, d);
    total += d;
  }
  noiseBuffer = 0;
  return total;
}

export function durationsPointer(): usize {
  return durationTable;
}

/** tiny-voca: the noise buffer of this call. */
export function noise(): usize {
  if (!noiseBuffer) noiseBuffer = scratch(total * tiny.HOP);
  return noiseBuffer;
}

/** The audio of the call. tiny-voca: `noiseGiven` says the noise buffer is written; if not, it is
 * filled from `seed`. Returns the audio pointer, of `total * hop()` samples. */
export function audio(voice: i32, pitchShift: f32, pitchRange: f32, noiseGiven: bool, seed: u32): usize {
  const stressed = kind == TINY_VOCA;
  const tokens = inputs;
  const owner = owners(durationTable, count, total);
  const frames = expand(table, stressed, hidden, durationTable, owner, total, voice);
  const prosody = scratch(total * 3);
  const prosodyHidden = prosodyOf(table, stressed, frames, total, prosody);
  const vowels = weight(table, stressed ? layoutIndex(true, AFTER) + 5 : student.vowelIndex(layoutIndex(false, AFTER), headBlocks));
  // Voicing: a vowel's frames are voiced.
  const voiced = scratch(total);
  let mean: f32 = 0;
  let voicedCount: f32 = 0;
  for (let i = 0; i < total; i++) {
    let v = f(prosody, 3 * i + 1);
    if (isVowel(vowels, tokens, owner, i)) v = max(v, <f32>2);
    const on: f32 = v > 0 ? 1 : 0;
    setf(voiced, i, on);
    mean += f(prosody, 3 * i) * on;
    voicedCount += on;
  }
  mean = mean / max(voicedCount, <f32>1);
  const condition = scratch(total * 3);
  const pitch = scratch(total);
  for (let i = 0; i < total; i++) {
    const p0 = f(prosody, 3 * i);
    const p = stressed ? mean + (p0 - mean) * pitchRange : p0;
    setf(pitch, i, p);
    setf(condition, 3 * i, min(max(p, <f32>-2), <f32>1.5));
    setf(condition, 3 * i + 1, f(voiced, i));
    setf(condition, 3 * i + 2, min(max(f(prosody, 3 * i + 2), <f32>-4.5), <f32>3));
  }
  const acoustic = acousticOf(table, stressed, prosodyHidden, condition, total);
  if (!stressed) return student.head(table, layoutIndex(false, AFTER), headBlocks, acoustic, condition, total);
  const f0 = scratch(total);
  for (let i = 0; i < total; i++) {
    setf(f0, i, min(max(<f32>200 * Mathf.exp(f(pitch, i) + pitchShift), <f32>50), <f32>600));
  }
  const source = noise();
  if (!noiseGiven) tiny.gaussian(source, total * tiny.HOP, seed);
  return tiny.vocode(table, layoutIndex(true, AFTER), acoustic, f0, total, source);
}
