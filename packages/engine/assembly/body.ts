// The body that tiny-voca and the student share: the text encoder, the duration predictor, the
// length expansion and frame transformer A with the pitch, voicing and energy. It follows the ONNX
// exports (tiny-voca's `Exportable`, aula_voice.export's `Exportable`): one utterance, no padding.

import { BLOCK_TENSORS, linear, predictor, stack, weight } from "./kernels";
import { f, n, scratch, setf, setn } from "./memory";

export const CHANNELS = 192;
const STACK_TENSORS = (layers: i32): i32 => layers * BLOCK_TENSORS + 2;

/** The first tensor index of each part, for a body with or without the stress table. */
export function layoutIndex(stress: bool, part: i32): i32 {
  const s = stress ? 1 : 0;
  const encoder = 2 + s;
  const duration = encoder + STACK_TENSORS(4);
  const frameVoices = duration + 10;
  const prosody = frameVoices + 3;
  const prosodyHead = prosody + STACK_TENSORS(2);
  const acoustic = prosodyHead + 4;
  switch (part) {
    case 0: return 0;                      // tokens
    case 1: return stress ? 1 : -1;        // stress
    case 2: return 1 + s;                  // voices
    case 3: return encoder;
    case 4: return duration;
    case 5: return frameVoices;
    case 6: return frameVoices + 1;        // frame position weight, then bias
    case 7: return prosody;
    case 8: return prosodyHead;            // weight, bias, then the projection's weight and bias
    case 9: return acoustic;
    default: return acoustic + STACK_TENSORS(5);
  }
}

export const TOKENS = 0, STRESS = 1, VOICES = 2, ENCODER = 3, DURATION = 4, FRAME_VOICES = 5, FRAME_POSITION = 6,
  PROSODY = 7, PROSODY_HEAD = 8, ACOUSTIC = 9, AFTER = 10;

/** The encoder: token (+ stress) + voice embeddings, then the stack. Returns hidden [count, CHANNELS]. */
export function encode(table: usize, hasStress: bool, tokens: usize, stress: usize, count: i32, voice: i32): usize {
  const x = scratch(count * CHANNELS);
  const embed = weight(table, layoutIndex(hasStress, TOKENS));
  const voices = weight(table, layoutIndex(hasStress, VOICES)) + (<usize>(voice * CHANNELS) << 2);
  const stresses = hasStress ? weight(table, layoutIndex(hasStress, STRESS)) : 0;
  for (let t = 0; t < count; t++) {
    const row = x + (<usize>(t * CHANNELS) << 2);
    const e = embed + (<usize>(n(tokens, t) * CHANNELS) << 2);
    const s = hasStress ? stresses + (<usize>(n(stress, t) * CHANNELS) << 2) : 0;
    for (let c = 0; c < CHANNELS; c += 4) {
      const o = <usize>c << 2;
      let v = v128.load(e + o);
      if (hasStress) v = f32x4.add(v, v128.load(s + o));
      v128.store(row + o, f32x4.add(v, v128.load(voices + o)));
    }
  }
  const hidden = scratch(count * CHANNELS);
  stack(table, layoutIndex(hasStress, ENCODER), 4, x, count, hidden);
  return hidden;
}

/** The duration predictor's outputs [count, outputs]. */
export function durationOutputs(table: usize, hasStress: bool, hidden: usize, count: i32, outputs: i32): usize {
  const out = scratch(count * outputs);
  predictor(table, layoutIndex(hasStress, DURATION), hidden, count, outputs, out);
  return out;
}

/** Frames of one token from the predictor's log(1 + frames): round((exp(clamp(x, 0, log 401)) - 1) /
 * speed), at least 1. Rounds half to even, as ONNX's Round. */
export function frames(x: f32, speed: f32): i32 {
  const clamped = min(max(x, <f32>0), <f32>Math.log1p(400));
  const value = nearest<f32>((Mathf.exp(clamped) - 1) / speed);
  return max(1, <i32>value);
}

/** The token that owns each frame: owners [total] (i32). */
export function owners(durations: usize, count: i32, total: i32): usize {
  const out = scratch(total);
  let frame = 0;
  for (let t = 0; t < count; t++) {
    const d = n(durations, t);
    for (let i = 0; i < d; i++) setn(out, frame++, t);
  }
  return out;
}

/** The length expansion: each frame gets its token's hidden state, its place inside the token and the
 * voice. Returns [total, CHANNELS]. */
export function expand(table: usize, hasStress: bool, hidden: usize, durations: usize, owner: usize, total: i32,
  voice: i32): usize {
  const features = scratch(total * 4);
  let start = 0;
  let previous = -1;
  for (let i = 0; i < total; i++) {
    const t = n(owner, i);
    if (t != previous) {
      start = i;
      previous = t;
    }
    const owned = max(1, n(durations, t));
    const relative = (<f32>(i - start) + 0.5) / <f32>owned;
    setf(features, 3 * i, relative);
    setf(features, 3 * i + 1, 1 - relative);
    setf(features, 3 * i + 2, Mathf.log(1 + <f32>owned) / 4);
  }
  const x = scratch(total * CHANNELS);
  const position = layoutIndex(hasStress, FRAME_POSITION);
  linear(features, total, 3, weight(table, position), weight(table, position + 1), CHANNELS, x, false);
  const voices = weight(table, layoutIndex(hasStress, FRAME_VOICES)) + (<usize>(voice * CHANNELS) << 2);
  for (let i = 0; i < total; i++) {
    const row = x + (<usize>(i * CHANNELS) << 2);
    const h = hidden + (<usize>(n(owner, i) * CHANNELS) << 2);
    for (let c = 0; c < CHANNELS; c += 4) {
      const o = <usize>c << 2;
      v128.store(row + o, f32x4.add(f32x4.add(v128.load(h + o), v128.load(row + o)), v128.load(voices + o)));
    }
  }
  return x;
}

/** Frame transformer A and the prosody head: returns prosody hidden [total, CHANNELS]; the pitch,
 * voicing logit and energy go to `prosody` [total, 3]. */
export function prosodyOf(table: usize, hasStress: bool, frames: usize, total: i32, prosody: usize): usize {
  const hidden = scratch(total * CHANNELS);
  stack(table, layoutIndex(hasStress, PROSODY), 2, frames, total, hidden);
  const head = layoutIndex(hasStress, PROSODY_HEAD);
  linear(hidden, total, CHANNELS, weight(table, head), weight(table, head + 1), 3, prosody, false);
  return hidden;
}

/** Frame transformer B: (prosody hidden + projection(condition [total, 3])) through the stack.
 * Returns [total, CHANNELS]. */
export function acousticOf(table: usize, hasStress: bool, prosodyHidden: usize, condition: usize, total: i32): usize {
  const head = layoutIndex(hasStress, PROSODY_HEAD);
  linear(condition, total, 3, weight(table, head + 2), weight(table, head + 3), CHANNELS, prosodyHidden, true);
  const out = scratch(total * CHANNELS);
  stack(table, layoutIndex(hasStress, ACOUSTIC), 5, prosodyHidden, total, out);
  return out;
}

/** True when frame i's token is a vowel. */
// @ts-ignore: decorator
@inline export function isVowel(vowels: usize, tokens: usize, owner: usize, i: i32): bool {
  return f(vowels, n(tokens, n(owner, i))) > 0.5;
}

