// tiny-voca's source-filter head (`SourceFilter`, as in tiny-voca's ONNX export `Exportable._vocoder`):
// a band-limited pulse train from the pitch and a noise signal, each shaped in the STFT domain by a
// filter that a linear layer gives for every sub-frame as a complex cepstrum.

import { linear, weight } from "./kernels";
import { f, floats, scratch, setf } from "./memory";
import { irfft, realPlan, realWork, rfft } from "./fft";
import { CHANNELS } from "./body";

export const HOP = 256;
const RATE: f32 = 24000;
const SYNTH_FFT = 512, SYNTH_HOP = 128;
const NOISE_FFT = 256, NOISE_HOP = 64;
const CAUSAL = 80, ANTI = 16, NOISE_CEP = 32;
const HARMONIC_OUT = CAUSAL + ANTI + HOP / SYNTH_HOP;     // 98
const NOISE_OUT = NOISE_CEP + HOP / NOISE_HOP;            // 36
const LIMIT: f32 = 11280;                                 // 0.47 * 24000, the top harmonic's frequency
const PHASE_STEPS: i64 = 1 << 24;

// Fixed tables, made once by `prepare`.
let synthPlan: usize = 0, noisePlan: usize = 0;
let synthWindow: usize = 0, noiseWindow: usize = 0;
let harmonicLifter: usize = 0, noiseLifter: usize = 0;

function hann(size: i32): usize {
  const w = floats(size);
  for (let i = 0; i < size; i++) setf(w, i, <f32>(0.5 - 0.5 * Math.cos(2 * Math.PI * <f64>i / <f64>size)));
  return w;
}

/** tiny-voca's lifter: 1 / (1 + i / 4) for i from `first`; coefficient 0 gets 2 (the log gain). */
function lifter(p: usize, size: i32, first: i32): void {
  for (let i = 0; i < size; i++) setf(p, i, 1 / (1 + <f32>(first + i) / 4));
  if (first == 0) setf(p, 0, 2);
}

export function prepare(): void {
  synthPlan = realPlan(SYNTH_FFT);
  noisePlan = realPlan(NOISE_FFT);
  synthWindow = hann(SYNTH_FFT);
  noiseWindow = hann(NOISE_FFT);
  harmonicLifter = floats(CAUSAL + ANTI);
  lifter(harmonicLifter, CAUSAL, 0);
  lifter(harmonicLifter + (<usize>CAUSAL << 2), ANTI, 1);
  noiseLifter = floats(NOISE_CEP);
  lifter(noiseLifter, NOISE_CEP, 0);
}

/** The pulse train [frames * HOP] for f0 [frames] in Hz (`Exportable._pulses`): the phase is summed in
 * float32 inside each frame and across frames as 24-bit fractions of a cycle. */
export function pulses(f0: usize, frames: i32, out: usize): void {
  const within = scratch(HOP);
  const frequency = scratch(HOP);
  let steps: i64 = 0;          // the phase at the frame's start, in 1 / 2^24 cycles
  for (let i = 0; i < frames; i++) {
    const low = Mathf.log(max(f(f0, i), <f32>1));
    const high = Mathf.log(max(f(f0, min(i + 1, frames - 1)), <f32>1));
    let sum: f32 = 0;
    for (let j = 0; j < HOP; j++) {
      const ramp = <f32>j / <f32>HOP;
      const fr = Mathf.exp(low * (1 - ramp) + high * ramp);
      setf(frequency, j, fr);
      sum += fr / RATE;
      setf(within, j, sum);
    }
    const start = <f32>(steps % PHASE_STEPS) / <f32>PHASE_STEPS;
    const whole = f(within, HOP - 1);
    steps += <i64>nearest<f32>((whole - Mathf.floor(whole)) * <f32>PHASE_STEPS);
    const o = out + (<usize>(i * HOP) << 2);
    for (let j = 0; j < HOP; j++) {
      const cycles = f(within, j) + start;
      const theta = <f32>6.283185307179586 * (cycles - Mathf.floor(cycles));
      const fr = f(frequency, j);
      const harmonics = max(LIMIT / fr, <f32>1);
      const k = Mathf.floor(harmonics);
      const denominator: f32 = <f32>2 * Mathf.sin(theta / 2);
      const core: f32 = Mathf.abs(denominator) < <f32>1e-6 ? k : Mathf.sin((k + <f32>0.5) * theta) / denominator - <f32>0.5;
      const wave = core + (harmonics - k) * Mathf.cos((k + 1) * theta);
      setf(o, j, wave * Mathf.sqrt(2 / harmonics));
    }
  }
}

/** Shapes `source` [samples] with the filters of one branch and adds the result to `audio`
 * (`Exportable._filter`: the STFT with a centred, zero-padded window, times the response, then the
 * windowed overlap-add divided by the window sum). `harmonic` picks the branch; `params` are the
 * branch's linear outputs [frames, HARMONIC_OUT or NOISE_OUT]. */
function shape(harmonic: bool, params: usize, frames: i32, source: usize, audio: usize): void {
  const size = harmonic ? SYNTH_FFT : NOISE_FFT;
  const hop = harmonic ? SYNTH_HOP : NOISE_HOP;
  const plan = harmonic ? synthPlan : noisePlan;
  const window = harmonic ? synthWindow : noiseWindow;
  const steps = HOP / hop;
  const width = harmonic ? HARMONIC_OUT : NOISE_OUT;
  const samples = frames * HOP;
  const count = steps * frames + 3;               // analysis frames
  const bins = size / 2 + 1;
  const half = size / 2;
  const work = realWork(plan);
  const cepstrum = scratch(size);
  const response = scratch(2 * bins);
  const segment = scratch(size);
  const spectrum = scratch(2 * bins);
  const length = (count - 1) * hop + size;
  const wave = floats(length);
  const envelope = floats(length);
  const lastSub = steps * frames - 1;
  for (let m = 0; m < count; m++) {
    // The cepstrum of this sub-frame.
    memory.fill(cepstrum, 0, <usize>size << 2);
    const sub = min(m, lastSub);
    if (harmonic) {
      const here = params + (<usize>((sub >> 1) * width) << 2);
      const following = params + (<usize>(min((sub + 1) >> 1, frames - 1) * width) << 2);
      for (let i = 0; i < CAUSAL + ANTI; i++) {
        let c = <f32>0.5 * (f(here, i) + f(following, i)) * f(harmonicLifter, i);
        if (i == 0) c += f(here, CAUSAL + ANTI + (sub & 1));
        setf(cepstrum, i < CAUSAL ? i : size - 1 - (i - CAUSAL), c);
      }
    } else {
      const row = params + (<usize>((sub >> 2) * width) << 2);
      for (let i = 0; i < NOISE_CEP; i++) {
        let c = f(row, i) * f(noiseLifter, i);
        if (i == 0) c += f(row, NOISE_CEP + (sub & 3));
        setf(cepstrum, i, c);
      }
    }
    // The response: exp of the cepstrum's spectrum.
    rfft(plan, cepstrum, response, work);
    for (let k = 0; k < bins; k++) {
      const magnitude = Mathf.exp(min(max(f(response, 2 * k), <f32>-14), <f32>6));
      const angle = f(response, 2 * k + 1);
      setf(response, 2 * k, magnitude * Mathf.cos(angle));
      setf(response, 2 * k + 1, magnitude * Mathf.sin(angle));
    }
    // The windowed segment of the source, centred on sample m * hop.
    const from = m * hop - half;
    for (let i = 0; i < size; i++) {
      const s = from + i;
      setf(segment, i, s >= 0 && s < samples ? f(source, s) * f(window, i) : 0);
    }
    rfft(plan, segment, spectrum, work);
    for (let k = 0; k < bins; k++) {
      const ar = f(spectrum, 2 * k), ai = f(spectrum, 2 * k + 1);
      const br = f(response, 2 * k), bi = f(response, 2 * k + 1);
      setf(spectrum, 2 * k, ar * br - ai * bi);
      setf(spectrum, 2 * k + 1, ar * bi + ai * br);
    }
    irfft(plan, spectrum, segment, work);
    const at = m * hop;
    for (let i = 0; i < size; i++) {
      const w = f(window, i);
      setf(wave, at + i, f(wave, at + i) + f(segment, i) * w);
      setf(envelope, at + i, f(envelope, at + i) + w * w);
    }
  }
  for (let s = 0; s < samples; s++) setf(audio, s, f(audio, s) + f(wave, s + half) / f(envelope, s + half));
}

/** The head: acoustic hidden [frames, CHANNELS], f0 [frames] and the noise [frames * HOP] to audio. */
export function vocode(table: usize, first: i32, acoustic: usize, f0: usize, frames: i32, noise: usize): usize {
  const samples = frames * HOP;
  const h = scratch(frames * HARMONIC_OUT);
  linear(acoustic, frames, CHANNELS, weight(table, first), weight(table, first + 1), HARMONIC_OUT, h, false);
  const nz = scratch(frames * NOISE_OUT);
  linear(acoustic, frames, CHANNELS, weight(table, first + 2), weight(table, first + 3), NOISE_OUT, nz, false);
  const source = scratch(samples);
  pulses(f0, frames, source);
  const audio = floats(samples);
  shape(true, h, frames, source, audio);
  shape(false, nz, frames, noise, audio);
  return audio;
}

/** Standard normal noise from a fixed seed (xorshift32 and Box-Muller): the same on every run. */
export function gaussian(out: usize, count: i32, seed: u32): void {
  let s: u32 = seed ^ 0x9e3779b9;
  if (s == 0) s = 1;
  for (let i = 0; i < count; i += 2) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    const u1 = (<f64>(s >>> 8) + 1) / 16777217.0;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    const u2 = <f64>(s >>> 8) / 16777216.0;
    const radius = Math.sqrt(-2 * Math.log(u1));
    setf(out, i, <f32>(radius * Math.cos(2 * Math.PI * u2)));
    if (i + 1 < count) setf(out, i + 1, <f32>(radius * Math.sin(2 * Math.PI * u2)));
  }
}
