//! The models: the body that tiny-voca and the student share, tiny-voca's source-filter head and the
//! student's head. The steps follow packages/engine/assembly (body.ts, tinyvoca.ts, student.ts and
//! index.ts), with the same operations in the same order.

use crate::fft::Plan;
use crate::kernels::{conv, depthwise, layer_norm, linear, predictor, stack, BLOCK_TENSORS, CHANNELS};
use crate::math::gelu;
use crate::simd::{fmax, fmin, F4};
use crate::work::{slot, Work};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    TinyVoca,
    Student,
}

pub const SAMPLE_RATE: usize = 24000;

/// The pointers of the tensors, in the order of the weight file. The memory they point to must live
/// as long as the model.
pub struct Model {
    pub kind: Kind,
    pub w: Vec<*const f32>,
    pub vocab: usize,
    pub voices: usize,
    pub head_blocks: usize,
    synth_plan: Plan,
    noise_plan: Plan,
    student_plan: Plan,
    synth_window: Vec<f32>,
    noise_window: Vec<f32>,
    student_window: Vec<f32>,
    harmonic_lifter: Vec<f32>,
    noise_lifter: Vec<f32>,
}

// tiny-voca's head.
pub const TINY_HOP: usize = 256;
const RATE: f32 = 24000.0;
const SYNTH_FFT: usize = 512;
const SYNTH_HOP: usize = 128;
const NOISE_FFT: usize = 256;
const NOISE_HOP: usize = 64;
const CAUSAL: usize = 80;
const ANTI: usize = 16;
const NOISE_CEP: usize = 32;
const HARMONIC_OUT: usize = CAUSAL + ANTI + TINY_HOP / SYNTH_HOP;
const NOISE_OUT: usize = NOISE_CEP + TINY_HOP / NOISE_HOP;
const LIMIT: f32 = 11280.0;
const PHASE_STEPS: i64 = 1 << 24;

// The student's head.
pub const STUDENT_HOP: usize = 300;
const FFT: usize = 1200;
const BINS: usize = FFT / 2 + 1;
const HEAD: usize = 256;
const INNER: usize = 768;
const KERNEL: usize = 7;
const BLOCK: usize = 9;

fn hann64(size: usize) -> Vec<f32> {
    (0..size).map(|i| (0.5 - 0.5 * libm::cos(2.0 * core::f64::consts::PI * i as f64 / size as f64)) as f32).collect()
}

fn lifter(out: &mut Vec<f32>, size: usize, first: usize) {
    let start = out.len();
    for i in 0..size {
        out.push(1.0 / (1.0 + (first + i) as f32 / 4.0));
    }
    if first == 0 {
        out[start] = 2.0;
    }
}

// The first tensor of each part of the body (body.ts `layoutIndex`).
const fn stack_tensors(layers: usize) -> usize {
    layers * BLOCK_TENSORS + 2
}

struct Layout {
    voices: usize,
    encoder: usize,
    duration: usize,
    frame_voices: usize,
    prosody: usize,
    prosody_head: usize,
    acoustic: usize,
    after: usize,
}

fn layout(stress: bool) -> Layout {
    let s = stress as usize;
    let encoder = 2 + s;
    let duration = encoder + stack_tensors(4);
    let frame_voices = duration + 10;
    let prosody = frame_voices + 3;
    let prosody_head = prosody + stack_tensors(2);
    let acoustic = prosody_head + 4;
    Layout { voices: 1 + s, encoder, duration, frame_voices, prosody, prosody_head, acoustic, after: acoustic + stack_tensors(5) }
}

/// The number of tensors of a model.
pub fn tensor_count(kind: Kind, head_blocks: usize) -> usize {
    match kind {
        Kind::TinyVoca => layout(true).after + 6,
        Kind::Student => layout(false).after + 4 + head_blocks * BLOCK + 4 + 1,
    }
}

/// The state of a call between `durations` and `audio`.
#[derive(Default)]
pub struct Call {
    pub tokens: Vec<i32>,
    pub stress: Vec<i32>,
    pub given: Vec<i32>,
    pub durations: Vec<i32>,
    pub total: usize,
    pub voice: usize,
    owner: Vec<i32>,
}

impl Model {
    pub fn new(kind: Kind, w: Vec<*const f32>, vocab: usize, voices: usize, head_blocks: usize) -> Model {
        assert_eq!(w.len(), tensor_count(kind, head_blocks), "the number of tensors");
        let mut harmonic_lifter = Vec::new();
        lifter(&mut harmonic_lifter, CAUSAL, 0);
        lifter(&mut harmonic_lifter, ANTI, 1);
        let mut noise_lifter = Vec::new();
        lifter(&mut noise_lifter, NOISE_CEP, 0);
        let student_window = (0..FFT)
            .map(|i| {
                let angle = (2.0 * core::f64::consts::PI) as f32 * i as f32 / FFT as f32;
                0.5f32 - 0.5f32 * libm::cosf(angle)
            })
            .collect();
        Model {
            kind,
            w,
            vocab,
            voices,
            head_blocks,
            synth_plan: Plan::new(SYNTH_FFT),
            noise_plan: Plan::new(NOISE_FFT),
            student_plan: Plan::new(FFT),
            synth_window: hann64(SYNTH_FFT),
            noise_window: hann64(NOISE_FFT),
            student_window,
            harmonic_lifter,
            noise_lifter,
        }
    }

    pub fn hop(&self) -> usize {
        if self.kind == Kind::TinyVoca { TINY_HOP } else { STUDENT_HOP }
    }

    fn stressed(&self) -> bool {
        self.kind == Kind::TinyVoca
    }

    /// The encoder and the durations of `call.tokens` (and `call.stress`). With `given`, the
    /// durations are `call.given` (the predictor still runs). Returns the number of frames.
    pub fn durations(&self, call: &mut Call, voice: usize, speed: f32, given: bool, work: &mut Work) -> usize {
        let stressed = self.stressed();
        let l = layout(stressed);
        let count = call.tokens.len();
        let w = &self.w;
        unsafe {
            let x = work.buf(slot::EMBED, count * CHANNELS);
            let voices = w[l.voices].add(voice * CHANNELS);
            for t in 0..count {
                let row = x.add(t * CHANNELS);
                let e = w[0].add(call.tokens[t] as usize * CHANNELS);
                let s = if stressed { w[1].add(call.stress[t] as usize * CHANNELS) } else { core::ptr::null() };
                let mut c = 0;
                while c < CHANNELS {
                    let mut v = F4::load(e.add(c));
                    if stressed {
                        v = v.add(F4::load(s.add(c)));
                    }
                    v.add(F4::load(voices.add(c))).store(row.add(c));
                    c += 4;
                }
            }
            let hidden = work.buf(slot::HIDDEN, count * CHANNELS);
            stack(w, l.encoder, 4, x, count, hidden, work);
            let outputs = if stressed { 2 } else { 1 };
            let out = work.buf(slot::DURATION_OUT, count * outputs);
            predictor(w, l.duration, hidden, count, outputs, out, work);
            let phones = if stressed { w[l.after + 4] } else { core::ptr::null() };
            call.durations.clear();
            call.total = 0;
            for t in 0..count {
                let mut d = frames(*out.add(t * outputs), speed);
                if stressed && !(*phones.add(call.tokens[t] as usize) > 0.5 || *out.add(t * outputs + 1) > 0.0) {
                    d = 0;
                }
                if given {
                    d = call.given[t];
                }
                call.durations.push(d);
                call.total += d as usize;
            }
        }
        call.voice = voice;
        call.total
    }

    /// The audio of a call after `durations`. tiny-voca: `noise` [total * 256] is the noise of the
    /// source; if None, it is made from `seed`. Returns a pointer to total * hop samples (in `work`).
    pub fn audio(&self, call: &mut Call, pitch_shift: f32, pitch_range: f32, noise: Option<&[f32]>, seed: u32, work: &mut Work) -> *const f32 {
        let stressed = self.stressed();
        let l = layout(stressed);
        let w = &self.w;
        let total = call.total;
        let voice = call.voice;
        call.owner.clear();
        for (t, &d) in call.durations.iter().enumerate() {
            for _ in 0..d {
                call.owner.push(t as i32);
            }
        }
        unsafe {
            // The length expansion.
            let features = work.buf(slot::FEATURES, total * 4);
            let mut start = 0;
            let mut previous = -1;
            for i in 0..total {
                let t = call.owner[i];
                if t != previous {
                    start = i;
                    previous = t;
                }
                let owned = call.durations[t as usize].max(1);
                let relative = ((i - start) as f32 + 0.5) / owned as f32;
                *features.add(3 * i) = relative;
                *features.add(3 * i + 1) = 1.0 - relative;
                *features.add(3 * i + 2) = libm::logf(1.0 + owned as f32) / 4.0;
            }
            let x = work.buf(slot::FRAMES, total * CHANNELS);
            linear(features, total, 3, w[l.frame_voices + 1], w[l.frame_voices + 2], CHANNELS, x, false);
            let voices = w[l.frame_voices].add(voice * CHANNELS);
            let hidden = work.buf(slot::HIDDEN, 0);
            for i in 0..total {
                let row = x.add(i * CHANNELS);
                let h = hidden.add(call.owner[i] as usize * CHANNELS);
                let mut c = 0;
                while c < CHANNELS {
                    F4::load(h.add(c)).add(F4::load(row.add(c))).add(F4::load(voices.add(c))).store(row.add(c));
                    c += 4;
                }
            }
            // Frame transformer A and the prosody head.
            let prosody_hidden = work.buf(slot::PROSODY_HIDDEN, total * CHANNELS);
            stack(w, l.prosody, 2, x, total, prosody_hidden, work);
            let prosody = work.buf(slot::PROSODY, total * 3);
            linear(prosody_hidden, total, CHANNELS, w[l.prosody_head], w[l.prosody_head + 1], 3, prosody, false);
            let vowels = if stressed { w[l.after + 5] } else { w[l.after + 4 + self.head_blocks * BLOCK + 4] };
            let voiced = work.buf(slot::VOICED, total);
            let mut mean: f32 = 0.0;
            let mut voiced_count: f32 = 0.0;
            for i in 0..total {
                let mut v = *prosody.add(3 * i + 1);
                if *vowels.add(call.tokens[call.owner[i] as usize] as usize) > 0.5 {
                    v = fmax(v, 2.0);
                }
                let on: f32 = if v > 0.0 { 1.0 } else { 0.0 };
                *voiced.add(i) = on;
                mean += *prosody.add(3 * i) * on;
                voiced_count += on;
            }
            mean /= fmax(voiced_count, 1.0);
            let condition = work.buf(slot::CONDITION, total * 3);
            let pitch = work.buf(slot::PITCH, total);
            for i in 0..total {
                let p0 = *prosody.add(3 * i);
                let p = if stressed { mean + (p0 - mean) * pitch_range } else { p0 };
                *pitch.add(i) = p;
                *condition.add(3 * i) = fmin(fmax(p, -2.0), 1.5);
                *condition.add(3 * i + 1) = *voiced.add(i);
                *condition.add(3 * i + 2) = fmin(fmax(*prosody.add(3 * i + 2), -4.5), 3.0);
            }
            // Frame transformer B.
            linear(condition, total, 3, w[l.prosody_head + 2], w[l.prosody_head + 3], CHANNELS, prosody_hidden, true);
            let acoustic = work.buf(slot::ACOUSTIC, total * CHANNELS);
            stack(w, l.acoustic, 5, prosody_hidden, total, acoustic, work);
            if !stressed {
                return self.head(l.after, acoustic, condition, total, work);
            }
            let f0 = work.buf(slot::F0, total);
            for i in 0..total {
                *f0.add(i) = fmin(fmax(200.0 * libm::expf(*pitch.add(i) + pitch_shift), 50.0), 600.0);
            }
            let source = work.buf(slot::NOISE, total * TINY_HOP);
            match noise {
                Some(n) => core::ptr::copy_nonoverlapping(n.as_ptr(), source, total * TINY_HOP),
                None => gaussian(source, total * TINY_HOP, seed),
            }
            self.vocode(l.after, acoustic, f0, total, source, work)
        }
    }

    // --- tiny-voca's head ---------------------------------------------------------------------------

    unsafe fn vocode(&self, first: usize, acoustic: *const f32, f0: *const f32, frames: usize, noise: *const f32, work: &mut Work) -> *const f32 {
        let w = &self.w;
        let samples = frames * TINY_HOP;
        let h = work.buf(slot::HARMONIC, frames * HARMONIC_OUT);
        linear(acoustic, frames, CHANNELS, w[first], w[first + 1], HARMONIC_OUT, h, false);
        let nz = work.buf(slot::NOISE_PARAMS, frames * NOISE_OUT);
        linear(acoustic, frames, CHANNELS, w[first + 2], w[first + 3], NOISE_OUT, nz, false);
        let source = work.buf(slot::SOURCE, samples);
        pulses(f0, frames, source, work);
        let audio = work.zeros(slot::AUDIO, samples);
        self.shape(true, h, frames, source, audio, work);
        self.shape(false, nz, frames, noise, audio, work);
        audio
    }

    unsafe fn shape(&self, harmonic: bool, params: *const f32, frames: usize, source: *const f32, audio: *mut f32, work: &mut Work) {
        let size = if harmonic { SYNTH_FFT } else { NOISE_FFT };
        let hop = if harmonic { SYNTH_HOP } else { NOISE_HOP };
        let plan = if harmonic { &self.synth_plan } else { &self.noise_plan };
        let window = if harmonic { self.synth_window.as_ptr() } else { self.noise_window.as_ptr() };
        let steps = TINY_HOP / hop;
        let width = if harmonic { HARMONIC_OUT } else { NOISE_OUT };
        let samples = frames * TINY_HOP;
        let count = steps * frames + 3;
        let bins = size / 2 + 1;
        let half = size / 2;
        let fft_work = work.zeros(slot::FFT_WORK, plan.work_size());
        let cepstrum = work.buf(slot::CEPSTRUM, size);
        let response = work.buf(slot::RESPONSE, 2 * bins);
        let segment = work.buf(slot::SEGMENT, size);
        let spectrum = work.buf(slot::SPECTRUM, 2 * bins);
        let length = (count - 1) * hop + size;
        let wave = work.zeros(slot::WAVE, length);
        let envelope = work.zeros(slot::ENVELOPE, length);
        let last_sub = steps * frames - 1;
        let lifter = if harmonic { self.harmonic_lifter.as_ptr() } else { self.noise_lifter.as_ptr() };
        for m in 0..count {
            core::ptr::write_bytes(cepstrum, 0, size);
            let sub = m.min(last_sub);
            if harmonic {
                let here = params.add((sub >> 1) * width);
                let following = params.add(((sub + 1) >> 1).min(frames - 1) * width);
                for i in 0..CAUSAL + ANTI {
                    let mut c = 0.5f32 * (*here.add(i) + *following.add(i)) * *lifter.add(i);
                    if i == 0 {
                        c += *here.add(CAUSAL + ANTI + (sub & 1));
                    }
                    *cepstrum.add(if i < CAUSAL { i } else { size - 1 - (i - CAUSAL) }) = c;
                }
            } else {
                let row = params.add((sub >> 2) * width);
                for i in 0..NOISE_CEP {
                    let mut c = *row.add(i) * *lifter.add(i);
                    if i == 0 {
                        c += *row.add(NOISE_CEP + (sub & 3));
                    }
                    *cepstrum.add(i) = c;
                }
            }
            plan.rfft(cepstrum, response, fft_work);
            for k in 0..bins {
                let magnitude = libm::expf(fmin(fmax(*response.add(2 * k), -14.0), 6.0));
                let angle = *response.add(2 * k + 1);
                *response.add(2 * k) = magnitude * libm::cosf(angle);
                *response.add(2 * k + 1) = magnitude * libm::sinf(angle);
            }
            let from = (m * hop) as isize - half as isize;
            for i in 0..size {
                let s = from + i as isize;
                *segment.add(i) = if s >= 0 && (s as usize) < samples { *source.add(s as usize) * *window.add(i) } else { 0.0 };
            }
            plan.rfft(segment, spectrum, fft_work);
            for k in 0..bins {
                let (ar, ai) = (*spectrum.add(2 * k), *spectrum.add(2 * k + 1));
                let (br, bi) = (*response.add(2 * k), *response.add(2 * k + 1));
                *spectrum.add(2 * k) = ar * br - ai * bi;
                *spectrum.add(2 * k + 1) = ar * bi + ai * br;
            }
            plan.irfft(spectrum, segment, fft_work);
            let at = m * hop;
            for i in 0..size {
                let wi = *window.add(i);
                *wave.add(at + i) += *segment.add(i) * wi;
                *envelope.add(at + i) += wi * wi;
            }
        }
        for s in 0..samples {
            *audio.add(s) += *wave.add(s + half) / *envelope.add(s + half);
        }
    }

    // --- The student's head -------------------------------------------------------------------------

    unsafe fn head(&self, first: usize, acoustic: *const f32, condition: *const f32, frames: usize, work: &mut Work) -> *const f32 {
        let w = &self.w;
        const IN: usize = CHANNELS + 3;
        let input = work.buf(slot::HEAD_INPUT, frames * IN);
        for t in 0..frames {
            core::ptr::copy_nonoverlapping(acoustic.add(t * CHANNELS), input.add(t * IN), CHANNELS);
            core::ptr::copy_nonoverlapping(condition.add(t * 3), input.add(t * IN + CHANNELS), 3);
        }
        let x = work.buf(slot::HEAD_X, frames * HEAD);
        conv(input, frames, IN, w[first], w[first + 1], HEAD, KERNEL, x);
        layer_norm(x, frames, HEAD, w[first + 2], w[first + 3], x);
        let y = work.buf(slot::HEAD_Y, frames * HEAD);
        let inner = work.buf(slot::HEAD_INNER, frames * INNER);
        let update = work.buf(slot::HEAD_UPDATE, frames * HEAD);
        for b in 0..self.head_blocks {
            let t = first + 4 + b * BLOCK;
            depthwise(x, frames, HEAD, w[t], w[t + 1], KERNEL, y);
            layer_norm(y, frames, HEAD, w[t + 2], w[t + 3], y);
            linear(y, frames, HEAD, w[t + 4], w[t + 5], INNER, inner, false);
            gelu(core::slice::from_raw_parts_mut(inner, frames * INNER));
            linear(inner, frames, INNER, w[t + 6], w[t + 7], HEAD, update, false);
            let gamma = w[t + 8];
            for r in 0..frames {
                let xr = x.add(r * HEAD);
                let ur = update.add(r * HEAD);
                let mut c = 0;
                while c < HEAD {
                    F4::load(xr.add(c)).add(F4::load(gamma.add(c)).mul(F4::load(ur.add(c)))).store(xr.add(c));
                    c += 4;
                }
            }
        }
        let last = first + 4 + self.head_blocks * BLOCK;
        layer_norm(x, frames, HEAD, w[last], w[last + 1], x);
        let out = work.buf(slot::HEAD_OUT, frames * 2 * BINS);
        linear(x, frames, HEAD, w[last + 2], w[last + 3], 2 * BINS, out, false);
        self.istft(out, frames, work)
    }

    unsafe fn istft(&self, out: *const f32, frames: usize, work: &mut Work) -> *const f32 {
        let plan = &self.student_plan;
        let fft_work = work.zeros(slot::FFT_WORK, plan.work_size());
        let spectrum = work.buf(slot::SPECTRUM, 2 * BINS);
        let frame = work.buf(slot::SEGMENT, FFT);
        let length = (frames + 3) * STUDENT_HOP;
        let wave = work.zeros(slot::WAVE, length);
        let envelope = work.zeros(slot::ENVELOPE, length);
        let window = self.student_window.as_ptr();
        for t in 0..frames {
            let row = out.add(t * 2 * BINS);
            for k in 0..BINS {
                let magnitude = libm::expf(fmin(*row.add(k), 6.0));
                let phase = *row.add(BINS + k);
                *spectrum.add(2 * k) = magnitude * libm::cosf(phase);
                *spectrum.add(2 * k + 1) = magnitude * libm::sinf(phase);
            }
            plan.irfft(spectrum, frame, fft_work);
            let at = t * STUDENT_HOP;
            for i in 0..FFT {
                let wi = *window.add(i);
                *wave.add(at + i) += *frame.add(i) * wi;
                *envelope.add(at + i) += wi * wi;
            }
        }
        let samples = frames * STUDENT_HOP;
        let pad = (FFT - STUDENT_HOP) / 2;
        let audio = work.buf(slot::AUDIO, samples);
        for s in 0..samples {
            *audio.add(s) = *wave.add(s + pad) / fmax(*envelope.add(s + pad), 1e-8);
        }
        audio
    }
}

/// Frames of one token: round((exp(clamp(x, 0, log 401)) - 1) / speed), at least 1, ties to even.
pub fn frames(x: f32, speed: f32) -> i32 {
    let clamped = fmin(fmax(x, 0.0), libm::log1p(400.0) as f32);
    let value = ((libm::expf(clamped) - 1.0) / speed).round_ties_even();
    (value as i32).max(1)
}

/// The pulse train [frames * 256] for f0 [frames] in Hz (tinyvoca.ts `pulses`).
unsafe fn pulses(f0: *const f32, frames: usize, out: *mut f32, work: &mut Work) {
    let within = work.buf(slot::WITHIN, TINY_HOP);
    let frequency = work.buf(slot::FREQUENCY, TINY_HOP);
    let mut steps: i64 = 0;
    for i in 0..frames {
        let low = libm::logf(fmax(*f0.add(i), 1.0));
        let high = libm::logf(fmax(*f0.add((i + 1).min(frames - 1)), 1.0));
        let mut sum: f32 = 0.0;
        for j in 0..TINY_HOP {
            let ramp = j as f32 / TINY_HOP as f32;
            let fr = libm::expf(low * (1.0 - ramp) + high * ramp);
            *frequency.add(j) = fr;
            sum += fr / RATE;
            *within.add(j) = sum;
        }
        let start = (steps % PHASE_STEPS) as f32 / PHASE_STEPS as f32;
        let whole = *within.add(TINY_HOP - 1);
        steps += ((whole - libm::floorf(whole)) * PHASE_STEPS as f32).round_ties_even() as i64;
        let o = out.add(i * TINY_HOP);
        for j in 0..TINY_HOP {
            let cycles = *within.add(j) + start;
            let theta = 6.283185307179586f32 * (cycles - libm::floorf(cycles));
            let fr = *frequency.add(j);
            let harmonics = fmax(LIMIT / fr, 1.0);
            let k = libm::floorf(harmonics);
            let denominator: f32 = 2.0 * libm::sinf(theta / 2.0);
            let core: f32 = if libm::fabsf(denominator) < 1e-6 { k } else { libm::sinf((k + 0.5) * theta) / denominator - 0.5 };
            let wave = core + (harmonics - k) * libm::cosf((k + 1.0) * theta);
            *o.add(j) = wave * libm::sqrtf(2.0 / harmonics);
        }
    }
}

/// Standard normal noise from a fixed seed (xorshift32 and Box-Muller), as tinyvoca.ts `gaussian`.
unsafe fn gaussian(out: *mut f32, count: usize, seed: u32) {
    let mut s: u32 = seed ^ 0x9e3779b9;
    if s == 0 {
        s = 1;
    }
    let mut i = 0;
    while i < count {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        let u1 = ((s >> 8) as f64 + 1.0) / 16777217.0;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        let u2 = (s >> 8) as f64 / 16777216.0;
        let radius = libm::sqrt(-2.0 * libm::log(u1));
        *out.add(i) = (radius * libm::cos(2.0 * core::f64::consts::PI * u2)) as f32;
        if i + 1 < count {
            *out.add(i + 1) = (radius * libm::sin(2.0 * core::f64::consts::PI * u2)) as f32;
        }
        i += 2;
    }
}
