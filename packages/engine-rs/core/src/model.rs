//! The models: the body that tiny-voca and the student share, tiny-voca's source-filter head and the
//! student's head.

use crate::fft::Plan;
use crate::kernels::{
    BLOCK_TENSORS, StackWork, blocks, conv, depthwise, gemm, im2col_weight, layer_norm, linear,
    pack, predictor, stack, take,
};
use crate::mlas::{exp, gelu};
use crate::musl;
use crate::tables::STUDENT_WINDOW;
use crate::weights::{CHANNELS, Kind, Weights, tensor_list};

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
const HEAD_KERNEL: usize = 7;
const HEAD_BLOCK: usize = 9;
/// The K block of the DFT MatMul (two activations): MLAS's stride rule for n = 1200, k = 1202.
const DFT_BLOCK: usize = 128;

/// The largest duration logit that counts: log(401) in float32.
const TOP_LOGIT: f32 = 5.993_961_3_f64 as f32;

fn hann64(size: usize) -> Vec<f32> {
    (0..size)
        .map(|i| {
            (0.5 - 0.5 * libm::cos(2.0 * core::f64::consts::PI * i as f64 / size as f64)) as f32
        })
        .collect()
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

const fn stack_tensors(layers: usize) -> usize {
    layers * BLOCK_TENSORS + 2
}

/// The index of the first tensor of each part.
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
    Layout {
        voices: 1 + s,
        encoder,
        duration,
        frame_voices,
        prosody,
        prosody_head,
        acoustic,
        after: acoustic + stack_tensors(5),
    }
}

/// The work space of a call. It grows to the longest input, then stays.
#[derive(Default)]
pub struct Scratch {
    stack: StackWork,
    embed: Vec<f32>,
    pub hidden: Vec<f32>,
    pub logits: Vec<f32>,
    features: Vec<f32>,
    frames: Vec<f32>,
    prosody_hidden: Vec<f32>,
    prosody: Vec<f32>,
    voiced: Vec<f32>,
    condition: Vec<f32>,
    pitch: Vec<f32>,
    acoustic: Vec<f32>,
    f0: Vec<f32>,
    noise: Vec<f32>,
    harmonic: Vec<f32>,
    noise_params: Vec<f32>,
    source: Vec<f32>,
    within: Vec<f32>,
    frequency: Vec<f32>,
    fft_work: Vec<f32>,
    cepstrum: Vec<f32>,
    response: Vec<f32>,
    segment: Vec<f32>,
    spectrum: Vec<f32>,
    wave: Vec<f32>,
    envelope: Vec<f32>,
    head_input: Vec<f32>,
    head_x: Vec<f32>,
    head_y: Vec<f32>,
    head_inner: Vec<f32>,
    head_update: Vec<f32>,
    head_out: Vec<f32>,
    columns: Vec<f32>,
    zeros: Vec<f32>,
    owner: Vec<u32>,
}

impl Scratch {
    /// The bytes it holds.
    pub fn bytes(&self) -> usize {
        let v = [
            &self.embed,
            &self.hidden,
            &self.logits,
            &self.features,
            &self.frames,
            &self.prosody_hidden,
            &self.prosody,
            &self.voiced,
            &self.condition,
            &self.pitch,
            &self.acoustic,
            &self.f0,
            &self.noise,
            &self.harmonic,
            &self.noise_params,
            &self.source,
            &self.within,
            &self.frequency,
            &self.fft_work,
            &self.cepstrum,
            &self.response,
            &self.segment,
            &self.spectrum,
            &self.wave,
            &self.envelope,
            &self.head_input,
            &self.head_x,
            &self.head_y,
            &self.head_inner,
            &self.head_update,
            &self.head_out,
            &self.columns,
            &self.zeros,
        ];
        4 * (v.iter().map(|v| v.capacity()).sum::<usize>()
            + self.stack.floats()
            + self.owner.capacity())
    }
}

/// A model and its tensors.
pub struct Model {
    pub kind: Kind,
    pub vocab: usize,
    pub voices: usize,
    head_blocks: usize,
    t: Vec<Vec<f32>>,
    l: Layout,
    conv1: Vec<f32>,
    conv2: Vec<f32>,
    embed: Vec<f32>,
    synth_plan: Plan,
    noise_plan: Plan,
    student_plan: Plan,
    synth_window: Vec<f32>,
    noise_window: Vec<f32>,
    harmonic_lifter: Vec<f32>,
    noise_lifter: Vec<f32>,
    /// The student's DFT as a matrix [1202, 1200] (only in the parity build).
    basis: Option<Vec<f32>>,
}

/// The student's inverse DFT as the graph builds it: rows k < 601 are W[k] cos(angle), rows 601 + k
/// are -W[k] sin(angle), angle = ((k n) mod 1200) * float32(2 pi / 1200); W = 1/1200 for bins 0 and
/// 600, 2/1200 for the others.
fn student_basis() -> Vec<f32> {
    let step = f32::from_bits(0x3bab_92a6);
    let mut basis = vec![0.0f32; 2 * BINS * FFT];
    for k in 0..BINS {
        let w = f32::from_bits(if k == 0 || k == BINS - 1 { 0x3a5a_740e } else { 0x3ada_740e });
        for n in 0..FFT {
            let angle = ((k * n) % FFT) as f32 * step;
            basis[k * FFT + n] = w * libm::cosf(angle);
            basis[(BINS + k) * FFT + n] = -w * libm::sinf(angle);
        }
    }
    pack(&basis, 2 * BINS, FFT)
}

impl Model {
    /// A model from checked weights. `parity`: the DFT as a matrix product, as the graph does it.
    pub fn new(w: Weights, parity: bool) -> Model {
        let stressed = w.kind == Kind::TinyVoca;
        let l = layout(stressed);
        let mut t = w.tensors;
        // The weights of the linear layers, packed for `gemm`.
        let linear = [
            "qkv.weight",
            "attention.out.weight",
            "expand.weight",
            "project.weight",
            "duration.out.weight",
            "frame_position.weight",
            "prosody_head.weight",
            "prosody_projection.weight",
            "harmonic.weight",
            "noise.weight",
            "head.out.weight",
        ];
        for (tensor, (name, shape)) in
            t.iter_mut().zip(tensor_list(w.kind, w.vocab, w.voices, w.head_blocks))
        {
            if linear.iter().any(|suffix| name.ends_with(suffix)) {
                *tensor = pack(tensor, shape[0], shape[1]);
            }
        }
        let conv1 = im2col_weight(&t[l.duration], 3, CHANNELS, 128);
        let conv2 = im2col_weight(&t[l.duration + 4], 3, 128, 128);
        let embed = if stressed {
            Vec::new()
        } else {
            im2col_weight(&t[l.after], HEAD_KERNEL, CHANNELS + 3, HEAD)
        };
        let mut harmonic_lifter = Vec::new();
        lifter(&mut harmonic_lifter, CAUSAL, 0);
        lifter(&mut harmonic_lifter, ANTI, 1);
        let mut noise_lifter = Vec::new();
        lifter(&mut noise_lifter, NOISE_CEP, 0);
        let mut model = Model {
            kind: w.kind,
            vocab: w.vocab,
            voices: w.voices,
            head_blocks: w.head_blocks,
            t,
            l,
            conv1,
            conv2,
            embed,
            synth_plan: Plan::new(SYNTH_FFT),
            noise_plan: Plan::new(NOISE_FFT),
            student_plan: Plan::new(FFT),
            synth_window: hann64(SYNTH_FFT),
            noise_window: hann64(NOISE_FFT),
            harmonic_lifter,
            noise_lifter,
            basis: None,
        };
        model.set_parity(parity);
        model
    }

    /// Chooses the DFT: a matrix product (parity) or the FFT.
    pub fn set_parity(&mut self, parity: bool) {
        self.basis =
            if parity && self.kind == Kind::Student { Some(student_basis()) } else { None };
    }

    /// Whether the DFT is a matrix product.
    pub fn parity(&self) -> bool {
        self.basis.is_some()
    }

    /// Samples a frame.
    pub fn hop(&self) -> usize {
        if self.kind == Kind::TinyVoca { TINY_HOP } else { STUDENT_HOP }
    }

    /// The duration logits a token: 2 for tiny-voca (frames, presence), 1 for the student.
    pub fn outputs(&self) -> usize {
        if self.kind == Kind::TinyVoca { 2 } else { 1 }
    }

    /// The weight file's tensors and the work space, in bytes.
    pub fn weight_bytes(&self) -> usize {
        4 * (self.t.iter().map(|v| v.len()).sum::<usize>()
            + self.conv1.len()
            + self.conv2.len()
            + self.embed.len()
            + self.basis.as_ref().map_or(0, |b| b.len()))
    }

    /// The encoder output (to `s.hidden` [count, CHANNELS]) and the duration logits (to `s.logits`
    /// [count, outputs]). The ids, stress and voice are checked.
    pub fn encode(&self, ids: &[u32], stress: &[u8], voice: usize, s: &mut Scratch) {
        let stressed = self.kind == Kind::TinyVoca;
        let l = &self.l;
        let t = &self.t;
        let count = ids.len();
        let x = take(&mut s.embed, count * CHANNELS);
        let voices = &t[l.voices][voice * CHANNELS..(voice + 1) * CHANNELS];
        for (i, row) in x.chunks_exact_mut(CHANNELS).enumerate() {
            let e = &t[0][ids[i] as usize * CHANNELS..(ids[i] as usize + 1) * CHANNELS];
            if stressed {
                let st = &t[1][stress[i] as usize * CHANNELS..(stress[i] as usize + 1) * CHANNELS];
                for c in 0..CHANNELS {
                    row[c] = (e[c] + st[c]) + voices[c];
                }
            } else {
                for c in 0..CHANNELS {
                    row[c] = e[c] + voices[c];
                }
            }
        }
        let hidden = take(&mut s.hidden, count * CHANNELS);
        stack(&t[l.encoder..l.encoder + stack_tensors(4)], 4, x, count, hidden, &mut s.stack);
        let outputs = self.outputs();
        let logits = take(&mut s.logits, count * outputs);
        predictor(
            &t[l.duration..l.duration + 10],
            &self.conv1,
            &self.conv2,
            hidden,
            count,
            outputs,
            logits,
            &mut s.stack,
        );
    }

    /// The frames of each token from the logits of `encode`: round((exp(clip(x, 0, log 401)) - 1) /
    /// speed), ties to even, at least 1. tiny-voca: 0 for a token that is not a phone, unless its
    /// presence logit is positive.
    pub fn durations(&self, ids: &[u32], logits: &[f32], speed: f32) -> Vec<u32> {
        let outputs = self.outputs();
        let phones = (self.kind == Kind::TinyVoca).then(|| &self.t[self.l.after + 4]);
        ids.iter()
            .enumerate()
            .map(|(i, &id)| {
                let x = logits[i * outputs].clamp(0.0, TOP_LOGIT);
                let value = ((exp(x) - 1.0) / speed).round_ties_even();
                let d = if value >= 1.0 { value as u32 } else { 1 };
                match phones {
                    Some(p) if !(p[id as usize] > 0.5 || logits[i * outputs + 1] > 0.0) => 0,
                    _ => d,
                }
            })
            .collect()
    }

    /// The audio of a call after `encode`, for the given durations (their sum is `total`, at least 1).
    /// tiny-voca: `noise` [total * 256] is the source noise; if None, it comes from `seed`.
    pub fn audio(
        &self,
        ids: &[u32],
        durations: &[u32],
        voice: usize,
        pitch_shift: f32,
        pitch_range: f32,
        noise: Option<&[f32]>,
        seed: u32,
        s: &mut Scratch,
    ) -> Vec<f32> {
        let stressed = self.kind == Kind::TinyVoca;
        let l = &self.l;
        let t = &self.t;
        let total: usize = durations.iter().map(|&d| d as usize).sum();
        s.owner.clear();
        for (i, &d) in durations.iter().enumerate() {
            s.owner.extend(core::iter::repeat_n(i as u32, d as usize));
        }
        let owner = &s.owner;
        // The length expansion.
        let features = take(&mut s.features, total * 3);
        let mut start = 0;
        let mut previous = u32::MAX;
        for i in 0..total {
            let token = owner[i];
            if token != previous {
                start = i;
                previous = token;
            }
            let owned = durations[token as usize].max(1);
            let relative = ((i - start) as f32 + 0.5) / owned as f32;
            features[3 * i] = relative;
            features[3 * i + 1] = 1.0 - relative;
            features[3 * i + 2] = musl::logf(1.0 + owned as f32) / 4.0;
        }
        let x = take(&mut s.frames, total * CHANNELS);
        linear(
            features,
            total,
            3,
            &t[l.frame_voices + 1],
            &t[l.frame_voices + 2],
            CHANNELS,
            x,
            false,
        );
        let voices = &t[l.frame_voices][voice * CHANNELS..(voice + 1) * CHANNELS];
        for (i, row) in x.chunks_exact_mut(CHANNELS).enumerate() {
            let h = &s.hidden[owner[i] as usize * CHANNELS..(owner[i] as usize + 1) * CHANNELS];
            for c in 0..CHANNELS {
                row[c] = (h[c] + row[c]) + voices[c];
            }
        }
        // Frame transformer A and the prosody head.
        let prosody_hidden = take(&mut s.prosody_hidden, total * CHANNELS);
        stack(
            &t[l.prosody..l.prosody + stack_tensors(2)],
            2,
            x,
            total,
            prosody_hidden,
            &mut s.stack,
        );
        let prosody = take(&mut s.prosody, total * 3);
        linear(
            prosody_hidden,
            total,
            CHANNELS,
            &t[l.prosody_head],
            &t[l.prosody_head + 1],
            3,
            prosody,
            false,
        );
        let vowels = if stressed {
            &t[l.after + 5]
        } else {
            &t[l.after + 4 + self.head_blocks * HEAD_BLOCK + 4]
        };
        let voiced = take(&mut s.voiced, total);
        let mut mean = 0.0f32;
        let mut voiced_count = 0.0f32;
        for i in 0..total {
            let mut v = prosody[3 * i + 1];
            if vowels[ids[owner[i] as usize] as usize] > 0.5 && v < 2.0 {
                v = 2.0;
            }
            let on = if v > 0.0 { 1.0 } else { 0.0 };
            voiced[i] = on;
            mean += prosody[3 * i] * on;
            voiced_count += on;
        }
        mean /= voiced_count.max(1.0);
        let condition = take(&mut s.condition, total * 3);
        let pitch = take(&mut s.pitch, total);
        for i in 0..total {
            let p0 = prosody[3 * i];
            let p = if stressed { mean + (p0 - mean) * pitch_range } else { p0 };
            pitch[i] = p;
            condition[3 * i] = p.clamp(-2.0, 1.5);
            condition[3 * i + 1] = voiced[i];
            condition[3 * i + 2] = prosody[3 * i + 2].clamp(-4.5, 3.0);
        }
        // Frame transformer B.
        linear(
            condition,
            total,
            3,
            &t[l.prosody_head + 2],
            &t[l.prosody_head + 3],
            CHANNELS,
            prosody_hidden,
            true,
        );
        let acoustic = take(&mut s.acoustic, total * CHANNELS);
        stack(
            &t[l.acoustic..l.acoustic + stack_tensors(5)],
            5,
            prosody_hidden,
            total,
            acoustic,
            &mut s.stack,
        );
        if !stressed {
            return self.head(total, s);
        }
        let f0 = take(&mut s.f0, total);
        for i in 0..total {
            f0[i] = (200.0 * exp(pitch[i] + pitch_shift)).clamp(50.0, 600.0);
        }
        let source = take(&mut s.noise, total * TINY_HOP);
        match noise {
            Some(n) => source.copy_from_slice(&n[..total * TINY_HOP]),
            None => gaussian(source, seed),
        }
        self.vocode(total, s)
    }

    // --- tiny-voca's head ---------------------------------------------------------------------------

    fn vocode(&self, frames: usize, s: &mut Scratch) -> Vec<f32> {
        let first = self.l.after;
        let t = &self.t;
        let samples = frames * TINY_HOP;
        let acoustic = &s.acoustic[..frames * CHANNELS];
        let h = take(&mut s.harmonic, frames * HARMONIC_OUT);
        linear(acoustic, frames, CHANNELS, &t[first], &t[first + 1], HARMONIC_OUT, h, false);
        let nz = take(&mut s.noise_params, frames * NOISE_OUT);
        linear(acoustic, frames, CHANNELS, &t[first + 2], &t[first + 3], NOISE_OUT, nz, false);
        let mut source = core::mem::take(&mut s.source);
        pulses(&s.f0[..frames], take(&mut source, samples), &mut s.within, &mut s.frequency);
        let mut audio = vec![0.0f32; samples];
        let harmonic = core::mem::take(&mut s.harmonic);
        let noise_params = core::mem::take(&mut s.noise_params);
        let noise = core::mem::take(&mut s.noise);
        self.shape(true, &harmonic, frames, &source, &mut audio, s);
        self.shape(false, &noise_params, frames, &noise, &mut audio, s);
        s.harmonic = harmonic;
        s.noise_params = noise_params;
        s.noise = noise;
        s.source = source;
        audio
    }

    fn shape(
        &self,
        harmonic: bool,
        params: &[f32],
        frames: usize,
        source: &[f32],
        audio: &mut [f32],
        s: &mut Scratch,
    ) {
        let size = if harmonic { SYNTH_FFT } else { NOISE_FFT };
        let hop = if harmonic { SYNTH_HOP } else { NOISE_HOP };
        let plan = if harmonic { &self.synth_plan } else { &self.noise_plan };
        let window = if harmonic { &self.synth_window } else { &self.noise_window };
        let lifter = if harmonic { &self.harmonic_lifter } else { &self.noise_lifter };
        let steps = TINY_HOP / hop;
        let width = if harmonic { HARMONIC_OUT } else { NOISE_OUT };
        let samples = frames * TINY_HOP;
        let count = steps * frames + 3;
        let bins = size / 2 + 1;
        let half = size / 2;
        let fft_work = take(&mut s.fft_work, plan.work_size());
        let cepstrum = take(&mut s.cepstrum, size);
        let response = take(&mut s.response, 2 * bins);
        let segment = take(&mut s.segment, size);
        let spectrum = take(&mut s.spectrum, 2 * bins);
        let length = (count - 1) * hop + size;
        let wave = take(&mut s.wave, length);
        wave.fill(0.0);
        let envelope = take(&mut s.envelope, length);
        envelope.fill(0.0);
        let last_sub = steps * frames - 1;
        for m in 0..count {
            cepstrum.fill(0.0);
            let sub = m.min(last_sub);
            if harmonic {
                let here = &params[(sub >> 1) * width..];
                let following = &params[((sub + 1) >> 1).min(frames - 1) * width..];
                for i in 0..CAUSAL + ANTI {
                    let mut c = 0.5f32 * (here[i] + following[i]) * lifter[i];
                    if i == 0 {
                        c += here[CAUSAL + ANTI + (sub & 1)];
                    }
                    cepstrum[if i < CAUSAL { i } else { size - 1 - (i - CAUSAL) }] = c;
                }
            } else {
                let row = &params[(sub >> 2) * width..];
                for i in 0..NOISE_CEP {
                    let mut c = row[i] * lifter[i];
                    if i == 0 {
                        c += row[NOISE_CEP + (sub & 3)];
                    }
                    cepstrum[i] = c;
                }
            }
            plan.rfft(cepstrum, response, fft_work);
            for k in 0..bins {
                let magnitude = exp(response[2 * k].clamp(-14.0, 6.0));
                let angle = response[2 * k + 1];
                response[2 * k] = magnitude * libm::cosf(angle);
                response[2 * k + 1] = magnitude * libm::sinf(angle);
            }
            let from = (m * hop) as isize - half as isize;
            for i in 0..size {
                let at = from + i as isize;
                segment[i] = if at >= 0 && (at as usize) < samples {
                    source[at as usize] * window[i]
                } else {
                    0.0
                };
            }
            plan.rfft(segment, spectrum, fft_work);
            for k in 0..bins {
                let (ar, ai) = (spectrum[2 * k], spectrum[2 * k + 1]);
                let (br, bi) = (response[2 * k], response[2 * k + 1]);
                spectrum[2 * k] = ar * br - ai * bi;
                spectrum[2 * k + 1] = ar * bi + ai * br;
            }
            plan.irfft(spectrum, segment, fft_work);
            let at = m * hop;
            for i in 0..size {
                let wi = window[i];
                wave[at + i] += segment[i] * wi;
                envelope[at + i] += wi * wi;
            }
        }
        for (i, a) in audio[..samples].iter_mut().enumerate() {
            *a += wave[i + half] / envelope[i + half];
        }
    }

    // --- The student's head -------------------------------------------------------------------------

    fn head(&self, frames: usize, s: &mut Scratch) -> Vec<f32> {
        let first = self.l.after;
        let t = &self.t;
        const IN: usize = CHANNELS + 3;
        let input = take(&mut s.head_input, frames * IN);
        for i in 0..frames {
            input[i * IN..i * IN + CHANNELS]
                .copy_from_slice(&s.acoustic[i * CHANNELS..(i + 1) * CHANNELS]);
            input[i * IN + CHANNELS..(i + 1) * IN].copy_from_slice(&s.condition[i * 3..i * 3 + 3]);
        }
        let x = take(&mut s.head_x, frames * HEAD);
        conv(input, frames, IN, &self.embed, &t[first + 1], HEAD, HEAD_KERNEL, x, &mut s.columns);
        layer_norm(x, frames, HEAD, &t[first + 2], &t[first + 3]);
        let y = take(&mut s.head_y, frames * HEAD);
        let inner = take(&mut s.head_inner, frames * INNER);
        let update = take(&mut s.head_update, frames * HEAD);
        for b in 0..self.head_blocks {
            let w = &t[first + 4 + b * HEAD_BLOCK..first + 4 + (b + 1) * HEAD_BLOCK];
            depthwise(x, frames, HEAD, &w[0], &w[1], y, &mut s.zeros);
            layer_norm(y, frames, HEAD, &w[2], &w[3]);
            linear(y, frames, HEAD, &w[4], &w[5], INNER, inner, false);
            gelu(inner);
            linear(inner, frames, INNER, &w[6], &w[7], HEAD, update, false);
            for (xr, ur) in x.chunks_exact_mut(HEAD).zip(update.chunks_exact(HEAD)) {
                for c in 0..HEAD {
                    xr[c] += w[8][c] * ur[c];
                }
            }
        }
        let last = first + 4 + self.head_blocks * HEAD_BLOCK;
        layer_norm(x, frames, HEAD, &t[last], &t[last + 1]);
        let out = take(&mut s.head_out, frames * 2 * BINS);
        linear(x, frames, HEAD, &t[last + 2], &t[last + 3], 2 * BINS, out, false);
        self.istft(frames, s)
    }

    /// The inverse STFT of the head's output [frames, 1202] (log magnitudes, then phases).
    fn istft(&self, frames: usize, s: &mut Scratch) -> Vec<f32> {
        let out = &mut s.head_out[..frames * 2 * BINS];
        // Exp(Clip(x, max 6)) times Cos and Sin of the phase: [re (601), im (601)] for each frame.
        for row in out.chunks_exact_mut(2 * BINS) {
            let (magnitudes, phases) = row.split_at_mut(BINS);
            for k in 0..BINS {
                let magnitude = exp(magnitudes[k].min(6.0));
                let phase = phases[k];
                magnitudes[k] = magnitude * libm::cosf(phase);
                phases[k] = magnitude * libm::sinf(phase);
            }
        }
        let window: [f32; FFT] = core::array::from_fn(|i| f32::from_bits(STUDENT_WINDOW[i]));
        // The frames [frames, 1200], times the window.
        let wave_frames = take(&mut s.segment, frames * FFT);
        match &self.basis {
            Some(basis) => gemm(
                out,
                frames,
                2 * BINS,
                basis,
                FFT,
                &blocks(2 * BINS, DFT_BLOCK),
                None,
                false,
                wave_frames,
            ),
            None => {
                let plan = &self.student_plan;
                let fft_work = take(&mut s.fft_work, plan.work_size());
                let spectrum = take(&mut s.spectrum, 2 * BINS);
                for (row, frame) in
                    out.chunks_exact(2 * BINS).zip(wave_frames.chunks_exact_mut(FFT))
                {
                    for k in 0..BINS {
                        spectrum[2 * k] = row[k];
                        spectrum[2 * k + 1] = row[BINS + k];
                    }
                    plan.irfft(spectrum, frame, fft_work);
                }
            }
        }
        for frame in wave_frames.chunks_exact_mut(FFT) {
            for (v, w) in frame.iter_mut().zip(&window) {
                *v *= w;
            }
        }
        // Overlap-add as the graph: four quarters of each frame, padded and added as
        // ((q0 + q1) + q2) + q3; the envelope the same from the squared window.
        let squares: [f32; FFT] = core::array::from_fn(|i| window[i] * window[i]);
        let chunks = frames + 3;
        let wave = take(&mut s.wave, chunks * STUDENT_HOP);
        let envelope = take(&mut s.envelope, chunks * STUDENT_HOP);
        for j in 0..chunks {
            for i in 0..STUDENT_HOP {
                let part = |q: usize| -> (f32, f32) {
                    if j >= q && j - q < frames {
                        (
                            wave_frames[(j - q) * FFT + q * STUDENT_HOP + i],
                            squares[q * STUDENT_HOP + i],
                        )
                    } else {
                        (0.0, 0.0)
                    }
                };
                let (p0, p1, p2, p3) = (part(0), part(1), part(2), part(3));
                wave[j * STUDENT_HOP + i] = ((p0.0 + p1.0) + p2.0) + p3.0;
                envelope[j * STUDENT_HOP + i] = ((p0.1 + p1.1) + p2.1) + p3.1;
            }
        }
        let pad = (FFT - STUDENT_HOP) / 2;
        (0..frames * STUDENT_HOP).map(|i| wave[i + pad] / envelope[i + pad].max(1e-8)).collect()
    }
}

/// The pulse train [frames * 256] for f0 [frames] in Hz.
fn pulses(f0: &[f32], out: &mut [f32], within: &mut Vec<f32>, frequency: &mut Vec<f32>) {
    let frames = f0.len();
    let within = take(within, TINY_HOP);
    let frequency = take(frequency, TINY_HOP);
    let mut steps: i64 = 0;
    for i in 0..frames {
        let low = musl::logf(f0[i].max(1.0));
        let high = musl::logf(f0[(i + 1).min(frames - 1)].max(1.0));
        let mut sum = 0.0f32;
        for j in 0..TINY_HOP {
            let ramp = j as f32 / TINY_HOP as f32;
            let fr = exp(low * (1.0 - ramp) + high * ramp);
            frequency[j] = fr;
            sum += fr / RATE;
            within[j] = sum;
        }
        let start = (steps % PHASE_STEPS) as f32 / PHASE_STEPS as f32;
        let whole = within[TINY_HOP - 1];
        steps += ((whole - whole.floor()) * PHASE_STEPS as f32).round_ties_even() as i64;
        let o = &mut out[i * TINY_HOP..(i + 1) * TINY_HOP];
        for j in 0..TINY_HOP {
            let cycles = within[j] + start;
            let theta = 6.283_185_5_f32 * (cycles - cycles.floor());
            let fr = frequency[j];
            let harmonics = (LIMIT / fr).max(1.0);
            let k = harmonics.floor();
            let denominator = 2.0 * libm::sinf(theta / 2.0);
            let core = if denominator.abs() < 1e-6 {
                k
            } else {
                libm::sinf((k + 0.5) * theta) / denominator - 0.5
            };
            let wave = core + (harmonics - k) * libm::cosf((k + 1.0) * theta);
            o[j] = wave * (2.0 / harmonics).sqrt();
        }
    }
}

/// Standard normal noise from a fixed seed (xorshift32 and Box-Muller in float64).
fn gaussian(out: &mut [f32], seed: u32) {
    let mut s: u32 = seed ^ 0x9e37_79b9;
    if s == 0 {
        s = 1;
    }
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s >> 8
    };
    for pair in out.chunks_mut(2) {
        let u1 = (next() as f64 + 1.0) / 16_777_217.0;
        let u2 = next() as f64 / 16_777_216.0;
        let radius = (-2.0 * musl::log(u1)).sqrt();
        pair[0] = (radius * libm::cos(2.0 * core::f64::consts::PI * u2)) as f32;
        if pair.len() > 1 {
            pair[1] = (radius * libm::sin(2.0 * core::f64::consts::PI * u2)) as f32;
        }
    }
}
