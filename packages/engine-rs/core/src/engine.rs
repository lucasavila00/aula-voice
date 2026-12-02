//! The native API: the same as the JavaScript wrapper of the WebAssembly engines
//! (packages/engine/src/engine.ts): `Engine::new(weight file)`, `speak` and `durations`.

use crate::model::{tensor_count, Call, Kind, Model};
use crate::work::Work;

/// The options of a call (as `SpeakOptions` of engine.ts).
#[derive(Clone, Debug, Default)]
pub struct SpeakOptions {
    /// tiny-voca: the stress of each token (0, 1 or 2).
    pub stress: Option<Vec<i32>>,
    /// The voice (default: 1 for tiny-voca, M2; 0 for the student).
    pub voice: Option<usize>,
    /// 1 is as predicted; larger is faster (default 1).
    pub speed: Option<f32>,
    pub pitch_shift: f32,
    /// Default 1.
    pub pitch_range: Option<f32>,
    pub seed: u32,
    /// Frames of each token to use in place of the predicted ones.
    pub durations: Option<Vec<i32>>,
}

pub struct Speech {
    pub audio: Vec<f32>,
    /// Frames of each token, of `hop` samples.
    pub durations: Vec<i32>,
}

pub struct Engine {
    pub kind: Kind,
    pub hop: usize,
    pub vocab: usize,
    pub voices: usize,
    model: Model,
    call: Call,
    work: Work,
    /// The weights, as float32, each tensor at a 16-byte boundary. `model` points into it.
    _data: Vec<f32>,
}

/// The names of the tensors of a weight file, in order (as engine.ts `tensorNames`).
pub fn tensor_names(kind: Kind, head_blocks: usize) -> Vec<String> {
    let stack = |prefix: &str, layers: usize| {
        let mut names = Vec::new();
        for b in 0..layers {
            for part in ["norm1.weight", "norm1.bias", "attention.qkv.weight", "attention.qkv.bias", "attention.out.weight",
                "attention.out.bias", "norm2.weight", "norm2.bias", "depthwise.weight", "depthwise.bias", "expand.weight",
                "expand.bias", "project.weight", "project.bias"] {
                names.push(format!("{prefix}.blocks.{b}.{part}"));
            }
        }
        names.push(format!("{prefix}.norm.weight"));
        names.push(format!("{prefix}.norm.bias"));
        names
    };
    let s = |x: &str| x.to_string();
    let predictor: Vec<String> = ["conv1.weight", "conv1.bias", "norm1.weight", "norm1.bias", "conv2.weight", "conv2.bias",
        "norm2.weight", "norm2.bias", "out.weight", "out.bias"].iter().map(|p| format!("model.duration.{p}")).collect();
    let mut frames = vec![s("model.frame_voices.weight"), s("model.frame_position.weight"), s("model.frame_position.bias")];
    frames.extend(stack("model.prosody_stack", 2));
    frames.extend([s("model.prosody_head.weight"), s("model.prosody_head.bias"), s("model.prosody_projection.weight"),
        s("model.prosody_projection.bias")]);
    frames.extend(stack("model.acoustic_stack", 5));
    let mut names = vec![s("model.tokens.weight")];
    match kind {
        Kind::TinyVoca => {
            names.extend([s("model.stress.weight"), s("model.voices.weight")]);
            names.extend(stack("model.encoder", 4));
            names.extend(predictor);
            names.extend(frames);
            names.extend(["model.vocoder.harmonic.weight", "model.vocoder.harmonic.bias", "model.vocoder.noise.weight",
                "model.vocoder.noise.bias", "phone_tokens", "vowel_tokens"].map(s));
        }
        Kind::Student => {
            names.push(s("model.voices.weight"));
            names.extend(stack("model.encoder", 4));
            names.extend(predictor);
            names.extend(frames);
            names.extend(["model.head.embed.weight", "model.head.embed.bias", "model.head.norm_in.weight",
                "model.head.norm_in.bias"].map(s));
            for b in 0..head_blocks {
                for part in ["depthwise.weight", "depthwise.bias", "norm.weight", "norm.bias", "expand.weight", "expand.bias",
                    "project.weight", "project.bias", "gamma"] {
                    names.push(format!("model.head.blocks.{b}.{part}"));
                }
            }
            names.extend(["model.head.norm_out.weight", "model.head.norm_out.bias", "model.head.out.weight",
                "model.head.out.bias", "vowel_tokens"].map(s));
        }
    }
    names
}

fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f64 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let fraction = (bits & 0x3ff) as f64;
    (match exponent {
        0 => sign * fraction * 2f64.powi(-24),
        31 => if fraction != 0.0 { f64::NAN } else { sign * f64::INFINITY },
        _ => sign * (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15),
    }) as f32
}

impl Engine {
    /// An engine from the bytes of a weight file.
    pub fn new(file: &[u8]) -> Result<Engine, String> {
        if file.len() < 8 || &file[..4] != b"AVW1" {
            return Err("not an engine weight file".into());
        }
        let length = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
        let header: serde_json::Value =
            serde_json::from_slice(file.get(8..8 + length).ok_or("short file")?).map_err(|e| e.to_string())?;
        let kind = match header["kind"].as_str() {
            Some("tiny-voca") => Kind::TinyVoca,
            Some("student") => Kind::Student,
            other => return Err(format!("unknown kind {other:?}")),
        };
        let config = &header["config"];
        let number = |v: &serde_json::Value| v.as_u64().map(|n| n as usize);
        let vocab = number(&config["vocab"]).ok_or("no vocab")?;
        let voices = number(&config["voices"]).ok_or("no voices")?;
        let head_blocks = number(&config["head_blocks"]).unwrap_or(0);
        let f16 = header["dtype"].as_str() == Some("f16");
        let tensors = header["tensors"].as_array().ok_or("no tensors")?;
        let names: Vec<&str> = tensors.iter().map(|t| t[0].as_str().unwrap_or("")).collect();
        if names != tensor_names(kind, head_blocks).iter().map(|s| s.as_str()).collect::<Vec<_>>() {
            return Err("the weight file's tensors are not those of its kind".into());
        }
        let sizes: Vec<usize> = tensors
            .iter()
            .map(|t| t[1].as_array().map(|s| s.iter().map(|d| d.as_u64().unwrap_or(0) as usize).product()).unwrap_or(0))
            .collect();
        let padded: Vec<usize> = sizes.iter().map(|n| n.div_ceil(4) * 4).collect();
        let mut data = vec![0.0f32; padded.iter().sum::<usize>() + 4];
        let bytes_per = if f16 { 2 } else { 4 };
        let mut source = (8 + length).div_ceil(16) * 16;
        let mut target = 0;
        let mut offsets = Vec::new();
        for (i, &n) in sizes.iter().enumerate() {
            let bytes = file.get(source..source + n * bytes_per).ok_or("the weight file is too short")?;
            for j in 0..n {
                data[target + j] = if f16 {
                    half(u16::from_le_bytes([bytes[2 * j], bytes[2 * j + 1]]))
                } else {
                    f32::from_le_bytes(bytes[4 * j..4 * j + 4].try_into().unwrap())
                };
            }
            offsets.push(target);
            source += (n * bytes_per).div_ceil(16) * 16;
            target += padded[i];
        }
        if source != file.len() {
            return Err("the weight file has the wrong size".into());
        }
        let w: Vec<*const f32> = offsets.iter().map(|&o| unsafe { data.as_ptr().add(o) }).collect();
        if w.len() != tensor_count(kind, head_blocks) {
            return Err("the number of tensors".into());
        }
        let model = Model::new(kind, w, vocab, voices, head_blocks);
        Ok(Engine { kind, hop: model.hop(), vocab, voices, model, call: Call::default(), work: Work::default(), _data: data })
    }

    fn begin(&mut self, ids: &[i32], o: &SpeakOptions) -> Result<usize, String> {
        if ids.is_empty() {
            return Err("no tokens".into());
        }
        let voice = o.voice.unwrap_or(if self.kind == Kind::TinyVoca { 1 } else { 0 });
        if voice >= self.voices {
            return Err(format!("no voice {voice}"));
        }
        if let Some(&id) = ids.iter().find(|&&id| id < 0 || id as usize >= self.vocab) {
            return Err(format!("token id {id} is out of range"));
        }
        let stress = match (&o.stress, self.kind) {
            (Some(s), _) if s.len() == ids.len() => s.clone(),
            (None, Kind::Student) => vec![0; ids.len()],
            _ => return Err("tiny-voca needs the stress of each token".into()),
        };
        if self.kind == Kind::TinyVoca && stress.iter().any(|&s| !(0..=2).contains(&s)) {
            return Err("stress out of range".into());
        }
        if o.durations.as_ref().is_some_and(|d| d.len() != ids.len()) {
            return Err("one duration for each token".into());
        }
        let speed = o.speed.unwrap_or(1.0);
        if !(0.25..=4.0).contains(&speed) {
            return Err("speed must be between 0.25 and 4".into());
        }
        self.call.tokens = ids.to_vec();
        self.call.stress = stress;
        self.call.given = o.durations.clone().unwrap_or_else(|| vec![0; ids.len()]);
        let frames = self.model.durations(&mut self.call, voice, speed, o.durations.is_some(), &mut self.work);
        if frames < 1 {
            return Err("the utterance has no frames".into());
        }
        Ok(frames)
    }

    /// The frames of each token, without the audio.
    pub fn durations(&mut self, ids: &[i32], o: &SpeakOptions) -> Result<Vec<i32>, String> {
        self.begin(ids, o)?;
        Ok(self.call.durations.clone())
    }

    /// The audio and the durations. tiny-voca's noise comes from `o.seed`.
    pub fn speak(&mut self, ids: &[i32], o: &SpeakOptions) -> Result<Speech, String> {
        self.speak_with(ids, o, None::<fn(usize) -> Vec<f32>>)
    }

    /// `speak` with tiny-voca's noise [frames * 256] from `noise(frames)`.
    pub fn speak_with(&mut self, ids: &[i32], o: &SpeakOptions, noise: Option<impl FnOnce(usize) -> Vec<f32>>)
        -> Result<Speech, String> {
        let frames = self.begin(ids, o)?;
        let noise = noise.map(|f| f(frames));
        if let Some(n) = &noise {
            if n.len() != frames * self.hop {
                return Err(format!("the noise needs {} samples", frames * self.hop));
            }
        }
        let at = self.model.audio(&mut self.call, o.pitch_shift, o.pitch_range.unwrap_or(1.0), noise.as_deref(), o.seed,
            &mut self.work);
        let audio = unsafe { core::slice::from_raw_parts(at, frames * self.hop) }.to_vec();
        Ok(Speech { audio, durations: self.call.durations.clone() })
    }

    /// The bytes of work memory (it grows to the longest input, then stays).
    pub fn work_bytes(&self) -> usize {
        4 * self.work.floats()
    }
}
