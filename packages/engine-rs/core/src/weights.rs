//! The weight file (format "AVW1", written by aula_voice.engine_weights):
//!
//! ```text
//! "AVW1"  u32 header length (little endian)  JSON header  zero bytes to a multiple of 16
//! tensor 0 (f32 or f16, little endian)  zero bytes to a multiple of 16
//! tensor 1 ...
//! ```
//!
//! The header is `{"kind", "dtype", "config": {"vocab", "voices", "channels", "head_blocks"?},
//! "tensors": [[name, shape], ...]}`. The tensors must be those of the kind, in order, with the shapes
//! that the config gives. Layouts: linear [in, out], convolution [kernel, in, out], depthwise
//! convolution [kernel, channels].

use crate::Error;
use crate::json::{self, Value};

/// The model that a weight file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// tiny-voca: the source-filter head, 256 samples a frame.
    TinyVoca,
    /// The student: a ConvNeXt head and an inverse STFT, 300 samples a frame.
    Student,
}

impl Kind {
    /// The name in the weight file: "tiny-voca" or "student".
    pub fn name(self) -> &'static str {
        match self {
            Kind::TinyVoca => "tiny-voca",
            Kind::Student => "student",
        }
    }
}

/// The channels of the body.
pub const CHANNELS: usize = 192;
const FEEDFORWARD: usize = 640;
const PREDICTOR: usize = 128;
const HEAD: usize = 256;
const HEAD_INNER: usize = 768;
const BINS2: usize = 1202;
const MAX_HEAD_BLOCKS: usize = 64;
const MAX_VOCAB: usize = 1 << 16;
const MAX_VOICES: usize = 1 << 12;

/// The tensors of a weight file, as float32.
pub struct Weights {
    pub kind: Kind,
    pub vocab: usize,
    pub voices: usize,
    pub head_blocks: usize,
    pub tensors: Vec<Vec<f32>>,
}

/// The names and shapes of the tensors of a model, in the order of the weight file.
pub fn tensor_list(
    kind: Kind,
    vocab: usize,
    voices: usize,
    head_blocks: usize,
) -> Vec<(String, Vec<usize>)> {
    let c = CHANNELS;
    let mut list: Vec<(String, Vec<usize>)> = Vec::new();
    let mut add = |name: String, shape: &[usize]| list.push((name, shape.to_vec()));
    let stack = |add: &mut dyn FnMut(String, &[usize]), prefix: &str, layers: usize| {
        for b in 0..layers {
            let p = format!("{prefix}.blocks.{b}");
            add(format!("{p}.norm1.weight"), &[c]);
            add(format!("{p}.norm1.bias"), &[c]);
            add(format!("{p}.attention.qkv.weight"), &[c, 3 * c]);
            add(format!("{p}.attention.qkv.bias"), &[3 * c]);
            add(format!("{p}.attention.out.weight"), &[c, c]);
            add(format!("{p}.attention.out.bias"), &[c]);
            add(format!("{p}.norm2.weight"), &[c]);
            add(format!("{p}.norm2.bias"), &[c]);
            add(format!("{p}.depthwise.weight"), &[7, c]);
            add(format!("{p}.depthwise.bias"), &[c]);
            add(format!("{p}.expand.weight"), &[c, FEEDFORWARD]);
            add(format!("{p}.expand.bias"), &[FEEDFORWARD]);
            add(format!("{p}.project.weight"), &[FEEDFORWARD, c]);
            add(format!("{p}.project.bias"), &[c]);
        }
        add(format!("{prefix}.norm.weight"), &[c]);
        add(format!("{prefix}.norm.bias"), &[c]);
    };
    let s = |x: &str| x.to_string();
    let tiny = kind == Kind::TinyVoca;
    let outputs = if tiny { 2 } else { 1 };
    add(s("model.tokens.weight"), &[vocab, c]);
    if tiny {
        add(s("model.stress.weight"), &[3, c]);
    }
    add(s("model.voices.weight"), &[voices, c]);
    stack(&mut add, "model.encoder", 4);
    let p = PREDICTOR;
    for (name, shape) in [
        ("conv1.weight", vec![3, c, p]),
        ("conv1.bias", vec![p]),
        ("norm1.weight", vec![p]),
        ("norm1.bias", vec![p]),
        ("conv2.weight", vec![3, p, p]),
        ("conv2.bias", vec![p]),
        ("norm2.weight", vec![p]),
        ("norm2.bias", vec![p]),
        ("out.weight", vec![p, outputs]),
        ("out.bias", vec![outputs]),
    ] {
        add(format!("model.duration.{name}"), &shape);
    }
    add(s("model.frame_voices.weight"), &[voices, c]);
    add(s("model.frame_position.weight"), &[3, c]);
    add(s("model.frame_position.bias"), &[c]);
    stack(&mut add, "model.prosody_stack", 2);
    add(s("model.prosody_head.weight"), &[c, 3]);
    add(s("model.prosody_head.bias"), &[3]);
    add(s("model.prosody_projection.weight"), &[3, c]);
    add(s("model.prosody_projection.bias"), &[c]);
    stack(&mut add, "model.acoustic_stack", 5);
    if tiny {
        add(s("model.vocoder.harmonic.weight"), &[c, 98]);
        add(s("model.vocoder.harmonic.bias"), &[98]);
        add(s("model.vocoder.noise.weight"), &[c, 36]);
        add(s("model.vocoder.noise.bias"), &[36]);
        add(s("phone_tokens"), &[vocab]);
        add(s("vowel_tokens"), &[vocab]);
    } else {
        add(s("model.head.embed.weight"), &[7, c + 3, HEAD]);
        add(s("model.head.embed.bias"), &[HEAD]);
        add(s("model.head.norm_in.weight"), &[HEAD]);
        add(s("model.head.norm_in.bias"), &[HEAD]);
        for b in 0..head_blocks {
            let p = format!("model.head.blocks.{b}");
            add(format!("{p}.depthwise.weight"), &[7, HEAD]);
            add(format!("{p}.depthwise.bias"), &[HEAD]);
            add(format!("{p}.norm.weight"), &[HEAD]);
            add(format!("{p}.norm.bias"), &[HEAD]);
            add(format!("{p}.expand.weight"), &[HEAD, HEAD_INNER]);
            add(format!("{p}.expand.bias"), &[HEAD_INNER]);
            add(format!("{p}.project.weight"), &[HEAD_INNER, HEAD]);
            add(format!("{p}.project.bias"), &[HEAD]);
            add(format!("{p}.gamma"), &[HEAD]);
        }
        add(s("model.head.norm_out.weight"), &[HEAD]);
        add(s("model.head.norm_out.bias"), &[HEAD]);
        add(s("model.head.out.weight"), &[HEAD, BINS2]);
        add(s("model.head.out.bias"), &[BINS2]);
        add(s("vowel_tokens"), &[vocab]);
    }
    list
}

fn bad(message: impl Into<String>) -> Error {
    Error::new(format!("bad weight file: {}", message.into()))
}

/// fp16 bits to a float (exact).
fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let fraction = (bits & 0x3ff) as f32;
    match exponent {
        0 => sign * fraction * f32::from_bits(0x3380_0000), // 2^-24
        31 => {
            if fraction != 0.0 {
                f32::NAN
            } else {
                sign * f32::INFINITY
            }
        }
        _ => {
            sign * (1.0 + fraction / 1024.0) * f32::from_bits(((exponent - 15 + 127) as u32) << 23)
        }
    }
}

impl Weights {
    /// Reads and checks a weight file.
    pub fn read(file: &[u8]) -> Result<Weights, Error> {
        if file.len() < 4 || &file[..4] != b"AVW1" {
            return Err(Error::new("not an engine weight file (it does not start with \"AVW1\")"));
        }
        let length =
            file.get(4..8).ok_or_else(|| bad("the file is truncated in the header length"))?;
        let length = u32::from_le_bytes([length[0], length[1], length[2], length[3]]) as usize;
        let text = file.get(8..8 + length).ok_or_else(|| {
            bad(format!(
                "the header length is {length} bytes, but the file is truncated after {} bytes",
                file.len()
            ))
        })?;
        let header =
            json::parse(text).map_err(|e| bad(format!("the header is not valid JSON: {e}")))?;
        let kind = match header.get("kind").and_then(Value::as_str) {
            Some("tiny-voca") => Kind::TinyVoca,
            Some("student") => Kind::Student,
            other => {
                return Err(bad(format!(
                    "the header's kind is {other:?}, not \"tiny-voca\" or \"student\""
                )));
            }
        };
        let bytes_per = match header.get("dtype").and_then(Value::as_str) {
            Some("f32") => 4,
            Some("f16") => 2,
            other => {
                return Err(bad(format!(
                    "the header's dtype is {other:?}, not \"f32\" or \"f16\""
                )));
            }
        };
        let config = header.get("config").ok_or_else(|| bad("the header has no config"))?;
        let count = |key: &str, limit: usize| -> Result<usize, Error> {
            match config.get(key).and_then(Value::as_count) {
                Some(n) if (1..=limit).contains(&n) => Ok(n),
                _ => {
                    Err(bad(format!("the config's {key} must be a whole number from 1 to {limit}")))
                }
            }
        };
        let vocab = count("vocab", MAX_VOCAB)?;
        let voices = count("voices", MAX_VOICES)?;
        let channels = count("channels", 1 << 16)?;
        if channels != CHANNELS {
            return Err(bad(format!(
                "the config's channels is {channels}; the engine needs {CHANNELS}"
            )));
        }
        let head_blocks = match kind {
            Kind::TinyVoca => 0,
            Kind::Student => count("head_blocks", MAX_HEAD_BLOCKS)?,
        };
        let listed = header
            .get("tensors")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("the header has no tensor list"))?;
        let expected = tensor_list(kind, vocab, voices, head_blocks);
        if listed.len() != expected.len() {
            return Err(bad(format!(
                "{} tensors; {} has {}",
                listed.len(),
                kind.name(),
                expected.len()
            )));
        }
        for (item, (name, shape)) in listed.iter().zip(&expected) {
            let pair = item.as_array().unwrap_or(&[]);
            let got_name = pair.first().and_then(Value::as_str);
            if got_name != Some(name.as_str()) {
                return Err(bad(format!("the tensor {got_name:?} is in the place of \"{name}\"")));
            }
            let got_shape: Option<Vec<usize>> = pair
                .get(1)
                .and_then(Value::as_array)
                .map(|dims| dims.iter().map(|d| d.as_count().unwrap_or(usize::MAX)).collect());
            if got_shape.as_ref() != Some(shape) {
                return Err(bad(format!(
                    "the shape of \"{name}\" is {got_shape:?}; the config gives {shape:?}"
                )));
            }
        }
        let mut at = (8 + length).div_ceil(16) * 16;
        let mut tensors = Vec::with_capacity(expected.len());
        for (name, shape) in &expected {
            let n: usize = shape.iter().product();
            let bytes = file.get(at..at + n * bytes_per).ok_or_else(|| {
                bad(format!(
                    "the file is truncated in the tensor \"{name}\" ({} bytes)",
                    file.len()
                ))
            })?;
            let values: Vec<f32> = if bytes_per == 4 {
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect()
            } else {
                bytes.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect()
            };
            if values.iter().any(|v| !v.is_finite()) {
                return Err(bad(format!("the tensor \"{name}\" has a value that is not finite")));
            }
            tensors.push(values);
            at += (n * bytes_per).div_ceil(16) * 16;
        }
        if at != file.len() {
            return Err(bad(format!(
                "the size is {} bytes; the header gives {at} bytes",
                file.len()
            )));
        }
        Ok(Weights { kind, vocab, voices, head_blocks, tensors })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0x0001), f32::from_bits(0x3380_0000));
        assert_eq!(half(0x7bff), 65504.0);
        assert!(half(0x7c01).is_nan());
    }
}
