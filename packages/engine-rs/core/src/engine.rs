//! The public API: [`Engine::new`], [`Engine::speak`] and [`Engine::durations`].

use crate::model::{Model, Scratch};
use crate::weights::{CHANNELS, Kind, Weights};

/// The sample rate of the audio, in Hz.
pub const SAMPLE_RATE: u32 = 24_000;
/// The most tokens in one call.
pub const MAX_TOKENS: usize = 10_000;
/// The most frames in one call (tiny-voca: about 530 s of audio; the student: 625 s).
pub const MAX_FRAMES: usize = 50_000;

/// An error: bad input or a bad weight file. The message says what is wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    message: String,
}

impl Error {
    pub(crate) fn new(message: impl Into<String>) -> Error {
        Error { message: message.into() }
    }

    /// The message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// The options of a call. `Options::default()` gives the defaults.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// tiny-voca: the stress of each token (0, 1 or 2). Required for tiny-voca; the student does not
    /// use it.
    pub stress: Option<&'a [u8]>,
    /// The voice. Default: 1 for tiny-voca (M2), 0 for the student.
    pub voice: Option<u32>,
    /// 1 is as predicted; larger is faster. From 0.25 to 4. Default 1.
    pub speed: f32,
    /// tiny-voca: added to the log pitch. Default 0.
    pub pitch_shift: f32,
    /// tiny-voca: scales the pitch around its mean. Default 1.
    pub pitch_range: f32,
    /// tiny-voca: the seed of the source noise. Default 0.
    pub seed: u32,
    /// The frames of each token, in place of the predicted ones.
    pub durations: Option<&'a [u32]>,
    /// tiny-voca: the source noise [frames * 256], in place of the seeded noise. Get the frame count
    /// from [`Engine::durations`] first.
    pub noise: Option<&'a [f32]>,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            stress: None,
            voice: None,
            speed: 1.0,
            pitch_shift: 0.0,
            pitch_range: 1.0,
            seed: 0,
            durations: None,
            noise: None,
        }
    }
}

/// The output of [`Engine::speak`].
#[derive(Clone, Debug, PartialEq)]
pub struct Speech {
    /// The audio at [`SAMPLE_RATE`]: the sum of the durations times [`Engine::hop`] samples.
    pub audio: Vec<f32>,
    /// The frames of each token.
    pub durations: Vec<u32>,
}

/// The output of [`Engine::encode`].
#[derive(Clone, Debug, PartialEq)]
pub struct Encoding {
    /// The encoder output [tokens, 192].
    pub encoder: Vec<f32>,
    /// The duration logits [tokens, outputs]: 2 outputs for tiny-voca (frames, presence), 1 for the
    /// student.
    pub logits: Vec<f32>,
}

/// An engine: one model and its work space. It keeps no state between calls except the work space
/// (it grows to the longest input, then stays), so every call gives the same bytes for the same input.
pub struct Engine {
    model: Model,
    scratch: Scratch,
}

/// The checked input of a call.
struct Call<'a> {
    stress: Vec<u8>,
    voice: usize,
    given: Option<&'a [u32]>,
}

impl Engine {
    /// An engine from the bytes of a weight file ("AVW1", written by aula_voice.engine_weights). The
    /// file is checked: its
    /// header, the names and shapes of its tensors, its size and its values.
    pub fn new(weight_file: &[u8]) -> Result<Engine, Error> {
        let weights = Weights::read(weight_file)?;
        Ok(Engine {
            model: Model::new(weights, cfg!(feature = "parity")),
            scratch: Scratch::default(),
        })
    }

    /// The model of the weight file.
    pub fn kind(&self) -> Kind {
        self.model.kind
    }

    /// Samples a frame: 256 for tiny-voca, 300 for the student.
    pub fn hop(&self) -> usize {
        self.model.hop()
    }

    /// The token ids are below this.
    pub fn vocab(&self) -> usize {
        self.model.vocab
    }

    /// The voices are below this.
    pub fn voices(&self) -> usize {
        self.model.voices
    }

    /// The bytes that the engine holds: the weights and the work space.
    pub fn memory_bytes(&self) -> usize {
        self.model.weight_bytes() + self.scratch.bytes()
    }

    /// Whether the engine does the student's inverse DFT as a matrix product, as ONNX Runtime does
    /// (the `parity` feature), or with an FFT (the default).
    pub fn parity(&self) -> bool {
        self.model.parity()
    }

    /// Chooses the inverse DFT of the student (see [`Engine::parity`]). For tests: the default comes
    /// from the `parity` feature.
    #[doc(hidden)]
    pub fn set_parity(&mut self, parity: bool) {
        self.model.set_parity(parity);
    }

    fn check<'a>(&self, ids: &[u32], o: &Options<'a>) -> Result<Call<'a>, Error> {
        if ids.is_empty() {
            return Err(Error::new("no tokens"));
        }
        if ids.len() > MAX_TOKENS {
            return Err(Error::new(format!(
                "too many tokens: {}; the limit is {MAX_TOKENS}",
                ids.len()
            )));
        }
        let vocab = self.model.vocab;
        if let Some((i, id)) = ids.iter().enumerate().find(|&(_, &id)| id as usize >= vocab) {
            return Err(Error::new(format!(
                "token id {id} (at {i}) is out of range: the ids are below {vocab}"
            )));
        }
        let tiny = self.model.kind == Kind::TinyVoca;
        let stress = match (tiny, o.stress) {
            (true, None) => return Err(Error::new("tiny-voca needs the stress of each token")),
            (true, Some(s)) if s.len() != ids.len() => {
                return Err(Error::new(format!(
                    "{} stress values for {} tokens",
                    s.len(),
                    ids.len()
                )));
            }
            (true, Some(s)) => {
                if let Some((i, v)) = s.iter().enumerate().find(|&(_, &v)| v > 2) {
                    return Err(Error::new(format!(
                        "stress {v} (at {i}) is out of range: it is 0, 1 or 2"
                    )));
                }
                s.to_vec()
            }
            (false, _) => Vec::new(),
        };
        let voice = o.voice.unwrap_or(if tiny { 1 } else { 0 }) as usize;
        if voice >= self.model.voices {
            return Err(Error::new(format!(
                "no voice {voice}: the voices are below {}",
                self.model.voices
            )));
        }
        if !(o.speed.is_finite() && (0.25..=4.0).contains(&o.speed)) {
            return Err(Error::new(format!(
                "speed {} is out of range: it is from 0.25 to 4",
                o.speed
            )));
        }
        if !o.pitch_shift.is_finite() {
            return Err(Error::new("the pitch shift is not a finite number"));
        }
        if !o.pitch_range.is_finite() {
            return Err(Error::new("the pitch range is not a finite number"));
        }
        if let Some(d) = o.durations {
            if d.len() != ids.len() {
                return Err(Error::new(format!("{} durations for {} tokens", d.len(), ids.len())));
            }
            frame_count(d)?;
        }
        Ok(Call { stress, voice, given: o.durations })
    }

    /// The frames of each token, without the audio. A token can have 0 frames (tiny-voca: a token
    /// that is not a phone).
    pub fn durations(&mut self, ids: &[u32], o: &Options) -> Result<Vec<u32>, Error> {
        let call = self.check(ids, o)?;
        self.model.encode(ids, &call.stress, call.voice, &mut self.scratch);
        Ok(match call.given {
            Some(d) => d.to_vec(),
            None => self.model.durations(ids, &self.scratch.logits, o.speed),
        })
    }

    /// The audio and the frames of each token.
    pub fn speak(&mut self, ids: &[u32], o: &Options) -> Result<Speech, Error> {
        let durations = self.durations(ids, o)?;
        let call = self.check(ids, o)?;
        let frames = frame_count(&durations)?;
        if frames == 0 {
            return Err(Error::new("the utterance has no frames"));
        }
        let noise = match (self.model.kind, o.noise) {
            (Kind::TinyVoca, Some(n)) if n.len() != frames * self.hop() => {
                return Err(Error::new(format!(
                    "the noise has {} samples; it needs {}",
                    n.len(),
                    frames * self.hop()
                )));
            }
            (Kind::TinyVoca, n) => n,
            (Kind::Student, _) => None,
        };
        let audio = self.model.audio(
            ids,
            &durations,
            call.voice,
            o.pitch_shift,
            o.pitch_range,
            noise,
            o.seed,
            &mut self.scratch,
        );
        Ok(Speech { audio, durations })
    }

    /// The encoder output and the duration logits, for tests that compare the engine with ONNX
    /// Runtime stage by stage.
    pub fn encode(&mut self, ids: &[u32], o: &Options) -> Result<Encoding, Error> {
        let call = self.check(ids, o)?;
        self.model.encode(ids, &call.stress, call.voice, &mut self.scratch);
        Ok(Encoding {
            encoder: self.scratch.hidden[..ids.len() * CHANNELS].to_vec(),
            logits: self.scratch.logits[..ids.len() * self.model.outputs()].to_vec(),
        })
    }
}

/// The sum of the durations, if it is at most [`MAX_FRAMES`].
fn frame_count(durations: &[u32]) -> Result<usize, Error> {
    let total = durations.iter().map(|&d| d as u64).sum::<u64>();
    if total > MAX_FRAMES as u64 {
        return Err(Error::new(format!("too many frames: {total}; the limit is {MAX_FRAMES}")));
    }
    Ok(total as usize)
}
