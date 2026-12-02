//! The WebAssembly build of the engine: a plain C ABI over [`aula_voice_engine::Engine`] for the
//! TypeScript wrapper (src/engine.ts). It holds no model logic: it moves bytes in and out.
//!
//! The calls:
//!
//! 1. `input(bytes)` gives a buffer for the weight file; then `load(bytes)` makes the engine.
//! 2. For each call, `args(tokens, noise)` gives a buffer of u32: ids [tokens], stress [tokens],
//!    durations [tokens], then the noise [noise] as f32 bits. The flags say which parts count.
//! 3. `speak`, `durations` or `encode` run the call. Each returns 0 (done) or 1 (an error).
//! 4. `output()` and `output_length()` give the result (f32 or u32 values); after an error, `error()`
//!    and `error_length()` give the message (UTF-8).
//!
//! The only unsafe code is `#[unsafe(no_mangle)]` on the exports (the core crate has none).

#![allow(unsafe_code)]

use aula_voice_engine::{Engine, Kind, Options};
use std::cell::RefCell;

#[derive(Default)]
struct State {
    engine: Option<Engine>,
    input: Vec<u8>,
    args: Vec<u32>,
    output: Vec<u32>,
    error: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with(|s| f(&mut s.borrow_mut()))
}

/// A buffer of `bytes` for the weight file. Returns its address.
#[unsafe(no_mangle)]
pub extern "C" fn input(bytes: usize) -> usize {
    with(|s| {
        s.input = vec![0; bytes];
        s.input.as_ptr() as usize
    })
}

/// Makes the engine from the weight file in the input buffer. Returns 0, or 1 on an error.
#[unsafe(no_mangle)]
pub extern "C" fn load() -> u32 {
    with(|s| {
        let file = core::mem::take(&mut s.input);
        match Engine::new(&file) {
            Ok(engine) => {
                s.engine = Some(engine);
                0
            }
            Err(e) => fail(s, e.message()),
        }
    })
}

fn fail(s: &mut State, message: &str) -> u32 {
    s.error = message.as_bytes().to_vec();
    1
}

/// 0 for tiny-voca, 1 for the student.
#[unsafe(no_mangle)]
pub extern "C" fn kind() -> u32 {
    with(|s| match s.engine.as_ref().map(Engine::kind) {
        Some(Kind::TinyVoca) => 0,
        _ => 1,
    })
}

/// Samples a frame.
#[unsafe(no_mangle)]
pub extern "C" fn hop() -> u32 {
    with(|s| s.engine.as_ref().map_or(0, |e| e.hop() as u32))
}

/// 1 if this is the parity build (see the core crate).
#[unsafe(no_mangle)]
pub extern "C" fn parity() -> u32 {
    with(|s| s.engine.as_ref().is_some_and(Engine::parity) as u32)
}

/// A buffer for the arguments of a call: ids, stress and durations [tokens] each, then the noise.
#[unsafe(no_mangle)]
pub extern "C" fn args(tokens: usize, noise: usize) -> usize {
    with(|s| {
        s.args.clear();
        s.args.resize(3 * tokens + noise, 0);
        s.args.as_ptr() as usize
    })
}

/// The flags of a call.
const STRESS: u32 = 1;
const DURATIONS: u32 = 2;
const NOISE: u32 = 4;
const VOICE: u32 = 8;

/// A call of the engine that gives the durations and fills the output.
type Call = fn(&mut Engine, &[u32], &Options) -> Result<Vec<u32>, String>;

fn run(
    tokens: usize,
    flags: u32,
    voice: u32,
    speed: f32,
    pitch_shift: f32,
    pitch_range: f32,
    seed: u32,
    what: Call,
) -> u32 {
    with(|s| {
        let State { engine, args, output, error, .. } = s;
        let Some(engine) = engine.as_mut() else {
            *error = b"no engine: call load first".to_vec();
            return 1;
        };
        if args.len() < 3 * tokens {
            *error = b"the arguments are shorter than the tokens".to_vec();
            return 1;
        }
        let (ids, rest) = args.split_at(tokens);
        let stress: Vec<u8> = rest[..tokens].iter().map(|&v| v.min(255) as u8).collect();
        let durations = &rest[tokens..2 * tokens];
        let noise: Vec<f32> = rest[2 * tokens..].iter().map(|&b| f32::from_bits(b)).collect();
        let options = Options {
            stress: (flags & STRESS != 0).then_some(&stress[..]),
            voice: (flags & VOICE != 0).then_some(voice),
            speed,
            pitch_shift,
            pitch_range,
            seed,
            durations: (flags & DURATIONS != 0).then_some(durations),
            noise: (flags & NOISE != 0).then_some(&noise[..]),
        };
        match what(engine, ids, &options) {
            Ok(values) => {
                *output = values;
                0
            }
            Err(message) => {
                *error = message.into_bytes();
                1
            }
        }
    })
}

fn bits(values: &[f32]) -> impl Iterator<Item = u32> + '_ {
    values.iter().map(|v| v.to_bits())
}

/// The audio and the durations: the output is the durations [tokens] (u32), then the audio (f32).
#[unsafe(no_mangle)]
pub extern "C" fn speak(
    tokens: usize,
    flags: u32,
    voice: u32,
    speed: f32,
    pitch_shift: f32,
    pitch_range: f32,
    seed: u32,
) -> u32 {
    run(tokens, flags, voice, speed, pitch_shift, pitch_range, seed, |e, ids, o| {
        let speech = e.speak(ids, o).map_err(|e| e.to_string())?;
        Ok(speech.durations.iter().copied().chain(bits(&speech.audio)).collect())
    })
}

/// The durations [tokens] (u32).
#[unsafe(no_mangle)]
pub extern "C" fn durations(tokens: usize, flags: u32, voice: u32, speed: f32) -> u32 {
    run(tokens, flags, voice, speed, 0.0, 1.0, 0, |e, ids, o| {
        e.durations(ids, o).map_err(|e| e.to_string())
    })
}

/// The encoder output [tokens, 192], then the duration logits [tokens, outputs] (f32).
#[unsafe(no_mangle)]
pub extern "C" fn encode(tokens: usize, flags: u32, voice: u32) -> u32 {
    run(tokens, flags, voice, 1.0, 0.0, 1.0, 0, |e, ids, o| {
        let encoding = e.encode(ids, o).map_err(|e| e.to_string())?;
        Ok(bits(&encoding.encoder).chain(bits(&encoding.logits)).collect())
    })
}

/// The address of the output.
#[unsafe(no_mangle)]
pub extern "C" fn output() -> usize {
    with(|s| s.output.as_ptr() as usize)
}

/// The values of the output.
#[unsafe(no_mangle)]
pub extern "C" fn output_length() -> usize {
    with(|s| s.output.len())
}

/// The address of the error message.
#[unsafe(no_mangle)]
pub extern "C" fn error() -> usize {
    with(|s| s.error.as_ptr() as usize)
}

/// The bytes of the error message.
#[unsafe(no_mangle)]
pub extern "C" fn error_length() -> usize {
    with(|s| s.error.len())
}

/// The bytes that the engine holds (weights and work space).
#[unsafe(no_mangle)]
pub extern "C" fn memory_bytes() -> usize {
    with(|s| s.engine.as_ref().map_or(0, Engine::memory_bytes))
}
