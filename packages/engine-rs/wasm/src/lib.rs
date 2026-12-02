//! The WebAssembly entry points: the same exports as the AssemblyScript engine, so the same
//! JavaScript wrapper (packages/engine/src/engine.ts) drives both. A plain C ABI, no wasm-bindgen.
//!
//!   alloc(bytes)                      lasting memory (the weights and their pointer table)
//!   bind(kind, table, blocks)         the model: kind 0 is tiny-voca, 1 the student
//!   begin(count)                      where to write token ids, stress and given durations (i32 x 3)
//!   durations(voice, speed, given)    the number of frames
//!   durationsPointer()                the durations (i32 [count])
//!   noise()                           tiny-voca: the noise buffer [frames * 256]
//!   audio(voice, shift, range, noiseGiven, seed)   the audio pointer (frames * hop samples)

use crate::model::{tensor_count, Call, Kind, Model};
use crate::work::Work;

struct State {
    model: Model,
    call: Call,
    work: Work,
    inputs: Vec<i32>,
    noise: Vec<f32>,
}

static mut STATE: Option<State> = None;

#[allow(static_mut_refs)]
fn state() -> &'static mut State {
    unsafe { STATE.as_mut().expect("bind first") }
}

#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    let layout = std::alloc::Layout::from_size_align(bytes.max(16), 16).unwrap();
    unsafe { std::alloc::alloc_zeroed(layout) }
}

#[no_mangle]
pub unsafe extern "C" fn bind(kind: i32, table: *const u32, blocks: i32) {
    let kind = if kind == 0 { Kind::TinyVoca } else { Kind::Student };
    let count = tensor_count(kind, blocks as usize);
    let w = (0..count).map(|i| *table.add(i) as usize as *const f32).collect();
    STATE = Some(State { model: Model::new(kind, w, 0, 0, blocks as usize), call: Call::default(), work: Work::default(),
        inputs: Vec::new(), noise: Vec::new() });
}

#[no_mangle]
pub extern "C" fn hop() -> i32 {
    state().model.hop() as i32
}

#[no_mangle]
pub extern "C" fn begin(count: i32) -> *mut i32 {
    let s = state();
    s.inputs.clear();
    s.inputs.resize(3 * count as usize, 0);
    s.inputs.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn durations(voice: i32, speed: f32, given: i32) -> i32 {
    let s = state();
    let count = s.inputs.len() / 3;
    s.call.tokens = s.inputs[..count].to_vec();
    s.call.stress = s.inputs[count..2 * count].to_vec();
    s.call.given = s.inputs[2 * count..].to_vec();
    s.noise.clear();
    s.model.durations(&mut s.call, voice as usize, speed, given != 0, &mut s.work) as i32
}

#[no_mangle]
pub extern "C" fn durationsPointer() -> *const i32 {
    state().call.durations.as_ptr()
}

#[no_mangle]
pub extern "C" fn noise() -> *mut f32 {
    let s = state();
    s.noise.resize(s.call.total * s.model.hop(), 0.0);
    s.noise.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn audio(_voice: i32, pitch_shift: f32, pitch_range: f32, noise_given: i32, seed: u32) -> *const f32 {
    let s = state();
    let noise = if noise_given != 0 { Some(&s.noise[..]) } else { None };
    s.model.audio(&mut s.call, pitch_shift, pitch_range, noise, seed, &mut s.work)
}
