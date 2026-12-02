//! The work memory: one buffer for each role. A buffer grows to the longest input, then it is used
//! again; it never shrinks. Kernels take raw pointers to these buffers.

pub mod slot {
    pub const ROTARY: usize = 0;
    pub const STACK_H: usize = 1;
    pub const STACK_QKV: usize = 2;
    pub const STACK_INNER: usize = 3;
    pub const ATT_Q: usize = 4;
    pub const ATT_OUT: usize = 5;
    pub const ATT_K: usize = 6;
    pub const ATT_V: usize = 7;
    pub const ATT_S: usize = 8;
    pub const PRED_A: usize = 9;
    pub const PRED_B: usize = 10;
    pub const EMBED: usize = 11;
    pub const HIDDEN: usize = 12;
    pub const DURATION_OUT: usize = 13;
    pub const FEATURES: usize = 14;
    pub const FRAMES: usize = 15;
    pub const PROSODY: usize = 16;
    pub const PROSODY_HIDDEN: usize = 17;
    pub const VOICED: usize = 18;
    pub const CONDITION: usize = 19;
    pub const PITCH: usize = 20;
    pub const ACOUSTIC: usize = 21;
    pub const F0: usize = 22;
    pub const NOISE: usize = 23;
    pub const AUDIO: usize = 24;
    pub const HARMONIC: usize = 25;
    pub const NOISE_PARAMS: usize = 26;
    pub const SOURCE: usize = 27;
    pub const WITHIN: usize = 28;
    pub const FREQUENCY: usize = 29;
    pub const FFT_WORK: usize = 30;
    pub const CEPSTRUM: usize = 31;
    pub const RESPONSE: usize = 32;
    pub const SEGMENT: usize = 33;
    pub const SPECTRUM: usize = 34;
    pub const WAVE: usize = 35;
    pub const ENVELOPE: usize = 36;
    pub const HEAD_INPUT: usize = 37;
    pub const HEAD_X: usize = 38;
    pub const HEAD_Y: usize = 39;
    pub const HEAD_INNER: usize = 40;
    pub const HEAD_UPDATE: usize = 41;
    pub const HEAD_OUT: usize = 42;
    pub const COUNT: usize = 43;
}

pub struct Work {
    buffers: Vec<Vec<f32>>,
}

impl Default for Work {
    fn default() -> Self {
        Work { buffers: (0..slot::COUNT).map(|_| Vec::new()).collect() }
    }
}

impl Work {
    /// A buffer of at least `len` floats (16 more, so a vector load at the end stays inside). Its
    /// values are those of the last use: the caller writes before it reads.
    pub fn buf(&mut self, slot: usize, len: usize) -> *mut f32 {
        let b = &mut self.buffers[slot];
        if b.len() < len + 16 {
            b.resize(len + 16, 0.0);
        }
        b.as_mut_ptr()
    }

    /// A buffer of `len` zeros.
    pub fn zeros(&mut self, slot: usize, len: usize) -> *mut f32 {
        let p = self.buf(slot, len);
        unsafe { core::ptr::write_bytes(p, 0, len) };
        p
    }

    /// The floats of all buffers.
    pub fn floats(&self) -> usize {
        self.buffers.iter().map(|b| b.capacity()).sum()
    }
}
