//! Four floats at once, in safe code: plain arrays that the compiler turns into SIMD (WebAssembly
//! SIMD128, SSE on x86_64). Each lane is computed alone with IEEE single precision and no fused
//! multiply-add, so every target gives the same bytes.

/// Four lanes of f32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct F4(pub [f32; 4]);

macro_rules! lanes {
    ($a:expr, $b:expr, $f:expr) => {
        F4([$f($a.0[0], $b.0[0]), $f($a.0[1], $b.0[1]), $f($a.0[2], $b.0[2]), $f($a.0[3], $b.0[3])])
    };
}

impl F4 {
    /// Four floats from `s[i..i + 4]`.
    #[inline(always)]
    pub fn load(s: &[f32], i: usize) -> F4 {
        F4(s[i..i + 4].try_into().unwrap())
    }
    /// Writes the lanes to `s[i..i + 4]`.
    #[inline(always)]
    pub fn store(self, s: &mut [f32], i: usize) {
        s[i..i + 4].copy_from_slice(&self.0);
    }
    /// The same value in every lane.
    #[inline(always)]
    pub fn splat(x: f32) -> F4 {
        F4([x; 4])
    }
    /// Zero in every lane.
    #[inline(always)]
    pub fn zero() -> F4 {
        F4([0.0; 4])
    }
    /// a + b.
    #[inline(always)]
    pub fn add(self, b: F4) -> F4 {
        lanes!(self, b, |x: f32, y: f32| x + y)
    }
    /// a - b.
    #[inline(always)]
    pub fn sub(self, b: F4) -> F4 {
        lanes!(self, b, |x: f32, y: f32| x - y)
    }
    /// a * b.
    #[inline(always)]
    pub fn mul(self, b: F4) -> F4 {
        lanes!(self, b, |x: f32, y: f32| x * y)
    }
    /// a / b.
    #[inline(always)]
    pub fn div(self, b: F4) -> F4 {
        lanes!(self, b, |x: f32, y: f32| x / y)
    }
    /// The larger of each pair (inputs are not NaN).
    #[inline(always)]
    pub fn max(self, b: F4) -> F4 {
        lanes!(self, b, fmax)
    }
    /// The smaller of each pair (inputs are not NaN).
    #[inline(always)]
    pub fn min(self, b: F4) -> F4 {
        lanes!(self, b, fmin)
    }
    /// |a|.
    #[inline(always)]
    pub fn abs(self) -> F4 {
        lanes!(self, self, |x: f32, _| x.abs())
    }
    /// -a.
    #[inline(always)]
    pub fn neg(self) -> F4 {
        lanes!(self, self, |x: f32, _| -x)
    }
    /// The nearest integer, ties to even.
    #[inline(always)]
    pub fn nearest(self) -> F4 {
        lanes!(self, self, |x: f32, _| x.round_ties_even())
    }
    /// 2^n for whole n from -127 to 128, by the exponent bits.
    #[inline(always)]
    pub fn exp2_whole(self) -> F4 {
        lanes!(self, self, |x: f32, _| f32::from_bits(((x as i32 + 127) << 23) as u32))
    }
    /// Lanes where self < 0 take `negative`, the others `otherwise`.
    #[inline(always)]
    pub fn select_negative(self, negative: F4, otherwise: F4) -> F4 {
        F4(core::array::from_fn(|i| if self.0[i] < 0.0 { negative.0[i] } else { otherwise.0[i] }))
    }
    /// The sum of the lanes, as (l0 + l1) + (l2 + l3).
    #[inline(always)]
    pub fn sum(self) -> f32 {
        (self.0[0] + self.0[1]) + (self.0[2] + self.0[3])
    }
    /// The largest lane, as max(max(l0, l1), max(l2, l3)).
    #[inline(always)]
    pub fn largest(self) -> f32 {
        fmax(fmax(self.0[0], self.0[1]), fmax(self.0[2], self.0[3]))
    }
}

/// The larger of two floats (not NaN).
#[inline(always)]
pub fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// The smaller of two floats (not NaN).
#[inline(always)]
pub fn fmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
