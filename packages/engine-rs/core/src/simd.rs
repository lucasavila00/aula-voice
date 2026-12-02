//! Four floats at once, in safe code: WebAssembly SIMD128, or plain arrays elsewhere (the compiler
//! makes SSE of them on x86_64; its intrinsics need unsafe code there).
//! Each lane is one IEEE float32 operation (no fused multiply-add), so every target gives the same
//! bytes. The compiler does not vectorize the matrix product's loop by itself, so it uses this.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    /// Four lanes of f32.
    #[derive(Clone, Copy)]
    pub struct V4(v128);

    impl V4 {
        #[inline(always)]
        pub fn load(a: &[f32; 4]) -> V4 {
            V4(f32x4(a[0], a[1], a[2], a[3]))
        }
        #[inline(always)]
        pub fn splat(x: f32) -> V4 {
            V4(f32x4_splat(x))
        }
        #[inline(always)]
        pub fn add(self, b: V4) -> V4 {
            V4(f32x4_add(self.0, b.0))
        }
        #[inline(always)]
        pub fn mul(self, b: V4) -> V4 {
            V4(f32x4_mul(self.0, b.0))
        }
        #[inline(always)]
        pub fn sub(self, b: V4) -> V4 {
            V4(f32x4_sub(self.0, b.0))
        }
        #[inline(always)]
        pub fn div(self, b: V4) -> V4 {
            V4(f32x4_div(self.0, b.0))
        }
        /// if b < self { b } else { self }.
        #[inline(always)]
        pub fn min(self, b: V4) -> V4 {
            V4(f32x4_pmin(self.0, b.0))
        }
        /// if self < b { b } else { self }.
        #[inline(always)]
        pub fn max(self, b: V4) -> V4 {
            V4(f32x4_pmax(self.0, b.0))
        }
        #[inline(always)]
        pub fn abs(self) -> V4 {
            V4(f32x4_abs(self.0))
        }
        #[inline(always)]
        pub fn neg(self) -> V4 {
            V4(f32x4_neg(self.0))
        }
        /// Lanes where self <= limit take `yes`, the others `no`.
        #[inline(always)]
        pub fn at_most(self, limit: V4, yes: V4, no: V4) -> V4 {
            V4(v128_bitselect(yes.0, no.0, f32x4_le(self.0, limit.0)))
        }
        /// self with the sign bit of `sign` flipped in (self XOR the sign bit of `sign`).
        #[inline(always)]
        pub fn flip_sign(self, sign: V4) -> V4 {
            V4(v128_xor(self.0, v128_and(sign.0, u32x4_splat(0x8000_0000))))
        }
        /// The float with the bits (bits of self << 23) + 0x3f80_0000 (2^m from MLAS's biased exponent).
        #[inline(always)]
        pub fn biased_pow2(self) -> V4 {
            V4(i32x4_add(i32x4_shl(self.0, 23), i32x4_splat(0x3f80_0000)))
        }
        /// 2^q for whole q from -128 to 0, exactly: 2^(q + 2) / 4.
        #[inline(always)]
        pub fn exp2_whole(self) -> V4 {
            let e = i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(self.0), i32x4_splat(129)), 23);
            V4(f32x4_mul(e, f32x4_splat(0.25)))
        }
        #[inline(always)]
        pub fn array(self) -> [f32; 4] {
            [
                f32x4_extract_lane::<0>(self.0),
                f32x4_extract_lane::<1>(self.0),
                f32x4_extract_lane::<2>(self.0),
                f32x4_extract_lane::<3>(self.0),
            ]
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod imp {
    /// Four lanes of f32.
    #[derive(Clone, Copy)]
    pub struct V4([f32; 4]);

    impl V4 {
        #[inline(always)]
        pub fn load(a: &[f32; 4]) -> V4 {
            V4(*a)
        }
        #[inline(always)]
        pub fn splat(x: f32) -> V4 {
            V4([x; 4])
        }
        #[inline(always)]
        pub fn add(self, b: V4) -> V4 {
            V4(core::array::from_fn(|i| self.0[i] + b.0[i]))
        }
        #[inline(always)]
        pub fn mul(self, b: V4) -> V4 {
            V4(core::array::from_fn(|i| self.0[i] * b.0[i]))
        }
        #[inline(always)]
        fn map(self, b: V4, f: impl Fn(f32, f32) -> f32) -> V4 {
            V4(core::array::from_fn(|i| f(self.0[i], b.0[i])))
        }
        #[inline(always)]
        pub fn sub(self, b: V4) -> V4 {
            self.map(b, |x, y| x - y)
        }
        #[inline(always)]
        pub fn div(self, b: V4) -> V4 {
            self.map(b, |x, y| x / y)
        }
        /// if b < self { b } else { self }.
        #[inline(always)]
        pub fn min(self, b: V4) -> V4 {
            self.map(b, |x, y| if y < x { y } else { x })
        }
        /// if self < b { b } else { self }.
        #[inline(always)]
        pub fn max(self, b: V4) -> V4 {
            self.map(b, |x, y| if x < y { y } else { x })
        }
        #[inline(always)]
        pub fn abs(self) -> V4 {
            self.map(self, |x, _| x.abs())
        }
        #[inline(always)]
        pub fn neg(self) -> V4 {
            self.map(self, |x, _| -x)
        }
        /// Lanes where self <= limit take `yes`, the others `no`.
        #[inline(always)]
        pub fn at_most(self, limit: V4, yes: V4, no: V4) -> V4 {
            V4(core::array::from_fn(|i| if self.0[i] <= limit.0[i] { yes.0[i] } else { no.0[i] }))
        }
        /// self with the sign bit of `sign` flipped in (self XOR the sign bit of `sign`).
        #[inline(always)]
        pub fn flip_sign(self, sign: V4) -> V4 {
            self.map(sign, |x, s| f32::from_bits(x.to_bits() ^ (s.to_bits() & 0x8000_0000)))
        }
        /// The float with the bits (bits of self << 23) + 0x3f80_0000 (2^m from MLAS's biased exponent).
        #[inline(always)]
        pub fn biased_pow2(self) -> V4 {
            self.map(self, |x, _| {
                f32::from_bits(
                    (x.to_bits() as i32).wrapping_shl(23).wrapping_add(0x3f80_0000) as u32
                )
            })
        }
        /// 2^q for whole q from -128 to 0, exactly: 2^(q + 2) / 4.
        #[inline(always)]
        pub fn exp2_whole(self) -> V4 {
            self.map(self, |q, _| f32::from_bits((((q as i32) + 129) as u32) << 23) * 0.25)
        }
        #[inline(always)]
        pub fn array(self) -> [f32; 4] {
            self.0
        }
    }
}

pub use imp::V4;

impl V4 {
    /// Zero in every lane.
    #[inline(always)]
    pub fn zero() -> V4 {
        V4::splat(0.0)
    }
}
