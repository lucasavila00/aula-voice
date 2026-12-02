//! Exp, the softmax's exp and erf as ONNX Runtime's MLAS computes them (onnxruntime 1.31.1), step by
//! step in float32. packages/engine/test/parity/reference.ts has the same steps.
//!
//! Each function computes all of its branches and then selects, so the compiler can run four or
//! eight values at once.

use crate::simd::V4;

const LOG2E: f32 = core::f64::consts::LOG2_E as f32;
const SHIFT: f32 = 12_582_912.0;
const LN2_HI: f32 = -6.931_457_52e-1_f64 as f32;
const LN2_LO: f32 = -1.428_606_77e-6_f64 as f32;

/// The float of 1.`fraction` (24 bits, the last one 0) times 2^`exponent`.
const fn hex(fraction: u32, exponent: i32) -> f32 {
    f32::from_bits((((exponent + 127) as u32) << 23) | (fraction >> 1))
}

const P: [f32; 5] = [
    hex(0x694000, -10),
    hex(0x125edc, -7),
    hex(0x555b5a, -5),
    hex(0x555450, -3),
    hex(0xfffff6, -2),
];

#[inline(always)]
fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn min(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// MlasComputeExp: the Exp op.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let v = min(88.776_262_664_795_f64 as f32, max(-103.972_084_045_4_f64 as f32, x));
    let biased = v * LOG2E + SHIFT;
    let m = biased - SHIFT;
    let r = m * LN2_HI + v;
    let r = m * LN2_LO + r;
    let e = (biased.to_bits() as i32).wrapping_shl(23);
    let normal = e.clamp(0xc100_0000_u32 as i32, 0x3f80_0000);
    let overflow = f32::from_bits(e.wrapping_sub(normal).wrapping_add(0x3f80_0000) as u32);
    let normal = f32::from_bits(normal.wrapping_add(0x3f80_0000) as u32);
    let mut p = P[0];
    p = p * r + P[1];
    p = p * r + P[2];
    p = p * r + P[3];
    p = p * r + P[4];
    p = p * r + 1.0;
    p = p * (r * overflow) + overflow;
    p * normal
}

/// The exp of MLAS's softmax (inputs are at most 0).
#[inline(always)]
pub fn softmax_exp(x: f32) -> f32 {
    let v = max(-88.376_262_664_794_9_f64 as f32, x);
    let biased = v * LOG2E + SHIFT;
    let m = biased - SHIFT;
    let r = m * LN2_HI + v;
    let r = m * LN2_LO + r;
    let mut p = P[0];
    p = p * r + P[1];
    p = p * r + P[2];
    p = p * r + P[3];
    p = p * r + P[4];
    p = p * r + 1.0;
    p = p * r + 1.0;
    p * f32::from_bits((biased.to_bits() as i32).wrapping_shl(23).wrapping_add(0x3f80_0000) as u32)
}

/// `softmax_exp` of four values.
#[inline(always)]
pub fn softmax_exp4(x: V4) -> V4 {
    let c = V4::splat;
    let v = x.max(c(-88.376_262_664_794_9_f64 as f32));
    let biased = v.mul(c(LOG2E)).add(c(SHIFT));
    let m = biased.sub(c(SHIFT));
    let r = m.mul(c(LN2_HI)).add(v);
    let r = m.mul(c(LN2_LO)).add(r);
    let mut p = c(P[0]);
    for k in [P[1], P[2], P[3], P[4], 1.0, 1.0] {
        p = p.mul(r).add(c(k));
    }
    p.mul(biased.biased_pow2())
}

/// 2^q for a whole q from -128 to 127, exactly: 2^(q + 2) / 4 (2^-127 and 2^-128 are subnormal, and
/// exact).
#[inline(always)]
fn exp2_whole(q: f32) -> f32 {
    f32::from_bits((((q as i32) + 129) as u32) << 23) * 0.25
}

/// MlasComputeErf.
#[inline(always)]
pub fn erf(x: f32) -> f32 {
    let a = min(3.925, x.abs());
    // |x| <= 0.921875.
    let s = a * a;
    let mut small = -5.991_049_69e-4_f64 as f32;
    for c in
        [4.993_395_88e-3_f64, -2.676_673_42e-2, 1.128_180_25e-1, -3.761_248_59e-1, 1.283_791_51e-1]
    {
        small = small * s + c as f32;
    }
    small = small * a + a;
    // Larger: 1 - exp(-b).
    let mut b = 1.729_489_30e-5_f64 as f32;
    for c in [
        -3.832_086_80e-4_f64,
        3.883_934_35e-3,
        -2.425_456_05e-2,
        1.067_778_47e-1,
        6.348_466_87e-1,
        1.287_175_12e-1,
    ] {
        b = b * a + c as f32;
    }
    b = b * a + a;
    let z = max(-b, -88.376_262_664_794_9_f64 as f32);
    let q = z * LOG2E + SHIFT;
    let q = q - SHIFT;
    let g = q * LN2_HI + z;
    let g = q * LN2_LO + g;
    let mut y = 1.383_198_08e-3_f64 as f32;
    for c in [8.375_500_33e-3_f64, 4.166_895_15e-2, 1.666_644_66e-1, 4.999_998_51e-1, 1.0, 1.0] {
        y = y * g + c as f32;
    }
    let large = 1.0 - y * exp2_whole(q);
    let r = if a <= 0.921_875 { small } else { large };
    if x.is_sign_negative() { -r } else { r }
}

/// erf of four values: the same steps as `erf`.
#[inline(always)]
fn erf4(x: V4) -> V4 {
    let c = V4::splat;
    let a = c(3.925).min(x.abs());
    let s = a.mul(a);
    let mut small = c(-5.991_049_69e-4_f64 as f32);
    for k in
        [4.993_395_88e-3_f64, -2.676_673_42e-2, 1.128_180_25e-1, -3.761_248_59e-1, 1.283_791_51e-1]
    {
        small = small.mul(s).add(c(k as f32));
    }
    small = small.mul(a).add(a);
    let mut b = c(1.729_489_30e-5_f64 as f32);
    for k in [
        -3.832_086_80e-4_f64,
        3.883_934_35e-3,
        -2.425_456_05e-2,
        1.067_778_47e-1,
        6.348_466_87e-1,
        1.287_175_12e-1,
    ] {
        b = b.mul(a).add(c(k as f32));
    }
    b = b.mul(a).add(a);
    let z = b.neg().max(c(-88.376_262_664_794_9_f64 as f32));
    let q = z.mul(c(LOG2E)).add(c(SHIFT)).sub(c(SHIFT));
    let g = q.mul(c(LN2_HI)).add(z);
    let g = q.mul(c(LN2_LO)).add(g);
    let mut y = c(1.383_198_08e-3_f64 as f32);
    for k in [8.375_500_33e-3_f64, 4.166_895_15e-2, 1.666_644_66e-1, 4.999_998_51e-1, 1.0, 1.0] {
        y = y.mul(g).add(c(k as f32));
    }
    let large = c(1.0).sub(y.mul(q.exp2_whole()));
    a.at_most(c(0.921_875), small, large).flip_sign(x)
}

/// GELU as the graphs have it (Div, Erf, Add, Mul, Mul), in place.
pub fn gelu(x: &mut [f32]) {
    const ROOT2: f32 = 1.414_213_538_169_860_8_f64 as f32;
    let mut chunks = x.chunks_exact_mut(4);
    for chunk in &mut chunks {
        let v = V4::load((&*chunk).try_into().unwrap());
        let y = v.mul(erf4(v.div(V4::splat(ROOT2))).add(V4::splat(1.0))).mul(V4::splat(0.5));
        chunk.copy_from_slice(&y.array());
    }
    for v in chunks.into_remainder() {
        *v = (*v * (erf(*v / ROOT2) + 1.0)) * 0.5;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_of_four_is_erf() {
        let mut x = 1.0f32;
        for i in 0..100_000 {
            x = f32::from_bits(0x3000_0000 + i * 9973);
            for v in [x, -x] {
                assert_eq!(erf4(V4::splat(v)).array()[0].to_bits(), erf(v).to_bits(), "{v}");
            }
        }
        assert_eq!(erf4(V4::splat(-0.0)).array()[0].to_bits(), erf(-0.0).to_bits());
        let _ = x;
    }

    #[test]
    fn softmax_exp_of_four_is_softmax_exp() {
        for i in 0..200_000u32 {
            let x = -f32::from_bits(i.wrapping_mul(21_474)).abs();
            let x = if x.is_nan() { -1.0 } else { x };
            assert_eq!(
                softmax_exp4(V4::splat(x)).array()[0].to_bits(),
                softmax_exp(x).to_bits(),
                "{x}"
            );
        }
    }

    #[test]
    fn constants() {
        assert_eq!(P[4].to_bits(), 0x3EFF_FFFB);
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(softmax_exp(0.0), 1.0);
        assert_eq!(erf(0.0), 0.0);
        assert!((exp(1.0) - core::f32::consts::E).abs() < 1e-6);
        assert!((erf(1.0) - 0.842_700_8).abs() < 1e-6);
        assert!((erf(-2.0) + 0.995_322_3).abs() < 1e-6);
        assert_eq!(exp2_whole(-128.0), f32::from_bits(0x0020_0000));
    }
}
