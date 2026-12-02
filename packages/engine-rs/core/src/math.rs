//! Vector math, with the same operations in the same order as the AssemblyScript engine
//! (packages/engine/assembly/math.ts), so both give the same bytes.

use crate::simd::F4;

/// Cephes expf: x = n ln 2 + r, exp(r) by a polynomial, 2^n from the exponent bits.
#[inline(always)]
pub fn exp4(x: F4) -> F4 {
    let x = x.max(F4::splat(-87.3)).min(F4::splat(88.7));
    let n = x.mul(F4::splat(1.44269504088896341)).nearest();
    let r = x.sub(n.mul(F4::splat(0.693359375)));
    let r = r.sub(n.mul(F4::splat(-2.12194440e-4)));
    let mut p = F4::splat(1.9875691500e-4);
    p = p.mul(r).add(F4::splat(1.3981999507e-3));
    p = p.mul(r).add(F4::splat(8.3334519073e-3));
    p = p.mul(r).add(F4::splat(4.1665795894e-2));
    p = p.mul(r).add(F4::splat(1.6666665459e-1));
    p = p.mul(r).add(F4::splat(5.0000001201e-1));
    p = p.mul(r).mul(r).add(r).add(F4::splat(1.0));
    p.mul(n.exp2_whole())
}

/// exp4 of one float (lane 0).
#[inline(always)]
pub fn exp1(x: f32) -> f32 {
    exp4(F4::splat(x)).lanes()[0]
}

/// The exact GELU with erf by Abramowitz and Stegun 7.1.26 (as math.ts `gelu4`).
#[inline(always)]
pub fn gelu4(x: F4) -> F4 {
    let z = x.mul(F4::splat(0.70710678118654752)).abs();
    let t = F4::splat(1.0).div(F4::splat(1.0).add(z.mul(F4::splat(0.3275911))));
    let mut p = F4::splat(1.061405429);
    p = p.mul(t).add(F4::splat(-1.453152027));
    p = p.mul(t).add(F4::splat(1.421413741));
    p = p.mul(t).add(F4::splat(-0.284496736));
    p = p.mul(t).add(F4::splat(0.254829592));
    p = p.mul(t);
    let erfc = p.mul(exp4(z.mul(z).neg()));
    let one_plus_erf = x.select_negative(erfc, F4::splat(2.0).sub(erfc));
    x.mul(F4::splat(0.5)).mul(one_plus_erf)
}

/// GELU in place.
pub fn gelu(x: &mut [f32]) {
    let n = x.len();
    let p = x.as_mut_ptr();
    let mut i = 0;
    unsafe {
        while i + 4 <= n {
            gelu4(F4::load(p.add(i))).store(p.add(i));
            i += 4;
        }
        while i < n {
            *p.add(i) = gelu4(F4::splat(*p.add(i))).lanes()[0];
            i += 1;
        }
    }
}
