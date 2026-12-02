// Vector math on four floats (WebAssembly SIMD128).

// @ts-ignore: decorator
@inline export function exp4(x: v128): v128 {
  // Cephes expf: x = n ln 2 + r, |r| <= ln 2 / 2, exp(r) by a polynomial, 2^n from the exponent bits.
  x = f32x4.min(f32x4.max(x, f32x4.splat(-87.3)), f32x4.splat(88.7));
  const n = f32x4.nearest(f32x4.mul(x, f32x4.splat(1.44269504088896341)));
  let r = f32x4.sub(x, f32x4.mul(n, f32x4.splat(0.693359375)));
  r = f32x4.sub(r, f32x4.mul(n, f32x4.splat(-2.12194440e-4)));
  let p = f32x4.splat(1.9875691500e-4);
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(1.3981999507e-3));
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(8.3334519073e-3));
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(4.1665795894e-2));
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(1.6666665459e-1));
  p = f32x4.add(f32x4.mul(p, r), f32x4.splat(5.0000001201e-1));
  p = f32x4.add(f32x4.add(f32x4.mul(f32x4.mul(p, r), r), r), f32x4.splat(1));
  const scale = i32x4.shl(i32x4.add(i32x4.trunc_sat_f32x4_s(n), i32x4.splat(127)), 23);
  return f32x4.mul(p, scale);
}

/** The exact GELU, x * (1 + erf(x / sqrt 2)) / 2. erf by Abramowitz and Stegun 7.1.26 (error below
 * 1.5e-7). For x < 0 the term 1 + erf is computed as erfc(|z|), without a cancellation. */
// @ts-ignore: decorator
@inline export function gelu4(x: v128): v128 {
  const z = f32x4.abs(f32x4.mul(x, f32x4.splat(0.70710678118654752)));
  const t = f32x4.div(f32x4.splat(1), f32x4.add(f32x4.splat(1), f32x4.mul(z, f32x4.splat(0.3275911))));
  let p = f32x4.splat(1.061405429);
  p = f32x4.add(f32x4.mul(p, t), f32x4.splat(-1.453152027));
  p = f32x4.add(f32x4.mul(p, t), f32x4.splat(1.421413741));
  p = f32x4.add(f32x4.mul(p, t), f32x4.splat(-0.284496736));
  p = f32x4.add(f32x4.mul(p, t), f32x4.splat(0.254829592));
  p = f32x4.mul(p, t);
  const erfc = f32x4.mul(p, exp4(f32x4.neg(f32x4.mul(z, z))));   // erfc(|z|)
  // x >= 0: 1 + erf = 2 - erfc; x < 0: 1 + erf = erfc.
  const negative = f32x4.lt(x, f32x4.splat(0));
  const onePlusErf = v128.bitselect(erfc, f32x4.sub(f32x4.splat(2), erfc), negative);
  return f32x4.mul(f32x4.mul(x, f32x4.splat(0.5)), onePlusErf);
}

/** GELU on `count` floats at `p`, in place. */
export function gelu(p: usize, count: i32): void {
  let i = 0;
  for (; i + 4 <= count; i += 4) {
    const at = p + (<usize>i << 2);
    v128.store(at, gelu4(v128.load(at)));
  }
  for (; i < count; i++) {
    const at = p + (<usize>i << 2);
    store<f32>(at, f32x4.extract_lane(gelu4(f32x4.splat(load<f32>(at))), 0));
  }
}

/** The sum of the four lanes. */
// @ts-ignore: decorator
@inline export function sum4(v: v128): f32 {
  return (f32x4.extract_lane(v, 0) + f32x4.extract_lane(v, 1)) + (f32x4.extract_lane(v, 2) + f32x4.extract_lane(v, 3));
}

/** The largest of the four lanes. */
// @ts-ignore: decorator
@inline export function max4(v: v128): f32 {
  return max(max(f32x4.extract_lane(v, 0), f32x4.extract_lane(v, 1)), max(f32x4.extract_lane(v, 2), f32x4.extract_lane(v, 3)));
}
