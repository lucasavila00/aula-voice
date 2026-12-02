// musl's sinf and cosf in JavaScript (src/math/sinf.c, cosf.c, __sindf.c, __cosdf.c, __rem_pio2f.c).
// musl computes them in float64 and rounds once, so JavaScript's float64 arithmetic gives the same
// bits. ONNX Runtime's Sin and Cos in WebAssembly, the libm crate of the Rust engine and
// AssemblyScript's Mathf are the same code. Only |x| < 2^28 pi / 2 is supported (the engine's angles
// are far smaller).

const f = Math.fround;
const scratch = new DataView(new ArrayBuffer(4));
const bits = (x: number) => (scratch.setFloat32(0, x), scratch.getUint32(0));

const S1 = -0x15555554cbac77 * 2 ** -55, S2 = 0x111110896efbb2 * 2 ** -59, S3 = -0x1a00f9e2cae774 * 2 ** -65,
  S4 = 0x16cd878c3b46a7 * 2 ** -71;
const C0 = -0x1ffffffd0c5e81 * 2 ** -54, C1 = 0x155553e1053a42 * 2 ** -57, C2 = -0x16c087e80f1e27 * 2 ** -62,
  C3 = 0x199342e0ee5069 * 2 ** -68;
const PIO2 = [0, 1 * (Math.PI / 2), 2 * (Math.PI / 2), 3 * (Math.PI / 2), 4 * (Math.PI / 2)];
const TOINT = 1.5 / Number.EPSILON, INVPIO2 = 6.36619772367581382433e-01, PIO2_1 = 1.57079631090164184570e+00,
  PIO2_1T = 1.58932547735281966916e-08;

function sindf(x: number): number {
  const z = x * x, w = z * z, r = S3 + z * S4, s = z * x;
  return f((x + s * (S1 + z * S2)) + s * w * r);
}

function cosdf(x: number): number {
  const z = x * x, w = z * z, r = C2 + z * C3;
  return f(((1.0 + z * C0) + w * C1) + (w * z) * r);
}

function remPio2f(x: number): [number, number] {
  if ((bits(x) & 0x7fffffff) >= 0x4dc90fdb) throw new Error("musl.ts: |x| is too large");
  const fn = x * INVPIO2 + TOINT - TOINT;
  return [fn | 0, x - fn * PIO2_1 - fn * PIO2_1T];
}

/** musl sinf of a float32 value. */
export function sinf(x: number): number {
  x = f(x);
  const ix = bits(x) & 0x7fffffff, sign = bits(x) >>> 31;
  if (ix <= 0x3f490fda) return ix < 0x39800000 ? x : sindf(x);
  if (ix <= 0x407b53d1) {
    if (ix <= 0x4016cbe3) return sign ? -cosdf(x + PIO2[1]) : cosdf(x - PIO2[1]);
    return sindf(sign ? -(x + PIO2[2]) : -(x - PIO2[2]));
  }
  if (ix <= 0x40e231d5) {
    if (ix <= 0x40afeddf) return sign ? cosdf(x + PIO2[3]) : -cosdf(x - PIO2[3]);
    return sindf(sign ? x + PIO2[4] : x - PIO2[4]);
  }
  if (ix >= 0x7f800000) return x - x;
  const [n, y] = remPio2f(x);
  switch (n & 3) {
    case 0: return sindf(y);
    case 1: return cosdf(y);
    case 2: return sindf(-y);
    default: return -cosdf(y);
  }
}

/** musl cosf of a float32 value. */
export function cosf(x: number): number {
  x = f(x);
  const ix = bits(x) & 0x7fffffff, sign = bits(x) >>> 31;
  if (ix <= 0x3f490fda) return ix < 0x39800000 ? 1 : cosdf(x);
  if (ix <= 0x407b53d1) {
    if (ix > 0x4016cbe3) return -cosdf(sign ? x + PIO2[2] : x - PIO2[2]);
    return sign ? sindf(x + PIO2[1]) : sindf(PIO2[1] - x);
  }
  if (ix <= 0x40e231d5) {
    if (ix > 0x40afeddf) return cosdf(sign ? x + PIO2[4] : x - PIO2[4]);
    return sign ? sindf(-x - PIO2[3]) : sindf(x - PIO2[3]);
  }
  if (ix >= 0x7f800000) return x - x;
  const [n, y] = remPio2f(x);
  switch (n & 3) {
    case 0: return cosdf(y);
    case 1: return sindf(-y);
    case 2: return -cosdf(y);
    default: return sindf(y);
  }
}
