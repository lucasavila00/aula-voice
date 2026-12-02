// Fast Fourier transforms: a mixed-radix (2, 3, 4, 5) Stockham FFT of complex data, and real
// transforms of even length on top of it. Complex data is interleaved: re, im, re, im, ...
//
// A plan is a block of memory: [size, factor count, 8 factors, the roots of the complex FFT (size
// complex values), the roots of the real transform (size + 1 complex values)]. A real transform of
// length 2M uses the complex FFT of length M.

import { floats, scratch, take } from "./memory";

const MAX_FACTORS = 8;
const ROOTS = 4 + 4 * MAX_FACTORS;      // byte offset of the roots in a plan

/** A plan for real transforms of length `length` (even, with M = length / 2 made of 2, 3 and 5). */
export function realPlan(length: i32): usize {
  const m = length >> 1;
  const plan = take(<usize>(ROOTS + 8 * m + 8 * (m + 1)));
  store<i32>(plan, m);
  let rest = m;
  let count = 0;
  while (rest > 1) {
    const r = rest % 4 == 0 ? 4 : rest % 2 == 0 ? 2 : rest % 3 == 0 ? 3 : rest % 5 == 0 ? 5 : 0;
    if (r == 0 || count == MAX_FACTORS) unreachable();
    store<i32>(plan + 8 + (<usize>count << 2), r);
    rest /= r;
    count++;
  }
  store<i32>(plan, count, 4);
  const roots = plan + ROOTS;
  for (let k = 0; k < m; k++) {
    const angle = -2 * Math.PI * <f64>k / <f64>m;
    store<f32>(roots + (<usize>k << 3), <f32>Math.cos(angle));
    store<f32>(roots + (<usize>k << 3), <f32>Math.sin(angle), 4);
  }
  const twiddles = roots + (<usize>m << 3);
  for (let k = 0; k <= m; k++) {
    const angle = -2 * Math.PI * <f64>k / <f64>length;
    store<f32>(twiddles + (<usize>k << 3), <f32>Math.cos(angle));
    store<f32>(twiddles + (<usize>k << 3), <f32>Math.sin(angle), 4);
  }
  return plan;
}

const C3: f32 = -0.5;                       // cos(2 pi / 3)
const S3: f32 = 0.8660254037844386;         // sin(2 pi / 3)
const C51: f32 = 0.30901699437494745;       // cos(2 pi / 5)
const C52: f32 = -0.8090169943749475;       // cos(4 pi / 5)
const S51: f32 = 0.9510565162951535;        // sin(2 pi / 5)
const S52: f32 = 0.5877852522924731;        // sin(4 pi / 5)

/** The forward complex FFT (sign -1, no scaling) of `plan`'s size, from `a`; `b` is work space of the
 * same size. Returns the buffer that holds the result (`a` or `b`). */
export function fft(plan: usize, a: usize, b: usize): usize {
  const m = load<i32>(plan);
  const count = load<i32>(plan, 4);
  const roots = plan + ROOTS;
  let src = a;
  let dst = b;
  let ns = 1;
  for (let s = 0; s < count; s++) {
    const r = load<i32>(plan + 8 + (<usize>s << 2));
    const groups = m / r;
    const step = m / (ns * r);       // root index step for one unit of (j % ns)
    for (let j = 0; j < groups; j++) {
      const k = j % ns;
      const out = (j - k) * r + k;
      // Load and twiddle.
      const t = k * step;
      if (r == 4) {
        let x0r = load<f32>(src + (<usize>j << 3)), x0i = load<f32>(src + (<usize>j << 3), 4);
        let p = src + (<usize>(j + groups) << 3);
        let wr = load<f32>(roots + (<usize>t << 3)), wi = load<f32>(roots + (<usize>t << 3), 4);
        let vr = load<f32>(p), vi = load<f32>(p, 4);
        const x1r = vr * wr - vi * wi, x1i = vr * wi + vi * wr;
        p = src + (<usize>(j + 2 * groups) << 3);
        wr = load<f32>(roots + (<usize>(2 * t) << 3)); wi = load<f32>(roots + (<usize>(2 * t) << 3), 4);
        vr = load<f32>(p); vi = load<f32>(p, 4);
        const x2r = vr * wr - vi * wi, x2i = vr * wi + vi * wr;
        p = src + (<usize>(j + 3 * groups) << 3);
        wr = load<f32>(roots + (<usize>(3 * t) << 3)); wi = load<f32>(roots + (<usize>(3 * t) << 3), 4);
        vr = load<f32>(p); vi = load<f32>(p, 4);
        const x3r = vr * wr - vi * wi, x3i = vr * wi + vi * wr;
        const t0r = x0r + x2r, t0i = x0i + x2i, t1r = x0r - x2r, t1i = x0i - x2i;
        const t2r = x1r + x3r, t2i = x1i + x3i, t3r = x1r - x3r, t3i = x1i - x3i;
        const o = dst + (<usize>out << 3);
        const st = <usize>ns << 3;
        store<f32>(o, t0r + t2r); store<f32>(o, t0i + t2i, 4);
        store<f32>(o + st, t1r + t3i); store<f32>(o + st, t1i - t3r, 4);
        store<f32>(o + 2 * st, t0r - t2r); store<f32>(o + 2 * st, t0i - t2i, 4);
        store<f32>(o + 3 * st, t1r - t3i); store<f32>(o + 3 * st, t1i + t3r, 4);
      } else if (r == 2) {
        const x0r = load<f32>(src + (<usize>j << 3)), x0i = load<f32>(src + (<usize>j << 3), 4);
        const p = src + (<usize>(j + groups) << 3);
        const wr = load<f32>(roots + (<usize>t << 3)), wi = load<f32>(roots + (<usize>t << 3), 4);
        const vr = load<f32>(p), vi = load<f32>(p, 4);
        const x1r = vr * wr - vi * wi, x1i = vr * wi + vi * wr;
        const o = dst + (<usize>out << 3);
        const st = <usize>ns << 3;
        store<f32>(o, x0r + x1r); store<f32>(o, x0i + x1i, 4);
        store<f32>(o + st, x0r - x1r); store<f32>(o + st, x0i - x1i, 4);
      } else if (r == 3) {
        const x0r = load<f32>(src + (<usize>j << 3)), x0i = load<f32>(src + (<usize>j << 3), 4);
        let p = src + (<usize>(j + groups) << 3);
        let wr = load<f32>(roots + (<usize>t << 3)), wi = load<f32>(roots + (<usize>t << 3), 4);
        let vr = load<f32>(p), vi = load<f32>(p, 4);
        const x1r = vr * wr - vi * wi, x1i = vr * wi + vi * wr;
        p = src + (<usize>(j + 2 * groups) << 3);
        wr = load<f32>(roots + (<usize>(2 * t) << 3)); wi = load<f32>(roots + (<usize>(2 * t) << 3), 4);
        vr = load<f32>(p); vi = load<f32>(p, 4);
        const x2r = vr * wr - vi * wi, x2i = vr * wi + vi * wr;
        const sr = x1r + x2r, si = x1i + x2i, dr = x1r - x2r, di = x1i - x2i;
        const mr = x0r + C3 * sr, mi = x0i + C3 * si;
        const o = dst + (<usize>out << 3);
        const st = <usize>ns << 3;
        store<f32>(o, x0r + sr); store<f32>(o, x0i + si, 4);
        // X1 = m - i S3 d, X2 = m + i S3 d
        store<f32>(o + st, mr + S3 * di); store<f32>(o + st, mi - S3 * dr, 4);
        store<f32>(o + 2 * st, mr - S3 * di); store<f32>(o + 2 * st, mi + S3 * dr, 4);
      } else {
        // r == 5
        const x0r = load<f32>(src + (<usize>j << 3)), x0i = load<f32>(src + (<usize>j << 3), 4);
        let p = src + (<usize>(j + groups) << 3);
        let wr = load<f32>(roots + (<usize>t << 3)), wi = load<f32>(roots + (<usize>t << 3), 4);
        let vr = load<f32>(p), vi = load<f32>(p, 4);
        const x1r = vr * wr - vi * wi, x1i = vr * wi + vi * wr;
        p = src + (<usize>(j + 2 * groups) << 3);
        wr = load<f32>(roots + (<usize>(2 * t) << 3)); wi = load<f32>(roots + (<usize>(2 * t) << 3), 4);
        vr = load<f32>(p); vi = load<f32>(p, 4);
        const x2r = vr * wr - vi * wi, x2i = vr * wi + vi * wr;
        p = src + (<usize>(j + 3 * groups) << 3);
        wr = load<f32>(roots + (<usize>(3 * t) << 3)); wi = load<f32>(roots + (<usize>(3 * t) << 3), 4);
        vr = load<f32>(p); vi = load<f32>(p, 4);
        const x3r = vr * wr - vi * wi, x3i = vr * wi + vi * wr;
        p = src + (<usize>(j + 4 * groups) << 3);
        wr = load<f32>(roots + (<usize>(4 * t) << 3)); wi = load<f32>(roots + (<usize>(4 * t) << 3), 4);
        vr = load<f32>(p); vi = load<f32>(p, 4);
        const x4r = vr * wr - vi * wi, x4i = vr * wi + vi * wr;
        const s1r = x1r + x4r, s1i = x1i + x4i, d1r = x1r - x4r, d1i = x1i - x4i;
        const s2r = x2r + x3r, s2i = x2i + x3i, d2r = x2r - x3r, d2i = x2i - x3i;
        const a1r = x0r + C51 * s1r + C52 * s2r, a1i = x0i + C51 * s1i + C52 * s2i;
        const a2r = x0r + C52 * s1r + C51 * s2r, a2i = x0i + C52 * s1i + C51 * s2i;
        const b1r = S51 * d1r + S52 * d2r, b1i = S51 * d1i + S52 * d2i;
        const b2r = S52 * d1r - S51 * d2r, b2i = S52 * d1i - S51 * d2i;
        const o = dst + (<usize>out << 3);
        const st = <usize>ns << 3;
        store<f32>(o, x0r + s1r + s2r); store<f32>(o, x0i + s1i + s2i, 4);
        // X1 = a1 - i b1, X4 = a1 + i b1, X2 = a2 - i b2, X3 = a2 + i b2
        store<f32>(o + st, a1r + b1i); store<f32>(o + st, a1i - b1r, 4);
        store<f32>(o + 4 * st, a1r - b1i); store<f32>(o + 4 * st, a1i + b1r, 4);
        store<f32>(o + 2 * st, a2r + b2i); store<f32>(o + 2 * st, a2i - b2r, 4);
        store<f32>(o + 3 * st, a2r - b2i); store<f32>(o + 3 * st, a2i + b2r, 4);
      }
    }
    ns *= r;
    const swap = src;
    src = dst;
    dst = swap;
  }
  return src;
}

/** The work space of the real transforms of a plan: two complex buffers of size M. */
export function realWork(plan: usize): usize {
  return floats(4 * load<i32>(plan));
}

/** rfft: `x` (2M reals) to `out` (M + 1 complex values). `work` from `realWork`. */
export function rfft(plan: usize, x: usize, out: usize, work: usize): void {
  const m = load<i32>(plan);
  const a = work;
  const b = work + (<usize>m << 3);
  memory.copy(a, x, <usize>m << 3);           // z[n] = x[2n] + i x[2n + 1]
  const z = fft(plan, a, b);
  const twiddles = plan + ROOTS + (<usize>m << 3);
  for (let k = 0; k <= m; k++) {
    const p = z + (<usize>(k == m ? 0 : k) << 3);
    const q = z + (<usize>(k == 0 ? 0 : m - k) << 3);
    const zr = load<f32>(p), zi = load<f32>(p, 4);
    const cr = load<f32>(q), ci = -load<f32>(q, 4);       // conj(Z[M - k])
    const er = <f32>0.5 * (zr + cr), ei = <f32>0.5 * (zi + ci);
    // O = (Z - C) / (2i) = -i (Z - C) / 2
    const or = <f32>0.5 * (zi - ci), oi = <f32>-0.5 * (zr - cr);
    const wr = load<f32>(twiddles + (<usize>k << 3)), wi = load<f32>(twiddles + (<usize>k << 3), 4);
    store<f32>(out + (<usize>k << 3), er + (wr * or - wi * oi));
    store<f32>(out + (<usize>k << 3), ei + (wr * oi + wi * or), 4);
  }
}

/** irfft: `spectrum` (M + 1 complex values) to `out` (2M reals), scaled by 1 / (2M) as numpy's irfft.
 * The imaginary parts of bins 0 and M are taken as zero. */
export function irfft(plan: usize, spectrum: usize, out: usize, work: usize): void {
  const m = load<i32>(plan);
  const a = work;
  const b = work + (<usize>m << 3);
  const twiddles = plan + ROOTS + (<usize>m << 3);
  const lastRe = load<f32>(spectrum + (<usize>m << 3));
  for (let k = 0; k < m; k++) {
    const p = spectrum + (<usize>k << 3);
    const xr = load<f32>(p);
    const xi: f32 = k == 0 ? 0 : load<f32>(p, 4);
    let cr: f32, ci: f32;          // conj(X[M - k])
    if (k == 0) { cr = lastRe; ci = 0; } else {
      const q = spectrum + (<usize>(m - k) << 3);
      cr = load<f32>(q); ci = -load<f32>(q, 4);
    }
    const er = <f32>0.5 * (xr + cr), ei = <f32>0.5 * (xi + ci);
    const dr = <f32>0.5 * (xr - cr), di = <f32>0.5 * (xi - ci);
    // O = D * conj(W^k)
    const wr = load<f32>(twiddles + (<usize>k << 3)), wi = -load<f32>(twiddles + (<usize>k << 3), 4);
    const or = dr * wr - di * wi, oi = dr * wi + di * wr;
    // Z = E + i O, conjugated for the inverse by a forward FFT
    store<f32>(a + (<usize>k << 3), er - oi);
    store<f32>(a + (<usize>k << 3), -(ei + or), 4);
  }
  const z = fft(plan, a, b);
  const scale: f32 = 1 / <f32>m;
  for (let k = 0; k < m; k++) {
    store<f32>(out + (<usize>k << 3), load<f32>(z + (<usize>k << 3)) * scale);
    store<f32>(out + (<usize>k << 3), -load<f32>(z + (<usize>k << 3), 4) * scale, 4);
  }
}

/** Test hooks: a plan and a buffer of its size, for the unit tests of the transforms. */
export function testPlan(length: i32): usize {
  return realPlan(length);
}

export function testBuffer(count: i32): usize {
  return scratch(count);
}
