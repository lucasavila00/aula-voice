//! Fast Fourier transforms: the mixed-radix (2, 3, 4, 5) Stockham FFT and the real transforms of
//! packages/engine/assembly/fft.ts, with the same operations in the same order.

pub struct Plan {
    m: usize,
    factors: Vec<usize>,
    /// exp(-2 pi i k / m), k < m: interleaved re, im.
    roots: Vec<f32>,
    /// exp(-2 pi i k / 2m), k <= m.
    twiddles: Vec<f32>,
}

const C3: f32 = -0.5;
const S3: f32 = 0.8660254037844386;
const C51: f32 = 0.30901699437494745;
const C52: f32 = -0.8090169943749475;
const S51: f32 = 0.9510565162951535;
const S52: f32 = 0.5877852522924731;

impl Plan {
    /// A plan for real transforms of `length` (even; length / 2 made of 2, 3 and 5).
    pub fn new(length: usize) -> Plan {
        let m = length / 2;
        let mut factors = Vec::new();
        let mut rest = m;
        while rest > 1 {
            let r = if rest % 4 == 0 { 4 } else if rest % 2 == 0 { 2 } else if rest % 3 == 0 { 3 } else if rest % 5 == 0 { 5 } else {
                panic!("size {length} has a factor other than 2, 3 and 5")
            };
            factors.push(r);
            rest /= r;
        }
        let mut roots = vec![0.0f32; 2 * m];
        for k in 0..m {
            let angle = -2.0 * core::f64::consts::PI * k as f64 / m as f64;
            roots[2 * k] = libm::cos(angle) as f32;
            roots[2 * k + 1] = libm::sin(angle) as f32;
        }
        let mut twiddles = vec![0.0f32; 2 * (m + 1)];
        for k in 0..=m {
            let angle = -2.0 * core::f64::consts::PI * k as f64 / length as f64;
            twiddles[2 * k] = libm::cos(angle) as f32;
            twiddles[2 * k + 1] = libm::sin(angle) as f32;
        }
        Plan { m, factors, roots, twiddles }
    }

    /// The floats of work space that `rfft` and `irfft` need.
    pub fn work_size(&self) -> usize {
        4 * self.m
    }

    /// The forward complex FFT of size m from `a`; `b` is work space. Returns the buffer that holds
    /// the result.
    unsafe fn fft(&self, a: *mut f32, b: *mut f32) -> *mut f32 {
        let m = self.m;
        let roots = self.roots.as_ptr();
        let (mut src, mut dst) = (a, b);
        let mut ns = 1;
        let root = |i: usize| (*roots.add(2 * i), *roots.add(2 * i + 1));
        for &r in &self.factors {
            let groups = m / r;
            let step = m / (ns * r);
            for j in 0..groups {
                let k = j % ns;
                let out = (j - k) * r + k;
                let t = k * step;
                let x = |q: usize| (*src.add(2 * (j + q * groups)), *src.add(2 * (j + q * groups) + 1));
                let twiddled = |q: usize| {
                    let (vr, vi) = x(q);
                    let (wr, wi) = root(q * t);
                    (vr * wr - vi * wi, vr * wi + vi * wr)
                };
                let o = dst.add(2 * out);
                let st = 2 * ns;
                let put = |q: usize, re: f32, im: f32| {
                    *o.add(q * st) = re;
                    *o.add(q * st + 1) = im;
                };
                match r {
                    4 => {
                        let (x0r, x0i) = x(0);
                        let (x1r, x1i) = twiddled(1);
                        let (x2r, x2i) = twiddled(2);
                        let (x3r, x3i) = twiddled(3);
                        let (t0r, t0i, t1r, t1i) = (x0r + x2r, x0i + x2i, x0r - x2r, x0i - x2i);
                        let (t2r, t2i, t3r, t3i) = (x1r + x3r, x1i + x3i, x1r - x3r, x1i - x3i);
                        put(0, t0r + t2r, t0i + t2i);
                        put(1, t1r + t3i, t1i - t3r);
                        put(2, t0r - t2r, t0i - t2i);
                        put(3, t1r - t3i, t1i + t3r);
                    }
                    2 => {
                        let (x0r, x0i) = x(0);
                        let (x1r, x1i) = twiddled(1);
                        put(0, x0r + x1r, x0i + x1i);
                        put(1, x0r - x1r, x0i - x1i);
                    }
                    3 => {
                        let (x0r, x0i) = x(0);
                        let (x1r, x1i) = twiddled(1);
                        let (x2r, x2i) = twiddled(2);
                        let (sr, si, dr, di) = (x1r + x2r, x1i + x2i, x1r - x2r, x1i - x2i);
                        let (mr, mi) = (x0r + C3 * sr, x0i + C3 * si);
                        put(0, x0r + sr, x0i + si);
                        put(1, mr + S3 * di, mi - S3 * dr);
                        put(2, mr - S3 * di, mi + S3 * dr);
                    }
                    _ => {
                        let (x0r, x0i) = x(0);
                        let (x1r, x1i) = twiddled(1);
                        let (x2r, x2i) = twiddled(2);
                        let (x3r, x3i) = twiddled(3);
                        let (x4r, x4i) = twiddled(4);
                        let (s1r, s1i, d1r, d1i) = (x1r + x4r, x1i + x4i, x1r - x4r, x1i - x4i);
                        let (s2r, s2i, d2r, d2i) = (x2r + x3r, x2i + x3i, x2r - x3r, x2i - x3i);
                        let (a1r, a1i) = (x0r + C51 * s1r + C52 * s2r, x0i + C51 * s1i + C52 * s2i);
                        let (a2r, a2i) = (x0r + C52 * s1r + C51 * s2r, x0i + C52 * s1i + C51 * s2i);
                        let (b1r, b1i) = (S51 * d1r + S52 * d2r, S51 * d1i + S52 * d2i);
                        let (b2r, b2i) = (S52 * d1r - S51 * d2r, S52 * d1i - S51 * d2i);
                        put(0, x0r + s1r + s2r, x0i + s1i + s2i);
                        put(1, a1r + b1i, a1i - b1r);
                        put(4, a1r - b1i, a1i + b1r);
                        put(2, a2r + b2i, a2i - b2r);
                        put(3, a2r - b2i, a2i + b2r);
                    }
                }
            }
            ns *= r;
            core::mem::swap(&mut src, &mut dst);
        }
        src
    }

    /// rfft: x (2m reals) to out (m + 1 complex values).
    pub unsafe fn rfft(&self, x: *const f32, out: *mut f32, work: *mut f32) {
        let m = self.m;
        let (a, b) = (work, work.add(2 * m));
        core::ptr::copy_nonoverlapping(x, a, 2 * m);
        let z = self.fft(a, b);
        let tw = self.twiddles.as_ptr();
        for k in 0..=m {
            let p = z.add(2 * if k == m { 0 } else { k });
            let q = z.add(2 * if k == 0 { 0 } else { m - k });
            let (zr, zi) = (*p, *p.add(1));
            let (cr, ci) = (*q, -*q.add(1));
            let (er, ei) = (0.5 * (zr + cr), 0.5 * (zi + ci));
            let (or, oi) = (0.5 * (zi - ci), -0.5 * (zr - cr));
            let (wr, wi) = (*tw.add(2 * k), *tw.add(2 * k + 1));
            *out.add(2 * k) = er + (wr * or - wi * oi);
            *out.add(2 * k + 1) = ei + (wr * oi + wi * or);
        }
    }

    /// irfft: spectrum (m + 1 complex values) to out (2m reals), scaled by 1 / 2m. The imaginary
    /// parts of bins 0 and m are taken as zero.
    pub unsafe fn irfft(&self, spectrum: *const f32, out: *mut f32, work: *mut f32) {
        let m = self.m;
        let (a, b) = (work, work.add(2 * m));
        let tw = self.twiddles.as_ptr();
        let last_re = *spectrum.add(2 * m);
        for k in 0..m {
            let p = spectrum.add(2 * k);
            let xr = *p;
            let xi = if k == 0 { 0.0 } else { *p.add(1) };
            let (cr, ci) = if k == 0 { (last_re, 0.0) } else {
                let q = spectrum.add(2 * (m - k));
                (*q, -*q.add(1))
            };
            let (er, ei) = (0.5 * (xr + cr), 0.5 * (xi + ci));
            let (dr, di) = (0.5 * (xr - cr), 0.5 * (xi - ci));
            let (wr, wi) = (*tw.add(2 * k), -*tw.add(2 * k + 1));
            let (or, oi) = (dr * wr - di * wi, dr * wi + di * wr);
            *a.add(2 * k) = er - oi;
            *a.add(2 * k + 1) = -(ei + or);
        }
        let z = self.fft(a, b);
        let scale: f32 = 1.0 / m as f32;
        for k in 0..m {
            *out.add(2 * k) = *z.add(2 * k) * scale;
            *out.add(2 * k + 1) = -*z.add(2 * k + 1) * scale;
        }
    }
}
