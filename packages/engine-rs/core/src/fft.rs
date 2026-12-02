//! Fast Fourier transforms for the `optimized` build: a mixed-radix (2, 3, 4, 5) Stockham FFT and
//! the real transforms through a complex FFT of half the size.

/// A plan for real transforms of one length.
pub struct Plan {
    m: usize,
    factors: Vec<usize>,
    /// exp(-2 pi i k / m), k < m: interleaved re, im.
    roots: Vec<f32>,
    /// exp(-2 pi i k / 2m), k <= m.
    twiddles: Vec<f32>,
}

const C3: f32 = -0.5;
const S3: f32 = 0.866_025_4;
const C51: f32 = 0.309_017;
const C52: f32 = -0.809_017;
const S51: f32 = 0.951_056_5;
const S52: f32 = 0.587_785_24;

impl Plan {
    /// A plan for real transforms of `length` (even; length / 2 made of 2, 3 and 5).
    pub fn new(length: usize) -> Plan {
        let m = length / 2;
        let mut factors = Vec::new();
        let mut rest = m;
        while rest > 1 {
            let r = [4, 2, 3, 5]
                .into_iter()
                .find(|&r| rest.is_multiple_of(r))
                .expect("an FFT size of 2, 3 and 5");
            factors.push(r);
            rest /= r;
        }
        let angle = |k: usize, n: usize| -2.0 * core::f64::consts::PI * k as f64 / n as f64;
        let roots = (0..m)
            .flat_map(|k| [libm::cos(angle(k, m)) as f32, libm::sin(angle(k, m)) as f32])
            .collect();
        let twiddles = (0..=m)
            .flat_map(|k| [libm::cos(angle(k, length)) as f32, libm::sin(angle(k, length)) as f32])
            .collect();
        Plan { m, factors, roots, twiddles }
    }

    /// The floats of work space that `rfft` and `irfft` need.
    pub fn work_size(&self) -> usize {
        4 * self.m
    }

    /// The forward complex FFT of size m of `a`; `b` is work space. Returns true if the result is in
    /// `b`, false if in `a`.
    fn fft(&self, a: &mut [f32], b: &mut [f32]) -> bool {
        let m = self.m;
        let mut in_b = false;
        let mut ns = 1;
        for &r in &self.factors {
            let (src, dst): (&[f32], &mut [f32]) =
                if in_b { (&*b, &mut *a) } else { (&*a, &mut *b) };
            let groups = m / r;
            let step = m / (ns * r);
            let st = 2 * ns;
            for j in 0..groups {
                let k = j % ns;
                let out = 2 * ((j - k) * r + k);
                let t = k * step;
                let x = |q: usize| (src[2 * (j + q * groups)], src[2 * (j + q * groups) + 1]);
                let twiddled = |q: usize| {
                    let (vr, vi) = x(q);
                    let (wr, wi) = (self.roots[2 * q * t], self.roots[2 * q * t + 1]);
                    (vr * wr - vi * wi, vr * wi + vi * wr)
                };
                let mut put = |q: usize, re: f32, im: f32| {
                    dst[out + q * st] = re;
                    dst[out + q * st + 1] = im;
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
            in_b = !in_b;
        }
        in_b
    }

    /// rfft: x (2m reals) to out (m + 1 complex values, interleaved).
    pub fn rfft(&self, x: &[f32], out: &mut [f32], work: &mut [f32]) {
        let m = self.m;
        let (a, b) = work[..4 * m].split_at_mut(2 * m);
        a.copy_from_slice(&x[..2 * m]);
        let z: &[f32] = if self.fft(a, b) { b } else { a };
        for k in 0..=m {
            let p = 2 * if k == m { 0 } else { k };
            let q = 2 * if k == 0 { 0 } else { m - k };
            let (zr, zi) = (z[p], z[p + 1]);
            let (cr, ci) = (z[q], -z[q + 1]);
            let (er, ei) = (0.5 * (zr + cr), 0.5 * (zi + ci));
            let (or, oi) = (0.5 * (zi - ci), -0.5 * (zr - cr));
            let (wr, wi) = (self.twiddles[2 * k], self.twiddles[2 * k + 1]);
            out[2 * k] = er + (wr * or - wi * oi);
            out[2 * k + 1] = ei + (wr * oi + wi * or);
        }
    }

    /// irfft: spectrum (m + 1 complex values) to out (2m reals), scaled by 1 / 2m. The imaginary parts
    /// of bins 0 and m are taken as zero.
    pub fn irfft(&self, spectrum: &[f32], out: &mut [f32], work: &mut [f32]) {
        let m = self.m;
        let (a, b) = work[..4 * m].split_at_mut(2 * m);
        let last_re = spectrum[2 * m];
        for k in 0..m {
            let xr = spectrum[2 * k];
            let xi = if k == 0 { 0.0 } else { spectrum[2 * k + 1] };
            let (cr, ci) = if k == 0 {
                (last_re, 0.0)
            } else {
                (spectrum[2 * (m - k)], -spectrum[2 * (m - k) + 1])
            };
            let (er, ei) = (0.5 * (xr + cr), 0.5 * (xi + ci));
            let (dr, di) = (0.5 * (xr - cr), 0.5 * (xi - ci));
            let (wr, wi) = (self.twiddles[2 * k], -self.twiddles[2 * k + 1]);
            let (or, oi) = (dr * wr - di * wi, dr * wi + di * wr);
            a[2 * k] = er - oi;
            a[2 * k + 1] = -(ei + or);
        }
        let z: &[f32] = if self.fft(a, b) { b } else { a };
        let scale = 1.0 / m as f32;
        for k in 0..m {
            out[2 * k] = z[2 * k] * scale;
            out[2 * k + 1] = -z[2 * k + 1] * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The FFT against a plain DFT in float64, and irfft(rfft(x)) = x.
    #[test]
    fn transforms() {
        for n in [256usize, 512, 1200] {
            let plan = Plan::new(n);
            let x: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
            let mut spectrum = vec![0.0; n + 2];
            let mut work = vec![0.0; plan.work_size()];
            plan.rfft(&x, &mut spectrum, &mut work);
            for k in [0, 1, 5, n / 2] {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (i, &v) in x.iter().enumerate() {
                    let a = -2.0 * core::f64::consts::PI * (k * i) as f64 / n as f64;
                    re += v as f64 * a.cos();
                    im += v as f64 * a.sin();
                }
                assert!(
                    (spectrum[2 * k] as f64 - re).abs() < 1e-3
                        && (spectrum[2 * k + 1] as f64 - im).abs() < 1e-3,
                    "{n} {k}"
                );
            }
            let mut back = vec![0.0; n];
            plan.irfft(&spectrum, &mut back, &mut work);
            for (a, b) in x.iter().zip(&back) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }
}
