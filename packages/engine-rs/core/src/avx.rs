//! The `optimized` build on x86_64: `linear` with AVX (8 lanes, no fused multiply-add). Each output
//! value has the same operations in the same order as in `kernels::linear4`, so the bytes are the same.

use core::arch::x86_64::*;

#[target_feature(enable = "avx")]
pub unsafe fn linear(x: *const f32, rows: usize, n: usize, w: *const f32, b: *const f32, m: usize, y: *mut f32, add: bool) {
    let mut j = 0;
    while j + 16 <= m {
        let b0 = if b.is_null() { _mm256_setzero_ps() } else { _mm256_loadu_ps(b.add(j)) };
        let b1 = if b.is_null() { _mm256_setzero_ps() } else { _mm256_loadu_ps(b.add(j + 8)) };
        let mut r = 0;
        while r + 4 <= rows {
            let xs = [x.add(r * n), x.add((r + 1) * n), x.add((r + 2) * n), x.add((r + 3) * n)];
            let ys = [y.add(r * m + j), y.add((r + 1) * m + j), y.add((r + 2) * m + j), y.add((r + 3) * m + j)];
            let mut a = [b0, b1, b0, b1, b0, b1, b0, b1];
            if add {
                for i in 0..4 {
                    a[2 * i] = _mm256_add_ps(a[2 * i], _mm256_loadu_ps(ys[i]));
                    a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], _mm256_loadu_ps(ys[i].add(8)));
                }
            }
            let mut wp = w.add(j);
            for k in 0..n {
                let w0 = _mm256_loadu_ps(wp);
                let w1 = _mm256_loadu_ps(wp.add(8));
                for i in 0..4 {
                    let s = _mm256_broadcast_ss(&*xs[i].add(k));
                    a[2 * i] = _mm256_add_ps(a[2 * i], _mm256_mul_ps(s, w0));
                    a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], _mm256_mul_ps(s, w1));
                }
                wp = wp.add(m);
            }
            for i in 0..4 {
                _mm256_storeu_ps(ys[i], a[2 * i]);
                _mm256_storeu_ps(ys[i].add(8), a[2 * i + 1]);
            }
            r += 4;
        }
        while r < rows {
            let x0 = x.add(r * n);
            let y0 = y.add(r * m + j);
            let (mut a0, mut a1) = (b0, b1);
            if add {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(y0));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(y0.add(8)));
            }
            let mut wp = w.add(j);
            for k in 0..n {
                let s = _mm256_broadcast_ss(&*x0.add(k));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(s, _mm256_loadu_ps(wp)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(s, _mm256_loadu_ps(wp.add(8))));
                wp = wp.add(m);
            }
            _mm256_storeu_ps(y0, a0);
            _mm256_storeu_ps(y0.add(8), a1);
            r += 1;
        }
        j += 16;
    }
    crate::kernels::linear4(j, x, rows, n, w, b, m, y, add)
}
