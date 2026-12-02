//! The kernels of tiny-voca's body: linear layers, convolutions, layer norm, rotary attention, the
//! transformer stack and the duration predictor. Rows are time steps: x [rows, channels], row-major.
//! The operations and their order are those of packages/engine/assembly/kernels.ts.

use crate::math::{exp1, exp4, gelu};
use crate::simd::{fmax, F4};
use crate::work::{slot, Work};

pub const CHANNELS: usize = 192;
const HEADS: usize = 4;
const WIDTH: usize = 48;
const PAIRS: usize = WIDTH / 2;
const FEEDFORWARD: usize = 640;
const KERNEL: usize = 7;

/// y[r] = (add ? y[r] : 0) + b + x[r] · w, for x [rows, n], w [n, m], b [m] (null: no bias).
/// Each output starts from (b + y), then adds the products in the order of k.
pub unsafe fn linear(x: *const f32, rows: usize, n: usize, w: *const f32, b: *const f32, m: usize, y: *mut f32, add: bool) {
    #[cfg(all(feature = "optimized", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx") {
            return crate::avx::linear(x, rows, n, w, b, m, y, add);
        }
    }
    linear4(0, x, rows, n, w, b, m, y, add)
}

/// `linear` for the columns from `from` on, four lanes at a time.
#[allow(clippy::too_many_arguments)]
pub unsafe fn linear4(from: usize, x: *const f32, rows: usize, n: usize, w: *const f32, b: *const f32, m: usize, y: *mut f32, add: bool) {
    let mut j = from;
    while j + 8 <= m {
        let b0 = if b.is_null() { F4::zero() } else { F4::load(b.add(j)) };
        let b1 = if b.is_null() { F4::zero() } else { F4::load(b.add(j + 4)) };
        let mut r = 0;
        while r + 4 <= rows {
            let x0 = x.add(r * n);
            let x1 = x0.add(n);
            let x2 = x1.add(n);
            let x3 = x2.add(n);
            let y0 = y.add(r * m + j);
            let y1 = y0.add(m);
            let y2 = y1.add(m);
            let y3 = y2.add(m);
            let (mut a00, mut a01, mut a10, mut a11, mut a20, mut a21, mut a30, mut a31) = (b0, b1, b0, b1, b0, b1, b0, b1);
            if add {
                a00 = a00.add(F4::load(y0));
                a01 = a01.add(F4::load(y0.add(4)));
                a10 = a10.add(F4::load(y1));
                a11 = a11.add(F4::load(y1.add(4)));
                a20 = a20.add(F4::load(y2));
                a21 = a21.add(F4::load(y2.add(4)));
                a30 = a30.add(F4::load(y3));
                a31 = a31.add(F4::load(y3.add(4)));
            }
            let mut wp = w.add(j);
            for k in 0..n {
                let w0 = F4::load(wp);
                let w1 = F4::load(wp.add(4));
                let s = F4::splat(*x0.add(k));
                a00 = a00.add(s.mul(w0));
                a01 = a01.add(s.mul(w1));
                let s = F4::splat(*x1.add(k));
                a10 = a10.add(s.mul(w0));
                a11 = a11.add(s.mul(w1));
                let s = F4::splat(*x2.add(k));
                a20 = a20.add(s.mul(w0));
                a21 = a21.add(s.mul(w1));
                let s = F4::splat(*x3.add(k));
                a30 = a30.add(s.mul(w0));
                a31 = a31.add(s.mul(w1));
                wp = wp.add(m);
            }
            a00.store(y0);
            a01.store(y0.add(4));
            a10.store(y1);
            a11.store(y1.add(4));
            a20.store(y2);
            a21.store(y2.add(4));
            a30.store(y3);
            a31.store(y3.add(4));
            r += 4;
        }
        while r < rows {
            let x0 = x.add(r * n);
            let y0 = y.add(r * m + j);
            let (mut a0, mut a1) = (b0, b1);
            if add {
                a0 = a0.add(F4::load(y0));
                a1 = a1.add(F4::load(y0.add(4)));
            }
            let mut wp = w.add(j);
            for k in 0..n {
                let s = F4::splat(*x0.add(k));
                a0 = a0.add(s.mul(F4::load(wp)));
                a1 = a1.add(s.mul(F4::load(wp.add(4))));
                wp = wp.add(m);
            }
            a0.store(y0);
            a1.store(y0.add(4));
            r += 1;
        }
        j += 8;
    }
    while j + 4 <= m {
        let b0 = if b.is_null() { F4::zero() } else { F4::load(b.add(j)) };
        for r in 0..rows {
            let x0 = x.add(r * n);
            let y0 = y.add(r * m + j);
            let mut a = if add { b0.add(F4::load(y0)) } else { b0 };
            let mut wp = w.add(j);
            for k in 0..n {
                a = a.add(F4::splat(*x0.add(k)).mul(F4::load(wp)));
                wp = wp.add(m);
            }
            a.store(y0);
        }
        j += 4;
    }
    while j < m {
        let b0 = if b.is_null() { 0.0 } else { *b.add(j) };
        for r in 0..rows {
            let x0 = x.add(r * n);
            let y0 = y.add(r * m + j);
            let mut a = if add { b0 + *y0 } else { b0 };
            let mut wp = w.add(j);
            for k in 0..n {
                a += *x0.add(k) * *wp;
                wp = wp.add(m);
            }
            *y0 = a;
        }
        j += 1;
    }
}

/// A 1-D convolution over time, zero padded: x [rows, n], w [kernel, n, m], b [m], y [rows, m].
pub unsafe fn conv(x: *const f32, rows: usize, n: usize, w: *const f32, b: *const f32, m: usize, kernel: usize, y: *mut f32) {
    for r in 0..rows {
        core::ptr::copy_nonoverlapping(b, y.add(r * m), m);
    }
    let half = (kernel / 2) as isize;
    for k in 0..kernel {
        let shift = k as isize - half;
        let first = (-shift).max(0) as usize;
        let last = (rows as isize).min(rows as isize - shift);
        if last <= first as isize {
            continue;
        }
        let from = (first as isize + shift) as usize;
        linear(x.add(from * n), last as usize - first, n, w.add(k * n * m), core::ptr::null(), m, y.add(first * m), true);
    }
}

/// A depthwise 1-D convolution over time, zero padded: x, y [rows, c], w [kernel, c], b [c].
pub unsafe fn depthwise(x: *const f32, rows: usize, c: usize, w: *const f32, b: *const f32, kernel: usize, y: *mut f32) {
    let half = (kernel / 2) as isize;
    for r in 0..rows {
        let yr = y.add(r * c);
        let mut j = 0;
        while j < c {
            let mut a = F4::load(b.add(j));
            for k in 0..kernel {
                let t = r as isize + k as isize - half;
                if t < 0 || t >= rows as isize {
                    continue;
                }
                a = a.add(F4::load(w.add(k * c + j)).mul(F4::load(x.add(t as usize * c + j))));
            }
            a.store(yr.add(j));
            j += 4;
        }
    }
}

/// Layer norm over the c channels of each row (eps 1e-5): x to y (may be the same).
pub unsafe fn layer_norm(x: *const f32, rows: usize, c: usize, w: *const f32, b: *const f32, y: *mut f32) {
    let inverse: f32 = 1.0 / c as f32;
    for r in 0..rows {
        let xr = x.add(r * c);
        let yr = y.add(r * c);
        let mut s = F4::zero();
        let mut j = 0;
        while j < c {
            s = s.add(F4::load(xr.add(j)));
            j += 4;
        }
        let mean = F4::splat(s.sum() * inverse);
        let mut q = F4::zero();
        j = 0;
        while j < c {
            let d = F4::load(xr.add(j)).sub(mean);
            q = q.add(d.mul(d));
            j += 4;
        }
        let scale = F4::splat(1.0 / libm::sqrtf(q.sum() * inverse + 1e-5));
        j = 0;
        while j < c {
            let d = F4::load(xr.add(j)).sub(mean).mul(scale);
            d.mul(F4::load(w.add(j))).add(F4::load(b.add(j))).store(yr.add(j));
            j += 4;
        }
    }
}

// --- Rotary attention ------------------------------------------------------------------------------

/// The rotary table of `rows` positions: cos [rows, PAIRS] then sin [rows, PAIRS].
unsafe fn rotary_table(rows: usize, table: *mut f32) {
    let sines = table.add(rows * PAIRS);
    for i in 0..PAIRS {
        let inverse: f32 = 1.0 / libm::powf(10000.0, (i << 1) as f32 / WIDTH as f32);
        for t in 0..rows {
            let angle = t as f32 * inverse;
            *table.add(t * PAIRS + i) = libm::cosf(angle);
            *sines.add(t * PAIRS + i) = libm::sinf(angle);
        }
    }
}

/// Rotates q and k of every head in place: qkv [rows, 3 * CHANNELS].
unsafe fn rotate(qkv: *mut f32, rows: usize, table: *const f32) {
    let sines = table.add(rows * PAIRS);
    for t in 0..rows {
        let row = qkv.add(t * 3 * CHANNELS);
        for part in 0..2 * HEADS {
            let p = row.add(part * WIDTH);
            for i in 0..PAIRS {
                let cos = *table.add(t * PAIRS + i);
                let sin = *sines.add(t * PAIRS + i);
                let a = *p.add(2 * i);
                let b = *p.add(2 * i + 1);
                *p.add(2 * i) = a * cos - b * sin;
                *p.add(2 * i + 1) = a * sin + b * cos;
            }
        }
    }
}

const QUERIES: usize = 64;

/// Self-attention of all heads: qkv [rows, 3 * CHANNELS] (q and k rotated) to y [rows, CHANNELS].
unsafe fn attend(qkv: *const f32, rows: usize, y: *mut f32, work: &mut Work) {
    let padded = (rows + 3) & !3;
    let queries = work.buf(slot::ATT_Q, rows * WIDTH);
    let out = work.buf(slot::ATT_OUT, rows * WIDTH);
    let keys = work.buf(slot::ATT_K, WIDTH * padded);
    let values = work.buf(slot::ATT_V, WIDTH * padded);
    let scores = work.buf(slot::ATT_S, QUERIES * padded);
    let scale = F4::splat(1.0 / libm::sqrtf(WIDTH as f32));
    core::ptr::write_bytes(values.add(rows * WIDTH), 0, (padded - rows) * WIDTH);
    for h in 0..HEADS {
        let head = h * WIDTH;
        for t in 0..rows {
            let row = qkv.add(t * 3 * CHANNELS + head);
            let q = queries.add(t * WIDTH);
            let v = values.add(t * WIDTH);
            let mut d = 0;
            while d < WIDTH {
                F4::load(row.add(d)).mul(scale).store(q.add(d));
                F4::load(row.add(2 * CHANNELS + d)).store(v.add(d));
                d += 4;
            }
        }
        for d in 0..WIDTH {
            let column = qkv.add(CHANNELS + d + head);
            let k = keys.add(d * padded);
            for t in 0..rows {
                *k.add(t) = *column.add(t * 3 * CHANNELS);
            }
            for t in rows..padded {
                *k.add(t) = 0.0;
            }
        }
        let mut first = 0;
        while first < rows {
            let count = QUERIES.min(rows - first);
            linear(queries.add(first * WIDTH), count, WIDTH, keys, core::ptr::null(), padded, scores, false);
            for i in 0..count {
                let s = scores.add(i * padded);
                let mut top = F4::splat(f32::NEG_INFINITY);
                let mut j = 0;
                while j + 4 <= rows {
                    top = top.max(F4::load(s.add(j)));
                    j += 4;
                }
                let mut largest = top.largest();
                while j < rows {
                    largest = fmax(largest, *s.add(j));
                    j += 1;
                }
                let shift = F4::splat(largest);
                let mut total = F4::zero();
                j = 0;
                while j + 4 <= rows {
                    let e = exp4(F4::load(s.add(j)).sub(shift));
                    e.store(s.add(j));
                    total = total.add(e);
                    j += 4;
                }
                let mut sum = total.sum();
                while j < rows {
                    let e = exp1(*s.add(j) - largest);
                    *s.add(j) = e;
                    sum += e;
                    j += 1;
                }
                while j < padded {
                    *s.add(j) = 0.0;
                    j += 1;
                }
                let inverse = F4::splat(1.0 / sum);
                j = 0;
                while j < padded {
                    F4::load(s.add(j)).mul(inverse).store(s.add(j));
                    j += 4;
                }
            }
            linear(scores, count, padded, values, core::ptr::null(), WIDTH, out.add(first * WIDTH), false);
            first += QUERIES;
        }
        for t in 0..rows {
            core::ptr::copy_nonoverlapping(out.add(t * WIDTH), y.add(t * CHANNELS + head), WIDTH);
        }
    }
}

// --- The transformer stack -------------------------------------------------------------------------

pub const BLOCK_TENSORS: usize = 14;
const NORM1_W: usize = 0;
const NORM1_B: usize = 1;
const QKV_W: usize = 2;
const QKV_B: usize = 3;
const OUT_W: usize = 4;
const OUT_B: usize = 5;
const NORM2_W: usize = 6;
const NORM2_B: usize = 7;
const DEPTH_W: usize = 8;
const DEPTH_B: usize = 9;
const EXPAND_W: usize = 10;
const EXPAND_B: usize = 11;
const PROJECT_W: usize = 12;
const PROJECT_B: usize = 13;

/// tiny-voca's `Stack`: `layers` blocks, then a layer norm. x [rows, CHANNELS] changes in place; the
/// output goes to y.
pub unsafe fn stack(w: &[*const f32], first: usize, layers: usize, x: *mut f32, rows: usize, y: *mut f32, work: &mut Work) {
    let rotary = work.buf(slot::ROTARY, 2 * rows * PAIRS);
    rotary_table(rows, rotary);
    let h = work.buf(slot::STACK_H, rows * CHANNELS);
    let qkv = work.buf(slot::STACK_QKV, rows * 3 * CHANNELS);
    let inner = work.buf(slot::STACK_INNER, rows * FEEDFORWARD);
    for l in 0..layers {
        let t = first + l * BLOCK_TENSORS;
        layer_norm(x, rows, CHANNELS, w[t + NORM1_W], w[t + NORM1_B], h);
        linear(h, rows, CHANNELS, w[t + QKV_W], w[t + QKV_B], 3 * CHANNELS, qkv, false);
        rotate(qkv, rows, rotary);
        attend(qkv, rows, h, work);
        linear(h, rows, CHANNELS, w[t + OUT_W], w[t + OUT_B], CHANNELS, x, true);
        layer_norm(x, rows, CHANNELS, w[t + NORM2_W], w[t + NORM2_B], qkv);
        depthwise(qkv, rows, CHANNELS, w[t + DEPTH_W], w[t + DEPTH_B], KERNEL, h);
        linear(h, rows, CHANNELS, w[t + EXPAND_W], w[t + EXPAND_B], FEEDFORWARD, inner, false);
        gelu(core::slice::from_raw_parts_mut(inner, rows * FEEDFORWARD));
        linear(inner, rows, FEEDFORWARD, w[t + PROJECT_W], w[t + PROJECT_B], CHANNELS, x, true);
    }
    let norm = first + layers * BLOCK_TENSORS;
    layer_norm(x, rows, CHANNELS, w[norm], w[norm + 1], y);
}

/// tiny-voca's `Predictor` (the duration predictor): x [rows, CHANNELS] to y [rows, outputs].
pub unsafe fn predictor(w: &[*const f32], first: usize, x: *const f32, rows: usize, outputs: usize, y: *mut f32, work: &mut Work) {
    const P: usize = 128;
    let a = work.buf(slot::PRED_A, rows * P);
    let b = work.buf(slot::PRED_B, rows * P);
    conv(x, rows, CHANNELS, w[first], w[first + 1], P, 3, a);
    gelu(core::slice::from_raw_parts_mut(a, rows * P));
    layer_norm(a, rows, P, w[first + 2], w[first + 3], a);
    conv(a, rows, P, w[first + 4], w[first + 5], P, 3, b);
    gelu(core::slice::from_raw_parts_mut(b, rows * P));
    layer_norm(b, rows, P, w[first + 6], w[first + 7], b);
    linear(b, rows, P, w[first + 8], w[first + 9], outputs, y, false);
}
