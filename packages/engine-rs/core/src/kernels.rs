//! The kernels of the body: matrix products, convolutions, layer norm, rotary attention, the
//! transformer stack and the duration predictor. Rows are time steps: x [rows, channels], row-major.
//!
//! Each output value follows the order of operations of ONNX Runtime 1.31.1 (MLAS, one thread,
//! graph optimizations disabled), as packages/engine/test/parity/reference.ts shows them:
//!
//! - a matrix product sums each block of K from +0 in the order of k, and chains the block sums as
//!   C = S0, then C = Sj + C; then it adds the bias, then the residual;
//! - a convolution is a matrix product over its im2col columns (index ci * kernel + kx);
//! - layer norm uses Welford's mean and M2 in float32;
//! - the softmax uses MLAS's exp and its four lane sums.
//!
//! The kernels keep this order and work on 4 rows and 8 columns at once.

use crate::mlas::{gelu, softmax_exp};
use crate::tables::INVERSE_FREQUENCIES;
use crate::weights::CHANNELS;

const HEADS: usize = 4;
const WIDTH: usize = 48;
const PAIRS: usize = WIDTH / 2;
const FEEDFORWARD: usize = 640;
/// The K block of a matrix product with a constant (packed) weight.
const PACKED_K: usize = 256;

/// A buffer of at least `n` floats from `v` (it grows and never shrinks). The values are those of the
/// last use: callers write before they read.
pub fn take(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

/// MLAS's slice sizes of a non-packed SGEMM (sgemm.cpp and convolve.cpp, one thread):
/// (StrideN, StrideK).
pub fn strides(n: usize, k: usize) -> (usize, usize) {
    let (mut sn, mut sk) = (128, 128);
    if n >= k {
        while sk / 2 >= k {
            sn *= 2;
            sk /= 2;
        }
    } else {
        while sn > 16 && sn / 2 >= n {
            sk *= 2;
            sn /= 2;
        }
    }
    (sn, sk)
}

/// K in blocks of `size` (the last one shorter).
pub fn blocks(k: usize, size: usize) -> Vec<usize> {
    (0..k).step_by(size.max(1)).map(|k0| size.min(k - k0)).collect()
}

const R: usize = 4;
const L: usize = 8;

/// y [rows, n] = x [rows, k] w [k, n], in the K blocks `sizes` (their sum is k). Then y = bias + y
/// (if any), then y = old y + y (if `add`).
pub fn gemm(x: &[f32], rows: usize, k: usize, w: &[f32], n: usize, sizes: &[usize], bias: Option<&[f32]>, add: bool,
    y: &mut [f32]) {
    let x = &x[..rows * k];
    let w = &w[..k * n];
    let y = &mut y[..rows * n];
    let mut j0 = 0;
    while j0 < n {
        let width = L.min(n - j0);
        let mut r0 = 0;
        while r0 < rows {
            let count = R.min(rows - r0);
            let mut c = [[0.0f32; L]; R];
            let mut k0 = 0;
            for (b, &size) in sizes.iter().enumerate() {
                let mut s = [[0.0f32; L]; R];
                if width == L && count == R {
                    let xs: [&[f32]; R] = core::array::from_fn(|r| &x[(r0 + r) * k + k0..(r0 + r) * k + k0 + size]);
                    for (i, kk) in (k0..k0 + size).enumerate() {
                        let wr: &[f32; L] = w[kk * n + j0..kk * n + j0 + L].try_into().unwrap();
                        for r in 0..R {
                            let xv = xs[r][i];
                            for l in 0..L {
                                s[r][l] += xv * wr[l];
                            }
                        }
                    }
                } else {
                    for kk in k0..k0 + size {
                        let wr = &w[kk * n + j0..kk * n + j0 + width];
                        for r in 0..count {
                            let xv = x[(r0 + r) * k + kk];
                            for l in 0..width {
                                s[r][l] += xv * wr[l];
                            }
                        }
                    }
                }
                for r in 0..R {
                    for l in 0..L {
                        c[r][l] = if b == 0 { s[r][l] } else { s[r][l] + c[r][l] };
                    }
                }
                k0 += size;
            }
            for r in 0..count {
                let out = &mut y[(r0 + r) * n + j0..(r0 + r) * n + j0 + width];
                for l in 0..width {
                    let mut v = c[r][l];
                    if let Some(b) = bias {
                        v = b[j0 + l] + v;
                    }
                    if add {
                        v = out[l] + v;
                    }
                    out[l] = v;
                }
            }
            r0 += R;
        }
        j0 += L;
    }
}

/// A linear layer (MatMul with a constant weight, then Add of the bias): y = x w + b, or y += x w + b.
pub fn linear(x: &[f32], rows: usize, k: usize, w: &[f32], b: &[f32], n: usize, y: &mut [f32], add: bool) {
    gemm(x, rows, k, w, n, &blocks(k, PACKED_K), Some(b), add, y);
}

/// The weight of a convolution [kernel, in, out] in im2col order [in * kernel + kx, out].
pub fn im2col_weight(w: &[f32], kernel: usize, cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0.0; kernel * cin * cout];
    for kx in 0..kernel {
        for ci in 0..cin {
            let from = (kx * cin + ci) * cout;
            let to = (ci * kernel + kx) * cout;
            out[to..to + cout].copy_from_slice(&w[from..from + cout]);
        }
    }
    out
}

/// A 1-D convolution over time, zero padded (Conv, not depthwise): x [rows, cin], w in im2col order
/// (`im2col_weight`), b [cout], y [rows, cout]. `columns` is work space.
pub fn conv(x: &[f32], rows: usize, cin: usize, w: &[f32], b: &[f32], cout: usize, kernel: usize, y: &mut [f32],
    columns: &mut Vec<f32>) {
    let k = cin * kernel;
    let half = kernel / 2;
    let cols = take(columns, rows * k);
    for o in 0..rows {
        let col = &mut cols[o * k..(o + 1) * k];
        for kx in 0..kernel {
            let s = o + kx;
            if s < half || s - half >= rows {
                for ci in 0..cin {
                    col[ci * kernel + kx] = 0.0;
                }
            } else {
                let row = &x[(s - half) * cin..(s - half + 1) * cin];
                for (ci, &v) in row.iter().enumerate() {
                    col[ci * kernel + kx] = v;
                }
            }
        }
    }
    if cout > rows {
        // One MlasGemm.
        gemm(cols, rows, k, w, cout, &blocks(k, strides(rows, k).1), Some(b), false, y);
        return;
    }
    // MlasConvOperation: slices of N (the time steps) and K by the stride rule; each slice's
    // MlasSgemmOperation splits K again by the rule of its own sizes.
    let (sn, sk) = strides(rows, k);
    let mut start = 0;
    while start < rows {
        let count_n = sn.min(rows - start);
        let mut sizes = Vec::new();
        let mut k0 = 0;
        while k0 < k {
            let count_k = sk.min(k - k0);
            let inner = strides(count_n, count_k).1;
            sizes.extend(blocks(count_k, inner));
            k0 += sk;
        }
        gemm(&cols[start * k..], count_n, k, w, cout, &sizes, Some(b), false, &mut y[start * cout..]);
        start += sn;
    }
}

/// A depthwise convolution over time with kernel 7, zero padded: x, y [rows, c], w [7, c], b [c].
/// The order of MLAS's GEMV: w0 x0, then taps 1 to 4 one by one (the last rows % 4 outputs of each
/// slice of 2048 add them as ((w1 x1 + w2 x2) + w3 x3) + w4 x4), then taps 5 and 6, then the bias.
pub fn depthwise(x: &[f32], rows: usize, c: usize, w: &[f32], b: &[f32], y: &mut [f32], zeros: &mut Vec<f32>) {
    // Only ever resized with zeros: never written.
    let zero = &take(zeros, c)[..];
    let (slice, _) = strides(rows, 7);
    for o in 0..rows {
        let start = o / slice * slice;
        let count = slice.min(rows - start);
        let tail = o - start >= count - count % 4;
        let tap = |k: usize| -> (&[f32], &[f32]) {
            let s = o + k;
            let row = if s < 3 || s - 3 >= rows { &zero[..c] } else { &x[(s - 3) * c..(s - 2) * c] };
            (&w[k * c..(k + 1) * c], row)
        };
        let taps: [(&[f32], &[f32]); 7] = core::array::from_fn(tap);
        let out = &mut y[o * c..(o + 1) * c];
        for ch in 0..c {
            let t = |k: usize| taps[k].0[ch] * taps[k].1[ch];
            let mut acc = t(0);
            if tail {
                acc += ((t(1) + t(2)) + t(3)) + t(4);
            } else {
                acc += t(1);
                acc += t(2);
                acc += t(3);
                acc += t(4);
            }
            acc += t(5);
            acc += t(6);
            out[ch] = acc + b[ch];
        }
    }
}

/// Layer norm (eps 1e-5) of each row of c channels, in place: Welford's mean and M2 in float32,
/// std = sqrt(M2 / c + eps), y = (x - mean) / std * w + b.
pub fn layer_norm(x: &mut [f32], rows: usize, c: usize, w: &[f32], b: &[f32]) {
    let eps = 1e-5_f64 as f32;
    for row in x[..rows * c].chunks_exact_mut(c) {
        let (mut mean, mut m2) = (0.0f32, 0.0f32);
        for (h, &v) in row.iter().enumerate() {
            let d = v - mean;
            mean += d / (h + 1) as f32;
            m2 += d * (v - mean);
        }
        let std = (m2 / c as f32 + eps).sqrt();
        for ((v, &wv), &bv) in row.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) / std * wv + bv;
        }
    }
}

/// `layer_norm` from x to y.
pub fn layer_norm_to(x: &[f32], rows: usize, c: usize, w: &[f32], b: &[f32], y: &mut [f32]) {
    y[..rows * c].copy_from_slice(&x[..rows * c]);
    layer_norm(y, rows, c, w, b);
}

// --- Rotary attention ------------------------------------------------------------------------------

/// The rotary table of `rows` positions: cos [rows, PAIRS], then sin [rows, PAIRS]. The angle is
/// position * inverse frequency in float32; cos and sin are musl's.
fn rotary_table(rows: usize, table: &mut [f32]) {
    let (cos, sin) = table[..2 * rows * PAIRS].split_at_mut(rows * PAIRS);
    for t in 0..rows {
        for i in 0..PAIRS {
            let angle = t as f32 * f32::from_bits(INVERSE_FREQUENCIES[i]);
            cos[t * PAIRS + i] = libm::cosf(angle);
            sin[t * PAIRS + i] = libm::sinf(angle);
        }
    }
}

/// MLAS's softmax of one row, in place: exp(x - max), the sum in four lanes, (l0 + l2) + (l1 + l3),
/// then the tail; times 1 / sum.
fn softmax(row: &mut [f32]) {
    let d = row.len();
    let mut top = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > top {
            top = v;
        }
    }
    let shift = -top;
    for v in row.iter_mut() {
        *v = softmax_exp(*v + shift);
    }
    let body = if d >= 4 { d / 4 * 4 } else { 0 };
    let mut sum = 0.0f32;
    if body > 0 {
        let mut lanes = [0.0f32; 4];
        for chunk in row[..body].chunks_exact(4) {
            for l in 0..4 {
                lanes[l] += chunk[l];
            }
        }
        sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    }
    for &v in &row[body..] {
        sum += v;
    }
    let scale = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= scale;
    }
}

/// The work space of the transformer stacks.
#[derive(Default)]
pub struct StackWork {
    rotary: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    inner: Vec<f32>,
    q: Vec<f32>,
    kt: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
    out: Vec<f32>,
    zeros: Vec<f32>,
    columns: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl StackWork {
    /// The floats it holds.
    pub fn floats(&self) -> usize {
        [&self.rotary, &self.h, &self.qkv, &self.inner, &self.q, &self.kt, &self.v, &self.scores, &self.out, &self.zeros,
            &self.columns, &self.a, &self.b]
            .iter()
            .map(|v| v.capacity())
            .sum()
    }
}

const QUERIES: usize = 64;

/// Self-attention of all heads: qkv [rows, 3 * CHANNELS] to y [rows, CHANNELS]. q and k are rotated,
/// then each scaled by sqrt(1 / sqrt(48)).
fn attend(qkv: &[f32], rows: usize, rotary: &[f32], y: &mut [f32], s: &mut StackWork) {
    let root = (1.0 / (WIDTH as f32).sqrt()).sqrt();
    let (cos, sin) = rotary[..2 * rows * PAIRS].split_at(rows * PAIRS);
    let q = take(&mut s.q, rows * WIDTH);
    let kt = take(&mut s.kt, WIDTH * rows);
    let v = take(&mut s.v, rows * WIDTH);
    let scores = take(&mut s.scores, QUERIES * rows);
    let out = take(&mut s.out, QUERIES * WIDTH);
    let score_blocks = blocks(WIDTH, strides(rows, WIDTH).1);
    let value_blocks = blocks(rows, strides(WIDTH, rows).1);
    for head in 0..HEADS {
        for r in 0..rows {
            let row = &qkv[r * 3 * CHANNELS..(r + 1) * 3 * CHANNELS];
            let qr = &row[head * WIDTH..(head + 1) * WIDTH];
            let kr = &row[CHANNELS + head * WIDTH..CHANNELS + (head + 1) * WIDTH];
            for i in 0..PAIRS {
                let (c0, s0) = (cos[r * PAIRS + i], sin[r * PAIRS + i]);
                let (a, b) = (qr[2 * i], qr[2 * i + 1]);
                q[r * WIDTH + 2 * i] = (a * c0 - b * s0) * root;
                q[r * WIDTH + 2 * i + 1] = (a * s0 + b * c0) * root;
                let (a, b) = (kr[2 * i], kr[2 * i + 1]);
                kt[2 * i * rows + r] = (a * c0 - b * s0) * root;
                kt[(2 * i + 1) * rows + r] = (a * s0 + b * c0) * root;
            }
            v[r * WIDTH..(r + 1) * WIDTH].copy_from_slice(&row[2 * CHANNELS + head * WIDTH..2 * CHANNELS + (head + 1) * WIDTH]);
        }
        let mut first = 0;
        while first < rows {
            let count = QUERIES.min(rows - first);
            gemm(&q[first * WIDTH..], count, WIDTH, kt, rows, &score_blocks, None, false, scores);
            for row in scores[..count * rows].chunks_exact_mut(rows) {
                // The mask of the graph: + 0.
                for x in row.iter_mut() {
                    *x += 0.0;
                }
                softmax(row);
            }
            gemm(scores, count, rows, v, WIDTH, &value_blocks, None, false, out);
            for i in 0..count {
                let t = first + i;
                y[t * CHANNELS + head * WIDTH..t * CHANNELS + (head + 1) * WIDTH].copy_from_slice(&out[i * WIDTH..(i + 1) * WIDTH]);
            }
            first += QUERIES;
        }
    }
}

// --- The transformer stack -------------------------------------------------------------------------

/// The tensors of one block of a stack.
pub const BLOCK_TENSORS: usize = 14;

/// tiny-voca's `Stack`: `layers` blocks, then a layer norm. x [rows, CHANNELS] changes in place; the
/// output goes to y. `w` are the stack's tensors.
pub fn stack(w: &[Vec<f32>], layers: usize, x: &mut [f32], rows: usize, y: &mut [f32], s: &mut StackWork) {
    let mut rotary = core::mem::take(&mut s.rotary);
    rotary_table(rows, take(&mut rotary, 2 * rows * PAIRS));
    let mut h = core::mem::take(&mut s.h);
    let mut qkv = core::mem::take(&mut s.qkv);
    let mut inner = core::mem::take(&mut s.inner);
    let x = &mut x[..rows * CHANNELS];
    for l in 0..layers {
        let t = &w[l * BLOCK_TENSORS..(l + 1) * BLOCK_TENSORS];
        let hb = take(&mut h, rows * CHANNELS);
        layer_norm_to(x, rows, CHANNELS, &t[0], &t[1], hb);
        let qb = take(&mut qkv, rows * 3 * CHANNELS);
        linear(hb, rows, CHANNELS, &t[2], &t[3], 3 * CHANNELS, qb, false);
        attend(qb, rows, &rotary, hb, s);
        linear(hb, rows, CHANNELS, &t[4], &t[5], CHANNELS, x, true);
        let n2 = &mut qb[..rows * CHANNELS];
        layer_norm_to(x, rows, CHANNELS, &t[6], &t[7], n2);
        depthwise(n2, rows, CHANNELS, &t[8], &t[9], hb, &mut s.zeros);
        let ib = take(&mut inner, rows * FEEDFORWARD);
        linear(hb, rows, CHANNELS, &t[10], &t[11], FEEDFORWARD, ib, false);
        gelu(ib);
        linear(ib, rows, FEEDFORWARD, &t[12], &t[13], CHANNELS, x, true);
    }
    let norm = layers * BLOCK_TENSORS;
    layer_norm_to(x, rows, CHANNELS, &w[norm], &w[norm + 1], y);
    s.rotary = rotary;
    s.h = h;
    s.qkv = qkv;
    s.inner = inner;
}

/// The duration predictor: x [rows, CHANNELS] to y [rows, outputs]. `w`: its 10 tensors; `conv1` and
/// `conv2` are its convolution weights in im2col order.
pub fn predictor(w: &[Vec<f32>], conv1: &[f32], conv2: &[f32], x: &[f32], rows: usize, outputs: usize, y: &mut [f32],
    s: &mut StackWork) {
    const P: usize = 128;
    let mut a = core::mem::take(&mut s.a);
    let mut b = core::mem::take(&mut s.b);
    let ab = take(&mut a, rows * P);
    conv(x, rows, CHANNELS, conv1, &w[1], P, 3, ab, &mut s.columns);
    gelu(ab);
    layer_norm(ab, rows, P, &w[2], &w[3]);
    let bb = take(&mut b, rows * P);
    conv(ab, rows, P, conv2, &w[5], P, 3, bb, &mut s.columns);
    gelu(bb);
    layer_norm(bb, rows, P, &w[6], &w[7]);
    linear(bb, rows, P, &w[8], &w[9], outputs, y, false);
    s.a = a;
    s.b = b;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stride_rule() {
        assert_eq!(strides(1200, 1202), (128, 128));
        assert_eq!(strides(5, 48).1, 1024);
        assert_eq!(strides(100, 48).1, 64);
        assert_eq!(strides(5000, 7).0, 2048);
        assert_eq!(blocks(640, 256), vec![256, 256, 128]);
    }

    #[test]
    fn gemm_sums_blocks_in_order() {
        // One row, k = 3 in blocks [2, 1]: (x0 w0 + x1 w1) then + x2 w2, then + bias.
        let x = [1e8f32, 1.0, -1e8];
        let w = [1.0f32, 1.0, 1.0];
        let mut y = [0.0f32];
        gemm(&x, 1, 3, &w, 1, &[2, 1], Some(&[0.5]), false, &mut y);
        assert_eq!(y[0], -1e8 + (1e8 + 1.0) + 0.5);
        let mut y = [0.0f32];
        gemm(&x, 1, 3, &w, 1, &[3], None, false, &mut y);
        assert_eq!(y[0], (1e8f32 + 1.0) + -1e8);
    }
}
