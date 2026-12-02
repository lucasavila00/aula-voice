// The kernels of tiny-voca's body: linear layers, convolutions, layer norm, rotary attention, the
// transformer stack and the duration predictor. Rows are time steps: x [rows, channels], row-major.

import { exp4, gelu, max4, sum4 } from "./math";
import { scratch } from "./memory";

const ZERO = f32x4.splat(0);

/** y[r] = (add ? y[r] : 0) + b + x[r] · w, for x [rows, n], w [n, m], b [m] (b may be 0: no bias).
 * Blocks of 4 rows and 8 columns: the weights of a block of columns stay in the cache while the
 * rows go by. */
export function linear(x: usize, rows: i32, n: i32, w: usize, b: usize, m: i32, y: usize, add: bool): void {
  const xs = <usize>n << 2;
  const ys = <usize>m << 2;
  let j = 0;
  for (; j + 8 <= m; j += 8) {
    const o = <usize>j << 2;
    const b0 = b ? v128.load(b + o, 0) : ZERO;
    const b1 = b ? v128.load(b + o, 16) : ZERO;
    let r = 0;
    for (; r + 4 <= rows; r += 4) {
      const x0 = x + <usize>r * xs;
      const x1 = x0 + xs;
      const x2 = x1 + xs;
      const x3 = x2 + xs;
      const y0 = y + <usize>r * ys + o;
      const y1 = y0 + ys;
      const y2 = y1 + ys;
      const y3 = y2 + ys;
      let a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1, a30 = b0, a31 = b1;
      if (add) {
        a00 = f32x4.add(a00, v128.load(y0, 0));
        a01 = f32x4.add(a01, v128.load(y0, 16));
        a10 = f32x4.add(a10, v128.load(y1, 0));
        a11 = f32x4.add(a11, v128.load(y1, 16));
        a20 = f32x4.add(a20, v128.load(y2, 0));
        a21 = f32x4.add(a21, v128.load(y2, 16));
        a30 = f32x4.add(a30, v128.load(y3, 0));
        a31 = f32x4.add(a31, v128.load(y3, 16));
      }
      let wp = w + o;
      for (let k = 0; k < n; k++) {
        const w0 = v128.load(wp, 0);
        const w1 = v128.load(wp, 16);
        const k4 = <usize>k << 2;
        let s = v128.load32_splat(x0 + k4);
        a00 = f32x4.add(a00, f32x4.mul(s, w0));
        a01 = f32x4.add(a01, f32x4.mul(s, w1));
        s = v128.load32_splat(x1 + k4);
        a10 = f32x4.add(a10, f32x4.mul(s, w0));
        a11 = f32x4.add(a11, f32x4.mul(s, w1));
        s = v128.load32_splat(x2 + k4);
        a20 = f32x4.add(a20, f32x4.mul(s, w0));
        a21 = f32x4.add(a21, f32x4.mul(s, w1));
        s = v128.load32_splat(x3 + k4);
        a30 = f32x4.add(a30, f32x4.mul(s, w0));
        a31 = f32x4.add(a31, f32x4.mul(s, w1));
        wp += ys;
      }
      v128.store(y0, a00, 0);
      v128.store(y0, a01, 16);
      v128.store(y1, a10, 0);
      v128.store(y1, a11, 16);
      v128.store(y2, a20, 0);
      v128.store(y2, a21, 16);
      v128.store(y3, a30, 0);
      v128.store(y3, a31, 16);
    }
    for (; r < rows; r++) {
      const x0 = x + <usize>r * xs;
      const y0 = y + <usize>r * ys + o;
      let a0 = b0, a1 = b1;
      if (add) {
        a0 = f32x4.add(a0, v128.load(y0, 0));
        a1 = f32x4.add(a1, v128.load(y0, 16));
      }
      let wp = w + o;
      for (let k = 0; k < n; k++) {
        const s = v128.load32_splat(x0 + (<usize>k << 2));
        a0 = f32x4.add(a0, f32x4.mul(s, v128.load(wp, 0)));
        a1 = f32x4.add(a1, f32x4.mul(s, v128.load(wp, 16)));
        wp += ys;
      }
      v128.store(y0, a0, 0);
      v128.store(y0, a1, 16);
    }
  }
  for (; j + 4 <= m; j += 4) {
    const o = <usize>j << 2;
    const b0 = b ? v128.load(b + o) : ZERO;
    for (let r = 0; r < rows; r++) {
      const x0 = x + <usize>r * xs;
      const y0 = y + <usize>r * ys + o;
      let a = add ? f32x4.add(b0, v128.load(y0)) : b0;
      let wp = w + o;
      for (let k = 0; k < n; k++) {
        a = f32x4.add(a, f32x4.mul(f32x4.splat(load<f32>(x0 + (<usize>k << 2))), v128.load(wp)));
        wp += ys;
      }
      v128.store(y0, a);
    }
  }
  for (; j < m; j++) {
    const o = <usize>j << 2;
    const b0: f32 = b ? load<f32>(b + o) : 0;
    for (let r = 0; r < rows; r++) {
      const x0 = x + <usize>r * xs;
      const y0 = y + <usize>r * ys + o;
      let a: f32 = add ? b0 + load<f32>(y0) : b0;
      let wp = w + o;
      for (let k = 0; k < n; k++) {
        a += load<f32>(x0 + (<usize>k << 2)) * load<f32>(wp);
        wp += ys;
      }
      store<f32>(y0, a);
    }
  }
}

/** A 1-D convolution over time, zero padded: x [rows, n], w [kernel, n, m], b [m], y [rows, m]. */
export function conv(x: usize, rows: i32, n: i32, w: usize, b: usize, m: i32, kernel: i32, y: usize): void {
  for (let r = 0; r < rows; r++) memory.copy(y + (<usize>(r * m) << 2), b, <usize>m << 2);
  const half = kernel >> 1;
  for (let k = 0; k < kernel; k++) {
    const shift = k - half;
    const first = max(0, -shift);
    const last = min(rows, rows - shift);
    if (last <= first) continue;
    linear(x + (<usize>((first + shift) * n) << 2), last - first, n, w + (<usize>(k * n * m) << 2), 0, m,
      y + (<usize>(first * m) << 2), true);
  }
}

/** A depthwise 1-D convolution over time, zero padded: x, y [rows, c], w [kernel, c], b [c]. */
export function depthwise(x: usize, rows: i32, c: i32, w: usize, b: usize, kernel: i32, y: usize): void {
  const half = kernel >> 1;
  const stride = <usize>c << 2;
  for (let r = 0; r < rows; r++) {
    const yr = y + <usize>r * stride;
    for (let j = 0; j < c; j += 4) {
      const o = <usize>j << 2;
      let a = v128.load(b + o);
      for (let k = 0; k < kernel; k++) {
        const t = r + k - half;
        if (t < 0 || t >= rows) continue;
        a = f32x4.add(a, f32x4.mul(v128.load(w + <usize>k * stride + o), v128.load(x + <usize>t * stride + o)));
      }
      v128.store(yr + o, a);
    }
  }
}

/** Layer norm over the c channels of each row (eps 1e-5): x to y (may be the same). */
export function layerNorm(x: usize, rows: i32, c: i32, w: usize, b: usize, y: usize): void {
  const stride = <usize>c << 2;
  const inverse: f32 = 1 / <f32>c;
  for (let r = 0; r < rows; r++) {
    const xr = x + <usize>r * stride;
    const yr = y + <usize>r * stride;
    let s = ZERO;
    for (let j = 0; j < c; j += 4) s = f32x4.add(s, v128.load(xr + (<usize>j << 2)));
    const mean = f32x4.splat(sum4(s) * inverse);
    let q = ZERO;
    for (let j = 0; j < c; j += 4) {
      const d = f32x4.sub(v128.load(xr + (<usize>j << 2)), mean);
      q = f32x4.add(q, f32x4.mul(d, d));
    }
    const scale = f32x4.splat(1 / Mathf.sqrt(sum4(q) * inverse + 1e-5));
    for (let j = 0; j < c; j += 4) {
      const o = <usize>j << 2;
      const d = f32x4.mul(f32x4.sub(v128.load(xr + o), mean), scale);
      v128.store(yr + o, f32x4.add(f32x4.mul(d, v128.load(w + o)), v128.load(b + o)));
    }
  }
}

// --- Rotary attention ------------------------------------------------------------------------------

const CHANNELS = 192;
const HEADS = 4;
const WIDTH = 48;            // channels of a head
const PAIRS = WIDTH / 2;

/** The rotary table of `rows` positions: cos and sin [rows, PAIRS] each (tiny-voca's `rotary_table`). */
export function rotaryTable(rows: i32): usize {
  const table = scratch(2 * rows * PAIRS);
  const sines = table + (<usize>(rows * PAIRS) << 2);
  for (let i = 0; i < PAIRS; i++) {
    const inverse: f32 = 1 / Mathf.pow(<f32>10000, <f32>(i << 1) / <f32>WIDTH);
    for (let t = 0; t < rows; t++) {
      const angle = <f32>t * inverse;
      const at = <usize>(t * PAIRS + i) << 2;
      store<f32>(table + at, Mathf.cos(angle));
      store<f32>(sines + at, Mathf.sin(angle));
    }
  }
  return table;
}

/** Rotates q and k of every head in place: qkv [rows, 3 * CHANNELS]. */
function rotate(qkv: usize, rows: i32, table: usize): void {
  const sines = table + (<usize>(rows * PAIRS) << 2);
  for (let t = 0; t < rows; t++) {
    const row = qkv + (<usize>(t * 3 * CHANNELS) << 2);
    const angles = <usize>(t * PAIRS) << 2;
    for (let part = 0; part < 2 * HEADS; part++) {    // q of each head, then k of each head
      const p = row + (<usize>(part * WIDTH) << 2);
      for (let i = 0; i < PAIRS; i++) {
        const cos = load<f32>(table + angles + (<usize>i << 2));
        const sin = load<f32>(sines + angles + (<usize>i << 2));
        const a = load<f32>(p + (<usize>i << 3));
        const b = load<f32>(p + (<usize>i << 3), 4);
        store<f32>(p + (<usize>i << 3), a * cos - b * sin);
        store<f32>(p + (<usize>i << 3), a * sin + b * cos, 4);
      }
    }
  }
}

/** Rows of queries done at once: their scores [QUERIES, rows] stay small. */
const QUERIES = 64;

/** Work space of `attend` for `rows` positions. */
export function attentionWork(rows: i32): usize {
  const padded = (rows + 3) & ~3;
  return scratch(2 * rows * WIDTH + 2 * WIDTH * padded + QUERIES * padded);
}

/** Self-attention of all heads: qkv [rows, 3 * CHANNELS] (q and k rotated) to y [rows, CHANNELS].
 * For each head: scores = (q / sqrt(WIDTH)) k^T, a softmax over the keys, then the weighted sum of the
 * values, both products by `linear`, for QUERIES rows of queries at a time. */
function attend(qkv: usize, rows: i32, y: usize, work: usize): void {
  const stride = <usize>(3 * CHANNELS) << 2;
  const padded = (rows + 3) & ~3;
  const queries = work;                                        // [rows, WIDTH]
  const out = queries + (<usize>(rows * WIDTH) << 2);          // [rows, WIDTH]
  const keys = out + (<usize>(rows * WIDTH) << 2);             // [WIDTH, padded]
  const values = keys + (<usize>(WIDTH * padded) << 2);        // [padded, WIDTH]
  const scores = values + (<usize>(WIDTH * padded) << 2);      // [QUERIES, padded]
  const scale = f32x4.splat(<f32>1 / Mathf.sqrt(<f32>WIDTH));
  memory.fill(values + (<usize>(rows * WIDTH) << 2), 0, <usize>((padded - rows) * WIDTH) << 2);
  for (let h = 0; h < HEADS; h++) {
    const head = <usize>(h * WIDTH) << 2;
    for (let t = 0; t < rows; t++) {
      const row = qkv + <usize>t * stride + head;
      const q = queries + (<usize>(t * WIDTH) << 2);
      const v = values + (<usize>(t * WIDTH) << 2);
      for (let d = 0; d < WIDTH; d += 4) {
        const o = <usize>d << 2;
        v128.store(q + o, f32x4.mul(v128.load(row + o), scale));
        v128.store(v + o, v128.load(row + o, 2 * CHANNELS * 4));
      }
    }
    for (let d = 0; d < WIDTH; d++) {
      const column = qkv + (<usize>(CHANNELS + d) << 2) + head;
      const k = keys + (<usize>(d * padded) << 2);
      for (let t = 0; t < rows; t++) store<f32>(k + (<usize>t << 2), load<f32>(column + <usize>t * stride));
      for (let t = rows; t < padded; t++) store<f32>(k + (<usize>t << 2), 0);
    }
    for (let first = 0; first < rows; first += QUERIES) {
      const count = min(QUERIES, rows - first);
      linear(queries + (<usize>(first * WIDTH) << 2), count, WIDTH, keys, 0, padded, scores, false);
      for (let i = 0; i < count; i++) {
        const s = scores + (<usize>(i * padded) << 2);
        let top = f32x4.splat(-Infinity);
        let j = 0;
        for (; j + 4 <= rows; j += 4) top = f32x4.max(top, v128.load(s + (<usize>j << 2)));
        let largest = max4(top);
        for (; j < rows; j++) largest = max(largest, load<f32>(s + (<usize>j << 2)));
        const shift = f32x4.splat(largest);
        let total = ZERO;
        for (j = 0; j + 4 <= rows; j += 4) {
          const at = s + (<usize>j << 2);
          const e = exp4(f32x4.sub(v128.load(at), shift));
          v128.store(at, e);
          total = f32x4.add(total, e);
        }
        let sum = sum4(total);
        for (; j < rows; j++) {
          const at = s + (<usize>j << 2);
          const e = f32x4.extract_lane(exp4(f32x4.splat(load<f32>(at) - largest)), 0);
          store<f32>(at, e);
          sum += e;
        }
        for (; j < padded; j++) store<f32>(s + (<usize>j << 2), 0);
        const inverse = f32x4.splat(<f32>1 / sum);
        for (j = 0; j < padded; j += 4) {
          const at = s + (<usize>j << 2);
          v128.store(at, f32x4.mul(v128.load(at), inverse));
        }
      }
      linear(scores, count, padded, values, 0, WIDTH, out + (<usize>(first * WIDTH) << 2), false);
    }
    for (let t = 0; t < rows; t++) memory.copy(y + (<usize>(t * CHANNELS) << 2) + head, out + (<usize>(t * WIDTH) << 2), WIDTH << 2);
  }
}

// --- The transformer stack -------------------------------------------------------------------------

/** The tensors of a block, in the order of the weight file. */
const NORM1_W = 0, NORM1_B = 1, QKV_W = 2, QKV_B = 3, OUT_W = 4, OUT_B = 5, NORM2_W = 6, NORM2_B = 7,
  DEPTH_W = 8, DEPTH_B = 9, EXPAND_W = 10, EXPAND_B = 11, PROJECT_W = 12, PROJECT_B = 13;
export const BLOCK_TENSORS = 14;
const FEEDFORWARD = 640;
const KERNEL = 7;

/** The pointer of tensor `i` of the weight table. */
// @ts-ignore: decorator
@inline export function weight(table: usize, i: i32): usize {
  return <usize>load<u32>(table + (<usize>i << 2));
}

/** tiny-voca's `Stack` (no padding mask: one utterance): `layers` blocks, then a layer norm. x [rows,
 * CHANNELS] is changed in place; the output goes to y. */
export function stack(table: usize, first: i32, layers: i32, x: usize, rows: i32, y: usize): void {
  const rotary = rotaryTable(rows);
  const h = scratch(rows * CHANNELS);
  const qkv = scratch(rows * 3 * CHANNELS);
  const inner = scratch(rows * FEEDFORWARD);
  const work = attentionWork(rows);
  for (let l = 0; l < layers; l++) {
    const t = first + l * BLOCK_TENSORS;
    // x = x + out(attention(norm1(x)))
    layerNorm(x, rows, CHANNELS, weight(table, t + NORM1_W), weight(table, t + NORM1_B), h);
    linear(h, rows, CHANNELS, weight(table, t + QKV_W), weight(table, t + QKV_B), 3 * CHANNELS, qkv, false);
    rotate(qkv, rows, rotary);
    attend(qkv, rows, h, work);
    linear(h, rows, CHANNELS, weight(table, t + OUT_W), weight(table, t + OUT_B), CHANNELS, x, true);
    // x = x + project(gelu(expand(depthwise(norm2(x)))))
    layerNorm(x, rows, CHANNELS, weight(table, t + NORM2_W), weight(table, t + NORM2_B), qkv);
    depthwise(qkv, rows, CHANNELS, weight(table, t + DEPTH_W), weight(table, t + DEPTH_B), KERNEL, h);
    linear(h, rows, CHANNELS, weight(table, t + EXPAND_W), weight(table, t + EXPAND_B), FEEDFORWARD, inner, false);
    gelu(inner, rows * FEEDFORWARD);
    linear(inner, rows, FEEDFORWARD, weight(table, t + PROJECT_W), weight(table, t + PROJECT_B), CHANNELS, x, true);
  }
  const norm = first + layers * BLOCK_TENSORS;
  layerNorm(x, rows, CHANNELS, weight(table, norm), weight(table, norm + 1), y);
}

/** tiny-voca's `Predictor` (the duration predictor): x [rows, CHANNELS] to y [rows, outputs]. */
export function predictor(table: usize, first: i32, x: usize, rows: i32, outputs: i32, y: usize): void {
  const P = 128;
  const a = scratch(rows * P);
  const b = scratch(rows * P);
  conv(x, rows, CHANNELS, weight(table, first), weight(table, first + 1), P, 3, a);
  gelu(a, rows * P);
  layerNorm(a, rows, P, weight(table, first + 2), weight(table, first + 3), a);
  conv(a, rows, P, weight(table, first + 4), weight(table, first + 5), P, 3, b);
  gelu(b, rows * P);
  layerNorm(b, rows, P, weight(table, first + 6), weight(table, first + 7), b);
  linear(b, rows, P, weight(table, first + 8), weight(table, first + 9), outputs, y, false);
}
