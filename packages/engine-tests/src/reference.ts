// A plain JavaScript copy of the body's first part (embeddings, the text encoder, the duration predictor
// and the durations) that follows ONNX Runtime Web 1.31.1's arithmetic step by step (one WASM thread,
// graph optimizations disabled). Each float32 step is rounded by Math.fround. It is slow, but it shows
// whether the op recipes of scripts/ops.ts are enough for byte parity on a whole model part: if this
// copy gives ONNX Runtime's bytes, a parity build of the engine can too, with the same order of
// operations inside its fused kernels.
//
// The recipes (MLAS and the CPU kernels of onnxruntime 1.31.1, wasm SIMD build):
//   MatMul, constant weight  K in blocks of 256; each block summed from +0 in k order; C = S0, then
//                            C = Sj + C; then the bias by the separate Add: y = bias + C
//   MatMul, two activations  the same, with the block size of MLAS's stride rule (strideK below)
//   Conv (kernel 3, Cout > T) im2col (k index = ci * 3 + kx) and the stride rule; then + bias
//   Conv (depthwise, k 7)    M = 1 GEMV: w0x0, then 4 taps one by one (the last T % 4 outputs add them
//                            as ((w1x1 + w2x2) + w3x3) + w4x4), then w5x5, w6x6; then + bias
//   LayerNormalization       Welford's mean and M2 in float32, std = sqrt(M2 / n + eps), (x - mean) / std
//   Softmax                  MLAS's exp, four lane sums, (l0 + l2) + (l1 + l3), the tail, times 1 / sum
//   Erf, Exp                 MLAS's polynomials; Sin, Cos: musl (the same as AssemblyScript's Mathf)
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { readHeader } from "./format.ts";
import { cosf, sinf } from "./musl.ts";

const f = Math.fround;
const scratch = new ArrayBuffer(4);
const asF = new Float32Array(scratch);
const asI = new Int32Array(scratch);
const asint = (x: number) => ((asF[0] = x), asI[0]);
const asfloat = (i: number) => ((asI[0] = i | 0), asF[0]);
const hex = (fraction: string, exponent: number) => f((1 + parseInt(fraction, 16) / 16 ** fraction.length) * 2 ** exponent);
const LOG2E = f(1.44269504088896341), SHIFT = 12582912, LN2_HI = f(-6.93145752e-1), LN2_LO = f(-1.42860677e-6);
const P = [hex("694000", -10), hex("125edc", -7), hex("555b5a", -5), hex("555450", -3), hex("fffff6", -2)];

/** MlasComputeExp: the Exp op. */
export function exp(x: number): number {
  const v = f(Math.min(f(88.7762626647950), Math.max(f(-103.9720840454), x)));
  const biased = f(f(v * LOG2E) + SHIFT);
  const m = f(biased - SHIFT);
  let r = f(f(m * LN2_HI) + v);
  r = f(f(m * LN2_LO) + r);
  const e = asint(biased) << 23;
  let nrm = Math.max(Math.min(e, 0x3f800000), 0xc1000000 | 0);
  const ovf = (e - nrm + 0x3f800000) | 0;
  nrm = (nrm + 0x3f800000) | 0;
  let p = P[0];
  for (const c of P.slice(1)) p = f(f(p * r) + c);
  p = f(f(p * r) + 1);
  p = f(f(p * f(r * asfloat(ovf))) + asfloat(ovf));
  return f(p * asfloat(nrm));
}

function softmaxExp(v: number): number {
  v = f(Math.max(f(-88.3762626647949), v));
  const biased = f(f(v * LOG2E) + SHIFT);
  const m = f(biased - SHIFT);
  let r = f(f(m * LN2_HI) + v);
  r = f(f(m * LN2_LO) + r);
  let p = P[0];
  for (const c of P.slice(1)) p = f(f(p * r) + c);
  p = f(f(p * r) + 1);
  p = f(f(p * r) + 1);
  return f(p * asfloat(((asint(biased) << 23) + 0x3f800000) | 0));
}

/** MlasComputeErf. */
export function erf(x: number): number {
  const a = f(Math.min(f(3.925), Math.abs(x)));
  let r: number;
  if (a <= f(0.921875)) {
    const s = f(a * a);
    r = f(-5.99104969e-4);
    for (const c of [4.99339588e-3, -2.67667342e-2, 1.12818025e-1, -3.76124859e-1, 1.28379151e-1]) r = f(f(r * s) + f(c));
    r = f(f(r * a) + a);
  } else {
    let b = f(1.72948930e-5);
    for (const c of [-3.83208680e-4, 3.88393435e-3, -2.42545605e-2, 1.06777847e-1, 6.34846687e-1, 1.28717512e-1]) b = f(f(b * a) + f(c));
    b = f(f(b * a) + a);
    const z = f(Math.max(f(-b), f(-88.3762626647949)));
    let q = f(f(z * LOG2E) + SHIFT);
    q = f(q - SHIFT);
    let g = f(f(q * LN2_HI) + z);
    g = f(f(q * LN2_LO) + g);
    let y = f(1.38319808e-3);
    for (const c of [8.37550033e-3, 4.16689515e-2, 1.66664466e-1, 4.99999851e-1, 1.0, 1.0]) y = f(f(y * g) + f(c));
    y = f(y * 2 ** q);
    r = f(1 - y);
  }
  return x < 0 || Object.is(x, -0) ? -r : r;
}

/** GELU as exported (Div, Erf, Add, Mul, Mul), in place. */
function gelu(x: Float32Array) {
  const R2 = f(1.4142135381698608);
  for (let i = 0; i < x.length; i++) x[i] = f(f(x[i] * f(erf(f(x[i] / R2)) + 1)) * f(0.5));
}

/** MLAS's slice sizes of a non-packed SGEMM (sgemm.cpp and convolve.cpp, one thread): [StrideN, StrideK]. */
export function strides(n: number, k: number): [number, number] {
  let sn = 128, sk = 128;
  if (n >= k) while (sk / 2 >= k) { sn *= 2; sk /= 2; }
  else while (sn > 16 && sn / 2 >= n) { sk *= 2; sn /= 2; }
  return [sn, sk];
}

/** MLAS's K block size of a non-packed SGEMM. */
export function strideK(n: number, k: number): number {
  return strides(n, k)[1];
}

/** The K blocks of a convolution's GEMM for output column `o` (convolve.cpp): with Cout > T one
 * MlasGemm (blocks of strideK(T, K)); else MlasConvOperation: slices of N and K by the stride rule,
 * and each slice's MlasSgemmOperation splits K again by the rule of its own sizes. */
function convBlocks(cout: number, t: number, k: number, o: number): number[] {
  if (cout > t) {
    const sk = strideK(t, k);
    return Array.from({ length: Math.ceil(k / sk) }, (_, i) => Math.min(sk, k - i * sk));
  }
  const [sn, sk] = strides(t, k);
  const start = Math.floor(o / sn) * sn;
  const countN = Math.min(sn, t - start);
  const blocks: number[] = [];
  for (let k0 = 0; k0 < k; k0 += sk) {
    const countK = Math.min(sk, k - k0);
    const inner = strideK(countN, countK);
    for (let i = 0; i < countK; i += inner) blocks.push(Math.min(inner, countK - i));
  }
  return blocks;
}

/** y [rows, n] = blocked sum over k of a(r, i) * b(i, j). */
function gemm(rows: number, n: number, k: number, block: number, a: (r: number, i: number) => number,
  b: (i: number, j: number) => number): Float32Array {
  const y = new Float32Array(rows * n);
  for (let r = 0; r < rows; r++) for (let j = 0; j < n; j++) {
    let c = 0;
    for (let k0 = 0; k0 < k; k0 += block) {
      let acc = 0;
      for (let i = k0; i < Math.min(k, k0 + block); i++) acc = f(acc + f(b(i, j) * a(r, i)));
      c = k0 === 0 ? acc : f(acc + c);
    }
    y[r * n + j] = c;
  }
  return y;
}

/** MatMul with a constant weight [k, n], then Add(bias, ...). */
function linear(x: Float32Array, rows: number, k: number, w: Float32Array, b: Float32Array, n: number): Float32Array {
  const y = gemm(rows, n, k, 256, (r, i) => x[r * k + i], (i, j) => w[i * n + j]);
  for (let r = 0; r < rows; r++) for (let j = 0; j < n; j++) y[r * n + j] = f(b[j] + y[r * n + j]);
  return y;
}

function layerNorm(x: Float32Array, rows: number, c: number, w: Float32Array, b: Float32Array): Float32Array {
  const y = new Float32Array(rows * c);
  const eps = f(1e-5);
  for (let r = 0; r < rows; r++) {
    let mean = 0, m2 = 0;
    for (let h = 0; h < c; h++) {
      const v = x[r * c + h];
      const d = f(v - mean);
      mean = f(mean + f(d / (h + 1)));
      m2 = f(m2 + f(d * f(v - mean)));
    }
    const std = f(Math.sqrt(f(f(m2 / c) + eps)));
    for (let h = 0; h < c; h++) y[r * c + h] = f(f(f(f(x[r * c + h] - mean) / std) * w[h]) + b[h]);
  }
  return y;
}

function softmaxRow(row: Float32Array) {
  const d = row.length;
  let max = -Infinity;
  for (const v of row) max = Math.max(max, v);
  const e = Array.from(row, (v) => softmaxExp(f(v + f(-max))));
  const body = d >= 4 ? 4 * Math.floor(d / 4) : 0;
  let sum = 0;
  if (body) {
    const lanes = [0, 0, 0, 0];
    for (let i = 0; i < body; i++) lanes[i % 4] = f(lanes[i % 4] + e[i]);
    sum = f(f(lanes[0] + lanes[2]) + f(lanes[1] + lanes[3]));
  }
  for (let i = body; i < d; i++) sum = f(sum + e[i]);
  const scale = f(1 / sum);
  for (let i = 0; i < d; i++) row[i] = f(e[i] * scale);
}

/** Conv with kernel 3, pads 1 (x [T, cin] rows, w in the engine's layout [3, cin, cout]): im2col (k index
 * ci * 3 + kx), MLAS's K blocks, each from +0, chained C = Sj + C; then + bias. */
function conv3(x: Float32Array, t: number, cin: number, w: Float32Array, b: Float32Array, cout: number): Float32Array {
  const k = cin * 3;
  const out = new Float32Array(t * cout);
  for (let o = 0; o < t; o++) {
    const blocks = convBlocks(cout, t, k, o);
    const column = new Float32Array(k);
    for (let i = 0; i < k; i++) {
      const s = o + (i % 3) - 1;
      column[i] = s >= 0 && s < t ? x[s * cin + Math.floor(i / 3)] : 0;
    }
    for (let co = 0; co < cout; co++) {
      let c = 0, k0 = 0;
      for (const size of blocks) {
        let acc = 0;
        for (let i = k0; i < k0 + size; i++) acc = f(acc + f(column[i] * w[((i % 3) * cin + Math.floor(i / 3)) * cout + co]));
        c = k0 === 0 ? acc : f(acc + c);
        k0 += size;
      }
      out[o * cout + co] = f(c + b[co]);
    }
  }
  return out;
}

function depthwise7(x: Float32Array, t: number, c: number, w: Float32Array, b: Float32Array): Float32Array {
  const y = new Float32Array(t * c);
  // MlasConvOperation slices N by 2048 (K = 7); the GEMV of each slice adds the four middle taps of
  // its last (count % 4) outputs in another order.
  const [sliceN] = strides(t, 7);
  const tailOf = (o: number) => {
    const start = Math.floor(o / sliceN) * sliceN;
    const count = Math.min(sliceN, t - start);
    return o - start >= count - (count % 4);
  };
  for (let ch = 0; ch < c; ch++) for (let o = 0; o < t; o++) {
    const term = (k: number) => {
      const s = o + k - 3;
      return f(w[k * c + ch] * (s >= 0 && s < t ? x[s * c + ch] : 0));
    };
    let acc = term(0);
    if (!tailOf(o)) for (let k = 1; k <= 4; k++) acc = f(acc + term(k));
    else acc = f(acc + f(f(f(term(1) + term(2)) + term(3)) + term(4)));
    acc = f(acc + term(5));
    acc = f(acc + term(6));
    y[o * c + ch] = f(acc + b[ch]);
  }
  return y;
}

export interface Weights {
  kind: "tiny-voca" | "student";
  get(name: string): Float32Array;
  vocab: number;
}

/** The tensors of an fp32 engine weight file, by name (in the engine's layouts). */
export async function loadWeights(path: string): Promise<Weights> {
  const bytes = await readFile(resolve(path));
  return weightsFrom(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
}

/** The tensors of an fp32 engine weight file in memory. */
export function weightsFrom(file: ArrayBuffer): Weights {
  const { header, data } = readHeader(file);
  if (header.dtype !== "f32") throw new Error("the reference needs an fp32 weight file");
  const tensors = new Map<string, Float32Array>();
  let at = data;
  for (const [name, shape] of header.tensors) {
    const n = shape.reduce((a, b) => a * b, 1);
    tensors.set(name, new Float32Array(file, at, n));
    at += Math.ceil((n * 4) / 16) * 16;
  }
  return { kind: header.kind, vocab: header.config.vocab, get: (name) => tensors.get(name)! };
}

/** sinf and cosf of arrays. */
export interface Trig { sin(x: Float32Array): Float32Array; cos(x: Float32Array): Float32Array }

/** musl's sinf and cosf (ONNX Runtime's Sin and Cos in WebAssembly are the same code). */
export const musl: Trig = { sin: (x) => x.map(sinf), cos: (x) => x.map(cosf) };

const C = 192, HEADS = 4, WIDTH = 48;

/** The rotary inverse frequencies as the ONNX graphs hold them (a constant [1, 24] that the exporter
 * computed in float32). They are not 1 / 10000^(2i / 48) rounded once: 13 of the 24 differ by 1 to 3
 * ULP. A parity build must take these bits from the graph. */
export const INVERSE_FREQUENCIES = new Float32Array(Uint32Array.of(1065353216, 1060006184, 1055761980, 1050798235, 1046256949,
  1041649018, 1036831949, 1032554324, 1027481237, 1023510243, 1018199495, 1014004726, 1008981770, 1004486377, 999823482,
  995049016, 990720361, 985686830, 981668463, 976394426, 972249692, 967166816, 962717863, 957999346).buffer);

/** The encoder output [T, C] and the duration logits [T, outputs]. */
export function encoderAndLogits(wt: Weights, trig: Trig, ids: number[], stress: number[], voice: number,
  trace: (stage: string, value: Float32Array) => void = () => {}) {
  const t = ids.length;
  const g = (n: string) => wt.get(n);
  let x = new Float32Array(t * C);
  const tokens = g("model.tokens.weight"), voices = g("model.voices.weight");
  for (let i = 0; i < t; i++) for (let c = 0; c < C; c++) {
    let v = tokens[ids[i] * C + c];
    if (wt.kind === "tiny-voca") v = f(v + g("model.stress.weight")[stress[i] * C + c]);
    x[i * C + c] = f(v + voices[voice * C + c]);
  }
  trace("embedding", x);
  // Rotary tables: angle = position * inverse frequency (float32), then musl's cos and sin.
  const angles = new Float32Array(t * 24);
  for (let p = 0; p < t; p++) for (let i = 0; i < 24; i++) angles[p * 24 + i] = f(p * INVERSE_FREQUENCIES[i]);
  const cos = trig.cos(angles), sin = trig.sin(angles);
  const scale = f(1 / f(Math.sqrt(48)));
  const root = f(Math.sqrt(scale));
  for (let l = 0; l < 4; l++) {
    const p = `model.encoder.blocks.${l}`;
    const h = layerNorm(x, t, C, g(`${p}.norm1.weight`), g(`${p}.norm1.bias`));
    trace(`${l} norm1`, h);
    const qkv = linear(h, t, C, g(`${p}.attention.qkv.weight`), g(`${p}.attention.qkv.bias`), 3 * C);
    trace(`${l} qkv`, qkv);
    const attended = new Float32Array(t * C);
    for (let head = 0; head < HEADS; head++) {
      const q = new Float32Array(t * WIDTH), k = new Float32Array(t * WIDTH), v = new Float32Array(t * WIDTH);
      for (let r = 0; r < t; r++) for (let i = 0; i < 24; i++) {
        const c0 = cos[r * 24 + i], s0 = sin[r * 24 + i];
        for (const [out, part] of [[q, 0], [k, 1]] as [Float32Array, number][]) {
          const a = qkv[r * 3 * C + part * C + head * WIDTH + 2 * i], b = qkv[r * 3 * C + part * C + head * WIDTH + 2 * i + 1];
          out[r * WIDTH + 2 * i] = f(f(f(a * c0) - f(b * s0)) * root);
          out[r * WIDTH + 2 * i + 1] = f(f(f(a * s0) + f(b * c0)) * root);
        }
        v[r * WIDTH + 2 * i] = qkv[r * 3 * C + 2 * C + head * WIDTH + 2 * i];
        v[r * WIDTH + 2 * i + 1] = qkv[r * 3 * C + 2 * C + head * WIDTH + 2 * i + 1];
      }
      trace(`${l} rotq ${head}`, q);
      const scores = gemm(t, t, WIDTH, strideK(t, WIDTH), (r, i) => q[r * WIDTH + i], (i, j) => k[j * WIDTH + i]);
      trace(`${l} scores ${head}`, scores.slice());
      for (let r = 0; r < t; r++) {
        const row = scores.subarray(r * t, (r + 1) * t);
        for (let j = 0; j < t; j++) row[j] = f(row[j] + 0);     // the mask: + 0.0
        softmaxRow(row);
      }
      trace(`${l} softmax ${head}`, scores);
      const out = gemm(t, WIDTH, t, strideK(WIDTH, t), (r, i) => scores[r * t + i], (i, j) => v[i * WIDTH + j]);
      for (let r = 0; r < t; r++) for (let d = 0; d < WIDTH; d++) attended[r * C + head * WIDTH + d] = out[r * WIDTH + d];
    }
    const projected = linear(attended, t, C, g(`${p}.attention.out.weight`), g(`${p}.attention.out.bias`), C);
    trace(`${l} attention out`, projected);
    x = x.map((v, i) => f(v + projected[i]));
    const n2 = layerNorm(x, t, C, g(`${p}.norm2.weight`), g(`${p}.norm2.bias`));
    const dw = depthwise7(n2, t, C, g(`${p}.depthwise.weight`), g(`${p}.depthwise.bias`));
    trace(`${l} norm2`, n2);
    trace(`${l} depthwise`, dw);
    const inner = linear(dw, t, C, g(`${p}.expand.weight`), g(`${p}.expand.bias`), 640);
    trace(`${l} expand`, inner);
    gelu(inner);
    trace(`${l} gelu`, inner);
    const back = linear(inner, t, 640, g(`${p}.project.weight`), g(`${p}.project.bias`), C);
    trace(`${l} project`, back);
    x = x.map((v, i) => f(v + back[i]));
    trace(`${l} out`, x);
  }
  const encoder = layerNorm(x, t, C, g("model.encoder.norm.weight"), g("model.encoder.norm.bias"));
  const d = "model.duration";
  const a = conv3(encoder, t, C, g(`${d}.conv1.weight`), g(`${d}.conv1.bias`), 128);
  gelu(a);
  const an = layerNorm(a, t, 128, g(`${d}.norm1.weight`), g(`${d}.norm1.bias`));
  const b = conv3(an, t, 128, g(`${d}.conv2.weight`), g(`${d}.conv2.bias`), 128);
  gelu(b);
  const bn = layerNorm(b, t, 128, g(`${d}.norm2.weight`), g(`${d}.norm2.bias`));
  const outputs = wt.kind === "tiny-voca" ? 2 : 1;
  const logits = linear(bn, t, 128, g(`${d}.out.weight`), g(`${d}.out.bias`), outputs);
  return { encoder, logits };
}

/** The durations from the logits, as the graph: Round((Exp(Clip(x, 0, log 401)) - 1) / speed), at
 * least 1; tiny-voca: 0 for a token that is not a phone, unless its presence logit is positive. */
export function durations(wt: Weights, ids: number[], logits: Float32Array, speed: number): number[] {
  const stride = wt.kind === "tiny-voca" ? 2 : 1;
  const top = f(5.9939613);
  const phones = wt.kind === "tiny-voca" ? wt.get("phone_tokens") : null;
  return ids.map((id, t) => {
    const x = f(Math.min(top, Math.max(0, logits[t * stride])));
    const value = f(f(f(exp(x) - 1)) / f(speed));
    let d = Math.max(1, roundHalfEven(value));
    if (phones && !(phones[id] > 0.5 || logits[t * stride + 1] > 0)) d = 0;
    return d;
  });
}

function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}
