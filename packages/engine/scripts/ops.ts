// The op-by-op parity check: for each op of our models, which float32 formula gives ONNX Runtime Web's
// bytes (1.31.1, one WASM thread)? For each op it runs a one-op graph (scripts/op_graphs.py) with all
// graph optimizations and with none, and compares the bytes with:
//   engine  the engine's own kernel (its exported `linear`, `layerNorm`, `gelu`, or its formula)
//   recipe  a plain JavaScript copy of ONNX Runtime's arithmetic (MLAS and the CPU kernels of 1.31.1,
//           in float32 by Math.fround after each step), the formula that a parity build must use
//
//   uv run python packages/engine/scripts/op_graphs.py <ops>
//   node packages/engine/scripts/ops.ts <ops> [out.json]
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import * as ort from "onnxruntime-web";
import { readFileSync } from "node:fs";
import { difference, random } from "../../engine-tests/src/fixtures.ts";

const wasmBytes = readFileSync(resolve(import.meta.dirname, "../build/engine.wasm"));

ort.env.wasm.numThreads = 1;
const [folder, outPath] = process.argv.slice(2);
const ROWS = 37;
const f = Math.fround;

// --- Float32 helpers ---------------------------------------------------------------------------------
const scratch = new ArrayBuffer(4);
const asF = new Float32Array(scratch);
const asI = new Int32Array(scratch);
const asint = (x: number) => ((asF[0] = x), asI[0]);
const asfloat = (i: number) => ((asI[0] = i | 0), asF[0]);
/** A hexadecimal float 0x1.<hex>p<exp> as float32. */
const hex = (fraction: string, exponent: number) => f((1 + parseInt(fraction, 16) / 16 ** fraction.length) * 2 ** exponent);

/** The weights of op_graphs.py (the same generator). */
const lcg = (seed: number, count: number) => {
  const next = random(seed);
  return Float32Array.from({ length: count }, () => f(next()));
};
// As numpy: a float32 array times a Python float is computed in float32.
const scaled = (a: Float32Array, s: number) => a.map((v) => f(f(s) * v));

// --- ONNX Runtime's arithmetic (the recipes) ---------------------------------------------------------

/** MLAS packed SGEMM: K in blocks of 256, each block summed from +0 in k order; C = S0, then C = Sj + C.
 * `bias` first (Gemm, after MatMulAddFusion) or last (MatMul then Add). */
function gemmRecipe(x: Float32Array, w: Float32Array, b: Float32Array, rows: number, k: number, n: number, biasFirst: boolean,
  strideK = 256): Float32Array {
  const y = new Float32Array(rows * n);
  for (let r = 0; r < rows; r++) {
    for (let j = 0; j < n; j++) {
      let c = biasFirst ? b[j] : NaN;
      for (let k0 = 0; k0 < k; k0 += strideK) {
        let acc = 0;
        for (let i = k0; i < Math.min(k, k0 + strideK); i++) acc = f(acc + f(w[i * n + j] * x[r * k + i]));
        c = Number.isNaN(c) ? acc : f(acc + c);
      }
      y[r * n + j] = biasFirst ? c : f(b[j] + c);
    }
  }
  return y;
}

/** The engine's `linear` order, as a check of this copy: the bias first, then k in order. */
function engineLinearOrder(x: Float32Array, w: Float32Array, b: Float32Array, rows: number, k: number, n: number) {
  const y = new Float32Array(rows * n);
  for (let r = 0; r < rows; r++) for (let j = 0; j < n; j++) {
    let a = b[j];
    for (let i = 0; i < k; i++) a = f(a + f(x[r * k + i] * w[i * n + j]));
    y[r * n + j] = a;
  }
  return y;
}

/** LayerNormalization's scalar path (layer_norm_impl.cc): Welford's mean and M2, then a division. */
function layerNormRecipe(x: Float32Array, w: Float32Array, b: Float32Array, rows: number, c: number) {
  const y = new Float32Array(rows * c);
  for (let r = 0; r < rows; r++) {
    let mean = 0, m2 = 0;
    for (let h = 0; h < c; h++) {
      const v = x[r * c + h];
      const d = f(v - mean);
      mean = f(mean + f(d / (h + 1)));
      m2 = f(m2 + f(d * f(v - mean)));
    }
    const std = f(Math.sqrt(f(f(m2 / c) + f(1e-5))));
    for (let h = 0; h < c; h++) y[r * c + h] = f(f(f(f(x[r * c + h] - mean) / std) * w[h]) + b[h]);
  }
  return y;
}

const LOG2E = f(1.44269504088896341), SHIFT = 12582912, LN2_HI = f(-6.93145752e-1), LN2_LO = f(-1.42860677e-6);
const P = [hex("694000", -10), hex("125edc", -7), hex("555b5a", -5), hex("555450", -3), hex("fffff6", -2)];

/** MlasComputeExp (compute.cpp), the Exp op. */
function expRecipe(x: number): number {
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

/** The exp of MlasComputeSoftmax (compute.cpp): v = x - max, no overflow path. */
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

/** MlasComputeSoftmax on one row: four lane sums, (a0 + a2) + (a1 + a3), then the tail; times 1 / sum. */
function softmaxRecipe(x: Float32Array, d: number): Float32Array {
  const y = new Float32Array(x.length);
  for (let r = 0; r < x.length / d; r++) {
    const row = x.subarray(r * d, (r + 1) * d);
    let max = -Infinity;
    for (const v of row) max = Math.max(max, v);
    const e = Array.from(row, (v) => softmaxExp(f(v + f(-max))));
    let sum: number;
    const body = d >= 4 ? 4 * Math.floor(d / 4) : 0;
    if (body) {
      const lanes = [0, 0, 0, 0];
      for (let i = 0; i < body; i++) lanes[i % 4] = f(lanes[i % 4] + e[i]);
      sum = f(f(lanes[0] + lanes[2]) + f(lanes[1] + lanes[3]));
    } else sum = 0;
    for (let i = body; i < d; i++) sum = f(sum + e[i]);
    const scale = f(1 / sum);
    for (let i = 0; i < d; i++) y[r * d + i] = f(e[i] * scale);
  }
  return y;
}

/** MlasComputeErf (erf.cpp). */
function erfRecipe(x: number): number {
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

/** GELU: unfused (Div, Erf, Add, Mul, Mul) or com.microsoft Gelu after GeluFusion. */
function geluRecipe(x: number, fused: boolean): number {
  if (fused) return f(f(f(0.5) * x) * f(erfRecipe(f(x * f(0.70710677))) + 1));
  return f(f(x * f(erfRecipe(f(x / f(1.4142135381698608))) + 1)) * f(0.5));
}

/** The depthwise convolution (group = C, kernel 7, pads 3): im2col and MLAS's M = 1 GEMV, then + bias.
 * The last T % 4 outputs add their middle 4 taps as ((w1x1 + w2x2) + w3x3) + w4x4. */
function depthwiseRecipe(x: Float32Array, w: Float32Array, b: Float32Array, c: number, t: number): Float32Array {
  const y = new Float32Array(c * t);
  const tail = t - (t % 4);
  for (let ch = 0; ch < c; ch++) {
    for (let o = 0; o < t; o++) {
      const term = (k: number) => {
        const s = o + k - 3;
        return f(w[ch * 7 + k] * (s >= 0 && s < t ? x[ch * t + s] : 0));
      };
      let acc = term(0);
      if (o < tail) for (let k = 1; k <= 4; k++) acc = f(acc + term(k));
      else acc = f(acc + f(f(f(term(1) + term(2)) + term(3)) + term(4)));
      acc = f(acc + term(5));
      acc = f(acc + term(6));
      y[ch * t + o] = f(acc + b[ch]);
    }
  }
  return y;
}

/** The convolution with kernel 3 (Cout 128 > T: im2col, then a non-packed SGEMM; K = Cin * 3 in blocks
 * of 256 for N = T <= 64), then + bias. */
function conv3Recipe(x: Float32Array, w: Float32Array, b: Float32Array, cin: number, cout: number, t: number) {
  const k = cin * 3;
  const strideK = t <= 16 ? 1024 : t <= 32 ? 512 : t <= 64 ? 256 : 128;
  const y = new Float32Array(cout * t);
  for (let co = 0; co < cout; co++) for (let o = 0; o < t; o++) {
    let c = NaN;
    for (let k0 = 0; k0 < k; k0 += strideK) {
      let acc = 0;
      for (let i = k0; i < Math.min(k, k0 + strideK); i++) {
        const ci = Math.floor(i / 3), kx = i % 3, s = o + kx - 1;
        acc = f(acc + f(w[co * k + i] * (s >= 0 && s < t ? x[ci * t + s] : 0)));
      }
      c = Number.isNaN(c) ? acc : f(acc + c);
    }
    y[co * t + o] = f(c + b[co]);
  }
  return y;
}

// --- The engine's kernels ------------------------------------------------------------------------------

const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { abort: () => { throw new Error("abort"); } } });
const engine = instance.exports as any;
const put = (values: ArrayLike<number>) => {
  const at = engine.testBuffer(values.length);
  new Float32Array(engine.memory.buffer, at, values.length).set(values);
  return at;
};
const get = (at: number, n: number) => new Float32Array(engine.memory.buffer, at, n).slice();

const mathfPath = resolve(import.meta.dirname, "../build/mathf.wasm");
if (!existsSync(mathfPath)) {
  execFileSync("npx", ["asc", resolve(import.meta.dirname, "../test/parity/mathf.ts"), "-o", mathfPath, "-O3", "--runtime", "stub"],
    { cwd: resolve(import.meta.dirname, ".."), stdio: "inherit" });
}
const mathf = (await WebAssembly.instantiate(await readFile(mathfPath), { env: { abort: () => {} } })).instance.exports as any;
function scalar(op: number, x: Float32Array): Float32Array {
  const at = mathf.buffer(x.length);
  new Float32Array(mathf.memory.buffer, at, x.length).set(x);
  mathf.apply(op, at, x.length);
  return new Float32Array(mathf.memory.buffer, at, x.length).slice();
}

// --- Run -----------------------------------------------------------------------------------------------

const sessions: Record<string, Record<string, ort.InferenceSession>> = {};
async function run(name: string, level: "all" | "disabled", feeds: Record<string, ort.Tensor>): Promise<Float32Array> {
  sessions[name] ??= {};
  sessions[name][level] ??= await ort.InferenceSession.create(resolve(folder, `${name}.onnx`),
    { executionProviders: ["wasm"], graphOptimizationLevel: level });
  return (await sessions[name][level].run(feeds)).y.data as Float32Array;
}
const tensor = (data: Float32Array, dims: number[]) => new ort.Tensor("float32", data, dims);

interface Row { op: string; level: string; against: string; identical: number; maxUlp: number; snr: number }
const rows: Row[] = [];
function record(op: string, level: string, against: string, ours: Float32Array, reference: Float32Array) {
  const d = difference(ours, reference);
  rows.push({ op, level, against, identical: d.identical / d.samples, maxUlp: d.maxUlp, snr: d.snr });
}

for (const [k, n] of [[192, 576], [192, 192], [192, 640], [640, 192], [128, 2], [128, 1], [256, 1202], [3, 192], [256, 768],
  [768, 256], [192, 98], [192, 36], [192, 3]]) {
  const name = `linear_${k}x${n}`;
  const w = scaled(lcg(1000 * k + n, k * n), 0.2);
  const b = scaled(lcg(7 + n, n), 0.2);
  const x = scaled(lcg(k + 17, ROWS * k), 2);
  const y = engine.testBuffer(ROWS * n);
  engine.linear(put(x), ROWS, k, put(w), put(b), n, y, 0);
  const ours = get(y, ROWS * n);
  for (const level of ["disabled", "all"] as const) {
    const reference = await run(name, level, { x: tensor(x, [1, ROWS, k]) });
    record(name, level, "engine", ours, reference);
    // A static shape: MatMulAddFusion makes a Gemm under "all" (the bias first). Our models have a
    // dynamic length, so they keep MatMul then Add.
    record(name, level, "recipe", gemmRecipe(x, w, b, ROWS, k, n, level === "all"), reference);
  }
  record(name, "-", "engine = its JS order", engineLinearOrder(x, w, b, ROWS, k, n), ours);
}

for (const c of [128, 192, 256]) {
  const w = lcg(31 + c, c).map((v) => f(1 + f(f(0.2) * v)));
  const b = scaled(lcg(37 + c, c), 0.2);
  const x = Float32Array.from(lcg(c + 3, ROWS * c), (v, i) => f(3 * v + (i % c === 0 ? 5 : 0.3)));
  const y = engine.testBuffer(ROWS * c);
  engine.layerNorm(put(x), ROWS, c, put(w), put(b), y);
  const ours = get(y, ROWS * c);
  for (const level of ["disabled", "all"] as const) {
    const reference = await run(`layernorm_${c}`, level, { x: tensor(x, [1, ROWS, c]) });
    record(`layernorm_${c}`, level, "engine", ours, reference);
    record(`layernorm_${c}`, level, "recipe", layerNormRecipe(x, w, b, ROWS, c), reference);
  }
}

{
  const x = scaled(lcg(99, 4 * ROWS * ROWS), 12);
  for (const level of ["disabled", "all"] as const) {
    const reference = await run("softmax", level, { x: tensor(x, [4, ROWS, ROWS]) });
    record("softmax", level, "recipe", softmaxRecipe(x, ROWS), reference);
  }
}

// Element-wise ops on many values: a sweep and random values.
const sweep = (lo: number, hi: number, n: number) => Float32Array.from({ length: n }, (_, i) => f(lo + ((hi - lo) * i) / (n - 1)));
const elementwise: [string, Float32Array, (x: number) => number, number][] = [
  ["exp", sweep(-20, 6, 40001), expRecipe, 0],
  ["sin", sweep(-60, 60, 40001), (x) => f(Math.sin(x)), 1],
  ["cos", sweep(-60, 60, 40001), (x) => f(Math.cos(x)), 2],
  ["log", sweep(1e-3, 700, 40001), (x) => f(Math.log(x)), 3],
  ["sqrt", sweep(0, 100, 40001), (x) => f(Math.sqrt(x)), 4],
  ["erf", sweep(-5, 5, 40001), erfRecipe, -1],
];
for (const [op, x, recipe, mathfOp] of elementwise) {
  for (const level of ["disabled", "all"] as const) {
    const reference = await run(op, level, { x: tensor(x, [x.length]) });
    record(op, level, op === "exp" || op === "erf" ? "recipe" : "correctly rounded", x.map(recipe), reference);
    if (mathfOp >= 0) record(op, level, "engine (AssemblyScript Mathf)", scalar(mathfOp, x), reference);
  }
}
{
  const x = sweep(-8, 8, 40001);
  const at = put(x);
  engine.gelu(at, x.length);
  const ours = get(at, x.length);
  for (const level of ["disabled", "all"] as const) {
    const reference = await run("gelu", level, { x: tensor(x, [x.length]) });
    record("gelu", level, "engine", ours, reference);
    record("gelu", level, "recipe (unfused)", x.map((v) => geluRecipe(v, false)), reference);
    record("gelu", level, "recipe (fused Gelu)", x.map((v) => geluRecipe(v, true)), reference);
  }
}
{
  const w = scaled(lcg(9, 192 * 7), 0.2);
  const b = scaled(lcg(11, 192), 0.2);
  const x = scaled(lcg(13, 192 * ROWS), 2);
  for (const level of ["disabled", "all"] as const) {
    const reference = await run("depthwise7", level, { x: tensor(x, [1, 192, ROWS]) });
    record("depthwise7", level, "recipe", depthwiseRecipe(x, w, b, 192, ROWS), reference);
  }
  const w3 = scaled(lcg(3, 128 * 192 * 3), 0.2);
  const b3 = scaled(lcg(5, 128), 0.2);
  for (const level of ["disabled", "all"] as const) {
    const reference = await run("conv3", level, { x: tensor(x, [1, 192, ROWS]) });
    record("conv3", level, "recipe", conv3Recipe(x, w3, b3, 192, 128, ROWS), reference);
  }
}
{
  // MatMul of two activations: K = 48 (scores) and K = ROWS (values), one block each.
  const a = scaled(lcg(41, 4 * ROWS * 48), 2), c = scaled(lcg(43, 4 * 48 * ROWS), 2);
  const zero = new Float32Array(Math.max(ROWS, 48));
  const recipe = (x: Float32Array, y: Float32Array, m: number, k: number, n: number) => {
    const out = new Float32Array(4 * m * n);
    for (let h = 0; h < 4; h++) out.set(gemmRecipe(x.subarray(h * m * k), y.subarray(h * k * n), zero, m, k, n, false)
      .map((v, i) => v), h * m * n);
    return out;
  };
  for (const level of ["disabled", "all"] as const) {
    const reference = await run("matmul_48", level, { a: tensor(a, [4, ROWS, 48]), c: tensor(c, [4, 48, ROWS]) });
    record("matmul_48", level, "recipe", recipe(a, c, ROWS, 48, ROWS), reference);
    const v = scaled(lcg(47, 4 * ROWS * 48), 2), s = scaled(lcg(53, 4 * ROWS * ROWS), 1);
    const reference2 = await run("matmul_values", level, { a: tensor(s, [4, ROWS, ROWS]), c: tensor(v, [4, ROWS, 48]) });
    record("matmul_values", level, "recipe", recipe(s, v, ROWS, ROWS, 48), reference2);
  }
}

console.log(`ORT Web ${ort.env.versions.web}, one thread. Share of bit-identical float32 values:`);
console.log(`${"op".padEnd(18)} ${"level".padEnd(9)} ${"against".padEnd(30)} ${"identical".padStart(9)} ${"max ULP".padStart(10)}`);
for (const r of rows) {
  console.log(`${r.op.padEnd(18)} ${r.level.padEnd(9)} ${r.against.padEnd(30)} ${(100 * r.identical).toFixed(2).padStart(8)}% ` +
    `${String(r.maxUlp).padStart(10)}`);
}
if (outPath) await writeFile(outPath, JSON.stringify(rows, null, 1));
