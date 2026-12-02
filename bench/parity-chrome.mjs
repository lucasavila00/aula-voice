// The determinism check across hosts: the engine and ONNX Runtime Web (one WASM thread) on the same
// cues in Node and in headless Chrome. It prints whether the SHA-256 of each output is the same in both
// hosts and on two runs in each host.
//
//   AULA_VOICE_EXPORTS=... AULA_VOICE_RESULTS=... node bench/parity-chrome.mjs [chrome path]
//
// tiny-voca uses exports/engine/tiny-voca-noise.onnx (the noise is an input); the student uses
// exports/random.onnx (the random-weight student, with its predicted durations).
import { createServer } from "node:http";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { stripTypeScriptTypes } from "node:module";
import { join, resolve } from "node:path";
import puppeteer from "puppeteer-core";
import * as ort from "onnxruntime-web";
import { createEngine } from "../packages/engine/src/engine.ts";
import { runAll } from "./parity-run.mjs";

const ROOT = resolve(import.meta.dirname, "..");
const exportsDir = process.env.AULA_VOICE_EXPORTS;
const results = process.env.AULA_VOICE_RESULTS;
if (!exportsDir || !results) throw new Error("set AULA_VOICE_EXPORTS and AULA_VOICE_RESULTS");
const files = {
  "/engine.wasm": join(ROOT, "packages/engine/build/engine.wasm"),
  "/model/tiny-voca.onnx": join(exportsDir, "engine/tiny-voca-noise.onnx"),
  "/model/tiny-voca.avw": join(exportsDir, "engine/tiny-voca.avw"),
  "/model/tiny-voca.json": join(results, "tiny-voca.json"),
  "/model/student.onnx": join(exportsDir, "random.onnx"),
  "/model/student.avw": join(exportsDir, "engine/student.avw"),
  "/model/student.json": join(results, "kokoro.json"),
};
const sha = async (path) => createHash("sha256").update(await readFile(path)).digest("hex");
const ortWasm = join(ROOT, "bench/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm");
console.log(`ORT Web ${ort.env.versions.web}, ort-wasm-simd-threaded.wasm sha256 ${await sha(ortWasm)}`);
console.log(`engine.wasm sha256 ${await sha(files["/engine.wasm"])}`);

// Node.
ort.env.wasm.numThreads = 1;
const buffer = async (path) => {
  const b = await readFile(path);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const wasm = await WebAssembly.compile(await readFile(files["/engine.wasm"]));
const models = [];
for (const kind of ["tiny-voca", "student"]) {
  models.push({ kind, wasm, weights: await buffer(files[`/model/${kind}.avw`]), onnx: files[`/model/${kind}.onnx`],
    cues: JSON.parse(await readFile(files[`/model/${kind}.json`], "utf8")) });
}
const node = await runAll(ort, createEngine, models);

// Chrome.
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm" };
const server = createServer(async (req, res) => {
  try {
    const url = decodeURIComponent(new URL(req.url, "http://x").pathname);
    if (url === "/engine.js") {
      const source = await readFile(join(ROOT, "packages/engine/src/engine.ts"), "utf8");
      res.writeHead(200, { "content-type": "text/javascript" });
      return res.end(stripTypeScriptTypes(source));
    }
    const path = files[url] ?? join(ROOT, url);
    if (!files[url] && !path.startsWith(join(ROOT, "bench"))) throw new Error("outside");
    res.writeHead(200, { "content-type": TYPES[path.slice(path.lastIndexOf("."))] ?? "application/octet-stream" });
    res.end(await readFile(path));
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const browser = await puppeteer.launch({ executablePath: process.argv[2] ?? "/usr/bin/google-chrome", headless: true,
  protocolTimeout: 0 });
const page = await browser.newPage();
page.on("pageerror", (e) => console.log("page error:", e.message));
await page.goto(`http://127.0.0.1:${server.address().port}/bench/parity.html`);
await page.waitForFunction("window.ready === true", { timeout: 60000 });
const chrome = await page.evaluate(() => window.run());
const version = await browser.version();
await browser.close();
server.close();

// Compare.
let failures = 0;
for (const kind of Object.keys(node)) {
  const rows = { node: node[kind], chrome: chrome[kind] };
  const check = (what, a, b) => {
    const same = JSON.stringify(a) === JSON.stringify(b);
    if (!same) failures++;
    return same;
  };
  const calls = rows.node.length / 2;
  let engineHosts = 0, ortHosts = 0, engineRuns = 0, ortRuns = 0, seedHosts = 0;
  for (let i = 0; i < rows.node.length; i++) {
    const n = rows.node[i], c = rows.chrome[i];
    engineHosts += check("engine", n.engine, c.engine);
    seedHosts += check("seed", n.engineSeed, c.engineSeed);
    ortHosts += check("ort", n.ort, c.ort);
    if (i < calls) {
      engineRuns += check("engine runs", n.engine, rows.node[i + calls].engine) && check("", c.engine, rows.chrome[i + calls].engine);
      ortRuns += check("ort runs", n.ort, rows.node[i + calls].ort) && check("", c.ort, rows.chrome[i + calls].ort);
    }
  }
  console.log(`${kind} (${rows.node.length} calls; ${version}):`);
  console.log(`  engine: Node = Chrome ${engineHosts}/${rows.node.length}, seeded noise ${seedHosts}/${rows.node.length}, ` +
    `run 1 = run 2 ${engineRuns}/${calls}`);
  console.log(`  ORT Web: Node = Chrome ${ortHosts}/${rows.node.length}, run 1 = run 2 ${ortRuns}/${calls}`);
  const vs = rows.node.filter((r) => r.ort && r.engine.audio === r.ort.audio).length;
  console.log(`  engine = ORT Web (audio bytes): ${vs}/${rows.node.length}`);
}
process.exitCode = failures ? 1 : 0;
