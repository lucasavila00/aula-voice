// The engine's speed check: the engine (packages/engine) and ONNX Runtime Web, each on one
// WebAssembly thread in headless Chrome, on the same model and the same cues. For each cue: the
// median of 3 runs of all its model calls, after one warm-up cue.
//
//   node bench/engine.mjs job.json [chrome path]
//
// job.json: { "out": "result.json", "models": [{ "name", "kind": "tiny-voca" | "student", "onnx", "weights",
//             "cues" }] }. tiny-voca's cues are results/tiny-voca.json; the student's are results/kokoro.json
// (its graph must take `given_durations`: both runtimes get Kokoro's durations).
import { createServer } from "node:http";
import { readFile, stat, writeFile } from "node:fs/promises";
import { stripTypeScriptTypes } from "node:module";
import { join, resolve } from "node:path";
import puppeteer from "puppeteer-core";

const ROOT = resolve(import.meta.dirname, "..");
const job = JSON.parse(await readFile(process.argv[2], "utf8"));
const files = { "/engine.wasm": join(ROOT, "packages/engine/build/engine.wasm") };
job.models.forEach((m, i) => {
  files[`/model/${i}.onnx`] = m.onnx;
  files[`/model/${i}.avw`] = m.weights;
  files[`/model/${i}.json`] = m.cues;
});
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm" };
const server = createServer(async (req, res) => {
  try {
    const url = decodeURIComponent(new URL(req.url, "http://x").pathname);
    if (url === "/job.json") {
      res.writeHead(200, { "content-type": "application/json" });
      return res.end(JSON.stringify(job.models.map(({ name, kind }) => ({ name, kind }))));
    }
    if (url === "/engine.js") {
      // The engine's TypeScript wrapper, with its types removed.
      const source = await readFile(join(ROOT, "packages/engine/src/engine.ts"), "utf8");
      res.writeHead(200, { "content-type": "text/javascript" });
      return res.end(stripTypeScriptTypes(source));
    }
    const path = files[url] ?? join(ROOT, url);
    if (!files[url] && !path.startsWith(join(ROOT, "bench"))) throw new Error("outside");
    const body = await readFile(path);
    res.writeHead(200, { "content-type": TYPES[path.slice(path.lastIndexOf("."))] ?? "application/octet-stream" });
    res.end(body);
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const port = server.address().port;

const browser = await puppeteer.launch({ executablePath: process.argv[3] ?? "/usr/bin/google-chrome", headless: true,
  protocolTimeout: 0 });
const page = await browser.newPage();
page.on("console", (m) => console.log("page:", m.text()));
page.on("pageerror", (e) => console.log("page error:", e.message));
await page.goto(`http://127.0.0.1:${port}/bench/engine.html`);
await page.waitForFunction("window.ready === true", { timeout: 60000 });
const results = await page.evaluate(() => window.timeAll());
const meta = { chrome: await browser.version(), threads: 1, runs: 3,
  wasm: (await stat(files["/engine.wasm"])).size,
  models: Object.fromEntries(await Promise.all(job.models.map(async (m) =>
    [m.name, { onnx: (await stat(m.onnx)).size, weights: (await stat(m.weights)).size }]))) };
await browser.close();
server.close();
await writeFile(job.out, JSON.stringify({ meta, results }, null, 1));

const geo = (xs) => Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length);
console.log(meta.chrome, `engine.wasm ${meta.wasm} bytes`);
for (const [name, r] of Object.entries(results)) {
  const ratio = geo(r.engine.map((e, i) => r.ort[i].ms / e.ms));
  const rtf = (rows) => geo(rows.map((x) => x.seconds / (x.ms / 1000)));
  console.log(`${name}: engine ${ratio.toFixed(2)}x faster than ONNX Runtime Web (geometric mean over ${r.engine.length} cues); ` +
    `x real time: engine ${rtf(r.engine).toFixed(1)}, ORT ${rtf(r.ort).toFixed(1)}`);
  console.log(`  per cue ms (engine / ORT): ${r.engine.map((e, i) => `${e.ms.toFixed(0)}/${r.ort[i].ms.toFixed(0)}`).join(" ")}`);
}
