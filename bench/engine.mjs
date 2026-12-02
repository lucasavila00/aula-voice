// The engine's speed check: the engines (Rust: packages/engine-rs, AssemblyScript: packages/engine) and
// ONNX Runtime Web, each on one WebAssembly thread in headless Chrome, on the same model and the same
// cues. For each cue: the median of 3 runs of all its model calls, after one warm-up cue. The engines
// run their default (optimized) build.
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
const ENGINES = { rust: "packages/engine-rs", as: "packages/engine" };
const files = Object.fromEntries(Object.entries(ENGINES).map(([name, dir]) => [`/${name}.wasm`, join(ROOT, dir, "build/engine.wasm")]));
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
    const wrapper = url.match(/^\/(\w+)\.js$/);
    if (wrapper && ENGINES[wrapper[1]]) {
      // The engine's TypeScript wrapper, with its types removed.
      const source = await readFile(join(ROOT, ENGINES[wrapper[1]], "src/engine.ts"), "utf8");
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
  wasm: Object.fromEntries(await Promise.all(Object.keys(ENGINES).map(async (e) => [e, (await stat(files[`/${e}.wasm`])).size]))),
  models: Object.fromEntries(await Promise.all(job.models.map(async (m) =>
    [m.name, { onnx: (await stat(m.onnx)).size, weights: (await stat(m.weights)).size }]))) };
await browser.close();
server.close();
await writeFile(job.out, JSON.stringify({ meta, results }, null, 1));

const geo = (xs) => Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length);
console.log(meta.chrome, Object.entries(meta.wasm).map(([e, n]) => `${e}.wasm ${n} bytes`).join(", "));
for (const [name, r] of Object.entries(results)) {
  const rtf = (rows) => geo(rows.map((x) => x.seconds / (x.ms / 1000)));
  const ratio = (a, b) => geo(r[a].map((x, i) => r[b][i].ms / x.ms));
  console.log(`${name} (${r.ort.length} cues), x real time: ` + ["rust", "as", "ort"].map((e) => `${e} ${rtf(r[e]).toFixed(1)}`).join(", "));
  console.log(`  geometric mean of time ratios: rust ${ratio("rust", "ort").toFixed(2)}x faster than ORT Web, ` +
    `as ${ratio("as", "ort").toFixed(2)}x faster than ORT Web, rust ${ratio("rust", "as").toFixed(2)}x faster than as`);
}
