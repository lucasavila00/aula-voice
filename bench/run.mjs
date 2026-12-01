// The speed check: each graph of exports/speed on one WebAssembly thread in headless Chrome, on
// the cues of results/kokoro.json and results/tiny-voca.json. Writes results/speed.json.
//
//   node bench/run.mjs [chrome path]
import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { extname, join, resolve } from "node:path";
import puppeteer from "puppeteer-core";

const ROOT = resolve(import.meta.dirname, "..");
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
  ".json": "application/json", ".onnx": "application/octet-stream" };
const server = createServer(async (req, res) => {
  try {
    const path = join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname));
    if (!path.startsWith(ROOT)) throw new Error("outside");
    const body = await readFile(path);
    res.writeHead(200, { "content-type": TYPES[extname(path)] ?? "application/octet-stream",
      "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" });
    res.end(body);
  } catch { res.writeHead(404); res.end(); }
}).listen(0);
const port = server.address().port;

const GRAPHS = [
  ["tiny-voca", "tiny-voca"], ["student", "student"], ["student-b4", "student"], ["student-c192", "student"],
  ["tiny-voca-head", "tiny-voca-head"], ["student-head", "student-head"], ["student-head-b4", "student-head"],
  ["student-head-c192", "student-head"],
];
const browser = await puppeteer.launch({ executablePath: process.argv[2] ?? "/usr/bin/google-chrome", headless: true,
  args: ["--no-sandbox"] });
const page = await browser.newPage();
page.on("console", (m) => console.log("page:", m.text()));
await page.goto(`http://127.0.0.1:${port}/bench/page.html`);
await page.waitForFunction("window.ready === true", { timeout: 60000 });
const results = await page.evaluate((g) => window.runBench(g), GRAPHS);
const meta = { chrome: await browser.version(), userAgent: await browser.userAgent() };
await browser.close();
server.close();
await writeFile(join(ROOT, "results/speed.json"), JSON.stringify({ meta, results }, null, 1));

const geo = (xs) => Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length);
const rtf = (r) => r.seconds / (r.ms / 1000);
console.log(meta.chrome);
for (const [name, rows] of Object.entries(results)) {
  const base = results[name.includes("head") ? "tiny-voca-head" : "tiny-voca"];
  const ratio = geo(rows.map((r, i) => (r.ms / r.seconds) / (base[i].ms / base[i].seconds)));
  console.log(`${name.padEnd(20)} x real time (geo mean) ${geo(rows.map(rtf)).toFixed(1).padStart(6)}   ` +
    `time per audio second vs tiny-voca: ${ratio.toFixed(2)}x   per cue: ${rows.map((r) => rtf(r).toFixed(1)).join(" ")}`);
}
