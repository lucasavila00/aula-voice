// The speed check of the gate: any ONNX graphs on one WebAssembly thread in headless Chrome, on the
// model calls of each cue. aula_voice.evaluate writes the job and reads the result.
//
//   node bench/time.mjs job.json [chrome path]
//
// job.json: { "graphs": [{ "name", "kind": "student" | "tiny-voca", "path", "voice" }],
//             "cues": [{ "id", "student": [{ "input_ids", "given_durations"? }], "tiny": [{ "ids", "stress" }] }],
//             "out": "result.json" }
// The result has, for each graph and cue, the median time of 3 runs (ms) and the audio length (s).
import { createServer } from "node:http";
import { readFile, rename, writeFile } from "node:fs/promises";
import { extname, join, resolve } from "node:path";
import puppeteer from "puppeteer-core";

const ROOT = resolve(import.meta.dirname, "..");
const job = JSON.parse(await readFile(process.argv[2], "utf8"));
const TYPES = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm" };
const server = createServer(async (req, res) => {
  try {
    const url = decodeURIComponent(new URL(req.url, "http://x").pathname);
    let path;
    if (url === "/job.json") {
      res.writeHead(200, { "content-type": "application/json" });
      return res.end(JSON.stringify({ graphs: job.graphs.map(({ name, kind, voice }) => ({ name, kind, voice })),
        cues: job.cues }));
    }
    const graph = url.match(/^\/graph\/(\d+)\.onnx$/);
    if (graph) path = job.graphs[Number(graph[1])].path;
    else {
      path = join(ROOT, url);
      if (!path.startsWith(join(ROOT, "bench"))) throw new Error("outside");
    }
    const body = await readFile(path);
    res.writeHead(200, { "content-type": TYPES[extname(path)] ?? "application/octet-stream" });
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
await page.goto(`http://127.0.0.1:${port}/bench/time.html`);
await page.waitForFunction("window.ready === true", { timeout: 60000 });
const results = await page.evaluate(() => window.timeAll());
const meta = { chrome: await browser.version(), threads: 1, runs: 3 };
await browser.close();
server.close();
await writeFile(`${job.out}.part`, JSON.stringify({ meta, results }, null, 1));
await rename(`${job.out}.part`, job.out);
console.log(`wrote ${job.out}`);
