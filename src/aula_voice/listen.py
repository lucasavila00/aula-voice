"""Build a static page to listen to training samples as a matrix.

Rows are the validation sentences. Columns are the training steps, grouped by
run, and Kokoro (the teacher). Each cell is a plain <audio controls> player.

    uv run python -m aula_voice.listen build --root /path/to/aula-voice
    python -m http.server --bind 127.0.0.1 --directory runs/listen/site 8765

`build` does this:
1. Copies the run 1 samples from Google Drive (rclone). The training writes
   them at each milestone.
2. Speaks the sentences with each run 0 checkpoint on Drive that has no
   samples yet (scripts/render_run0.py, with tiny-voca's Python, on the CPU).
   A step that has all its files is never made again.
3. Writes manifest.json and index.html in the site folder.

To see new checkpoints, run `build` again and reload the page.
"""

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SENTENCES = ["aula-style-00036", "common-voice-00003", "libritts-r-00020"]
RUNS = {
    "run0": "run 0 (tiny-voca)",
    "run1": "run 1 (ours, run1-bf16)",
}
DRIVE_RUN0 = "aula-drive:aula-voice/runs/run0"
DRIVE_RUN1 = "aula-drive:aula-voice/runs/run1-bf16"
STEP = re.compile(r"^step-(\d{8})$")


def scan(site, sentences=SENTENCES):
    """Find the wav files in the site folder. Returns the manifest: for each run,
    its steps in order, and for each step the file of each sentence (None when
    there is no file). Kokoro has one file for each sentence."""
    site = Path(site)
    runs = []
    for run, label in RUNS.items():
        steps = []
        folder = site / run
        for path in sorted(folder.iterdir()) if folder.is_dir() else []:
            match = STEP.match(path.name)
            if not match or not path.is_dir() or int(match.group(1)) % 10_000:
                continue  # only every 10k steps, the same steps for both runs
            files = {s: f"{run}/{path.name}/{s}.wav" if (path / f"{s}.wav").is_file() else None for s in sentences}
            if any(files.values()):
                steps.append({"step": int(match.group(1)), "files": files})
        steps.sort(key=lambda step: step["step"])
        runs.append({"run": run, "label": label, "steps": steps})
    kokoro = {s: f"kokoro/{s}.wav" if (site / "kokoro" / f"{s}.wav").is_file() else None for s in sentences}
    return {"runs": runs, "kokoro": kokoro}


def step_label(step):
    return f"{step // 1000}k" if step % 1000 == 0 else str(step)


def page(manifest, texts):
    """One block for each sentence: a table with a column for each step and a row
    for each run (the same step is in the same column), and a last row for Kokoro.
    Each cell has a plain <audio controls> player. The small script (SCRIPT) makes
    the cells "speakers" to switch between while one sentence loops."""
    e = html.escape
    steps = sorted({s["step"] for run in manifest["runs"] for s in run["steps"]})
    head = "<th></th>" + "".join(f"<th>{step_label(step)}</th>" for step in steps)
    blocks = []
    for sentence in texts:
        rows = []
        for run in manifest["runs"]:
            files = {s["step"]: s["files"].get(sentence) for s in run["steps"]}
            cells = "".join(cell(files.get(step), f'{run["run"]} {step_label(step)}') for step in steps)
            rows.append(f'<tr><th class=run>{e(run["label"])}</th>{cells}</tr>')
        teacher = cell(manifest["kokoro"].get(sentence), "Kokoro", f" colspan={max(len(steps), 1)}")
        rows.append(f"<tr><th class=run>Kokoro (teacher)</th>{teacher}</tr>")
        blocks.append(f"""<section>
<h2>{e(texts[sentence])}</h2>
<p><code>{e(sentence)}</code> <button class=play hidden>Play</button></p>
<table>
<tr>{head}</tr>
{chr(10).join(rows)}
</table>
</section>""")
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><title>aula-voice: listen</title>
<style>
body {{ font-family: sans-serif; margin: 1em; }}
section {{ margin-bottom: 2em; }}
h2 {{ font-size: 18px; margin-bottom: 0; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #ccc; padding: 4px; vertical-align: top; font-size: 13px; }}
th.run {{ text-align: left; background: #eef; white-space: nowrap; }}
td small {{ color: #555; }}
audio {{ width: 150px; }}
.js audio {{ display: none; }}
.js td.cell {{ cursor: pointer; }}
.js td.cell:hover {{ background: #f4f4ff; }}
td.selected {{ background: #ffe9a8 !important; outline: 2px solid #c80; }}
section.playing h2 {{ color: #a50; }}
</style></head><body>
<h1>aula-voice: listen to the training samples</h1>
<p>One block for each validation sentence. Columns: training steps. Rows: runs, then Kokoro. To see new steps, run
<code>python -m aula_voice.listen build</code> again and reload this page.</p>
<p class=help hidden>Play loops the sentence. Click a cell to hear it from the same point of the speech.</p>
{chr(10).join(blocks)}
<script>{SCRIPT}</script>
</body></html>
"""


def cell(path, label, span=""):
    if path is None:
        return f"<td{span}><small>{html.escape(label)}<br>(no file)</small></td>"
    return (f'<td class=cell{span}><small>{html.escape(label)}</small><br>'
            f'<audio controls loop preload=none src="{html.escape(path)}"></audio></td>')


# One sound at a time. Play loops the selected cell of a sentence. A click on another
# cell of the playing sentence goes on at the same fraction of the speech.
SCRIPT = """
document.body.classList.add('js');
document.querySelector('.help').hidden = false;
let current = null;  // the <audio> that plays

function grid(section) {
  return [...section.querySelectorAll('tr')].map(tr => [...tr.querySelectorAll('td.cell')]).filter(r => r.length);
}
function selected(section) {
  return section.querySelector('td.selected') || section.querySelector('td.cell');
}
function select(td) {
  const section = td.closest('section');
  section.querySelectorAll('td.selected').forEach(c => c.classList.remove('selected'));
  td.classList.add('selected');
}
function stop() {
  if (!current) return;
  current.pause();
  const section = current.closest('section');
  section.classList.remove('playing');
  section.querySelector('.play').textContent = 'Play';
  current = null;
}
function play(td) {
  const section = td.closest('section'), audio = td.querySelector('audio');
  let fraction = 0;
  if (current && current.closest('section') === section && current.duration) {
    fraction = current.currentTime / current.duration;
  }
  if (current !== audio) stop();
  select(td);
  section.querySelectorAll('audio').forEach(a => { if (a.preload !== 'auto') { a.preload = 'auto'; a.load(); } });
  current = audio;
  section.classList.add('playing');
  section.querySelector('.play').textContent = 'Stop';
  const start = () => {
    if (current !== audio) return;
    audio.currentTime = fraction * audio.duration || 0;
    audio.play();
  };
  if (audio.readyState >= 1) start(); else audio.addEventListener('loadedmetadata', start, {once: true});
}
function toggle(section) {
  if (current && current.closest('section') === section) stop();
  else if (selected(section)) play(selected(section));
}
document.querySelectorAll('section').forEach(section => {
  const button = section.querySelector('.play');
  button.hidden = false;
  button.addEventListener('click', () => toggle(section));
  const run1 = grid(section)[1] || grid(section)[0];
  if (run1) run1[run1.length - 1].classList.add('selected');  // start at the newest step of run 1
});
document.querySelectorAll('td.cell').forEach(td => td.addEventListener('click', () => {
  const section = td.closest('section');
  if (current && current.closest('section') === section && current === td.querySelector('audio')) stop();
  else play(td);
}));
"""


def read_texts(path, sentences=SENTENCES):
    texts = {}
    with open(path) as lines:
        for line in lines:
            row = json.loads(line)
            if row["id"] in sentences:
                texts[row["id"]] = row["text"]
    return {s: texts.get(s, "") for s in sentences}


def rclone(*args):
    subprocess.run(["rclone", *args], check=True)


def pull_run1(site, cache):
    """Copy the run 1 samples from Drive, then into the site folder."""
    samples = cache / "run1-samples"
    rclone("copy", f"{DRIVE_RUN1}/samples", str(samples))
    for path in samples.glob("step-*/*.wav"):
        copy(path, site / "run1" / path.parent.name / path.name)
    for path in samples.glob("*.kokoro.wav"):
        copy(path, site / "kokoro" / path.name.replace(".kokoro.wav", ".wav"))


def copy(source, target):
    if target.is_file() and target.stat().st_size == source.stat().st_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def render_run0(site, cache, root, texts):
    """Speak the sentences with each run 0 checkpoint on Drive that has no samples."""
    listing = subprocess.run(["rclone", "lsf", DRIVE_RUN0, "--include", "step-*.pt"],
                             check=True, capture_output=True, text=True).stdout.split()
    python = root / "data/run0/venv/bin/python"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TINY_VOCA_FRONTEND": "own",
           "DIZIONE_DATA": str(root / "data/run0/tiny-voca-weights/phonemizer")}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(texts, handle)
    for name in sorted(listing):
        out = site / "run0" / name.removesuffix(".pt")
        # Run 1 writes samples every 10k steps; show run 0 at the same steps.
        if int(name[5:13]) % 10_000 or all((out / f"{s}.wav").is_file() for s in texts):
            continue
        checkpoint = cache / "run0" / name
        rclone("copyto", f"{DRIVE_RUN0}/{name}", str(checkpoint))
        subprocess.run(["nice", "-n", "19", str(python), str(Path(__file__).parents[2] / "scripts/render_run0.py"),
                        str(checkpoint), str(out), handle.name], check=True, env=env)
        checkpoint.unlink()
    os.unlink(handle.name)


def write_site(site, texts):
    manifest = scan(site, list(texts))
    manifest["sentences"] = [{"id": s, "text": t} for s, t in texts.items()]
    (site / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (site / "index.html").write_text(page(manifest, texts))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the aula-voice checkout with data/ and runs/")
    parser.add_argument("--site", type=Path, help="default: ROOT/runs/listen/site")
    parser.add_argument("--no-pull", action="store_true", help="only write the page from the files there are")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    site = (args.site or root / "runs/listen/site").resolve()
    cache = site.parent / "cache"
    site.mkdir(parents=True, exist_ok=True)
    texts = read_texts(root / "data/texts/train.jsonl")
    if not args.no_pull:
        pull_run1(site, cache)
        render_run0(site, cache, root, texts)
    manifest = write_site(site, texts)
    for run in manifest["runs"]:
        print(f'{run["run"]}: steps {[s["step"] for s in run["steps"]]}', file=sys.stderr)
    print(f"Wrote {site / 'index.html'}", file=sys.stderr)


if __name__ == "__main__":
    main()
