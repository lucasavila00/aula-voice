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

SENTENCES = ["aula-style-00036", "common-voice-00003", "common-voice-00013", "libritts-r-00020"]
RUNS = {
    "run0": "Run 0: tiny-voca's recipe (RTX 4090)",
    "run1": "Run 1: our model (run1-bf16, RTX 4090)",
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
            if not match or not path.is_dir():
                continue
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
    """The matrix as one HTML page, with no script."""
    e = html.escape
    head = ["<th rowspan=2>Sentence</th>"]
    sub = []
    for run in manifest["runs"]:
        if run["steps"]:
            head.append(f'<th colspan={len(run["steps"])} class=run>{e(run["label"])}</th>')
            sub += [f'<th>{e(run["run"])} {step_label(s["step"])}</th>' for s in run["steps"]]
    head.append("<th rowspan=2 class=run>Kokoro (teacher)</th>")
    rows = []
    for sentence in texts:
        cells = [f"<th class=text><code>{e(sentence)}</code><br>{e(texts[sentence])}</th>"]
        for run in manifest["runs"]:
            for s in run["steps"]:
                cells.append(cell(s["files"].get(sentence), f'{run["run"]} step {s["step"]}: {sentence}'))
        cells.append(cell(manifest["kokoro"].get(sentence), f"Kokoro: {sentence}"))
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><title>aula-voice: listen</title>
<style>
body {{ font-family: sans-serif; margin: 1em; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #ccc; padding: 4px; vertical-align: top; font-size: 13px; }}
th.run {{ background: #eef; }}
th.text {{ text-align: left; min-width: 18em; max-width: 24em; font-weight: normal; position: sticky; left: 0; background: #fff; }}
td small {{ color: #555; }}
audio {{ width: 150px; }}
</style></head><body>
<h1>aula-voice: listen to the training samples</h1>
<p>Rows: validation sentences. Columns: training steps, by run. To see new steps, run
<code>python -m aula_voice.listen build</code> again and reload this page.</p>
<table>
<tr>{"".join(head)}</tr>
<tr>{"".join(sub)}</tr>
{chr(10).join(rows)}
</table></body></html>
"""


def cell(path, label):
    if path is None:
        return f"<td><small>{html.escape(label)}<br>(no file)</small></td>"
    return f'<td><small>{html.escape(label)}</small><br><audio controls preload=none src="{html.escape(path)}"></audio></td>'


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
        if all((out / f"{s}.wav").is_file() for s in texts):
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
