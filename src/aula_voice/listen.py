"""Build a static page to listen to the training runs on a set of probe texts.

One block for each probe text. In it, a table: the columns are the training
steps (every 10k), the rows are the runs (RUNS) and Kokoro (the teacher). Each
cell is a link to its audio file. One shared player of the page plays the cell
that you click: the page gets an audio file only when you play it. Under the
blocks, charts of the losses.

The inputs of the page are in git, in `listen/` (an exception to the rule of no
audio in git: the checkpoints on Drive will be deleted):
    listen/probes.json                            the probe texts and why each one is there
    listen/probe-tokens.json                      the token ids of each probe, fixed (see below)
    listen/audio/<run>/step-XXXXXXXX/<probe>.flac  one folder for each run of RUNS
    listen/audio/kokoro/<probe>.flac
    listen/metrics/<run>.jsonl                    the chart series only, in bins of 500 steps

    uv run --frozen python -m aula_voice.listen pull --root /path/to/aula-voice   # needs Drive
    uv run --frozen python -m aula_voice.listen site --root /path/to/aula-voice   # listen/ only
    python -m http.server --bind 127.0.0.1 --directory runs/listen/site 8765

`pull` adds what is new, on the CPU, under `nice`. A file that is there is not made
again (to change a probe text, delete the audio of that probe).
1. Reads the token ids of each probe from listen/probe-tokens.json, and speaks
   each probe with Kokoro bf_emma, as aula calls it.
2. For each run 1, run 2 and run 3 milestone (every 10k steps) on Google Drive: downloads it,
   speaks the probes from the same token ids (voice 0, speed 1), deletes it.
3. For each run 0 checkpoint (every 10k steps) on Drive: the same, with
   tiny-voca and its own front end (scripts/render_run0.py, tiny-voca's Python).
4. Copies each run's metrics.jsonl from Drive and keeps the chart series.

`site` writes index.html and manifest.json, and copies the audio, into the site
folder. `build` is `pull` then `site`. To see new checkpoints, run `build` again
and reload the page.

The token ids of the probes are fixed in listen/probe-tokens.json, so that each
step gets the same input. A change of the aula pin does not change them. They
were made by aula's own text code (`aula tokens`, aula_voice.aula_text) at the
pin in the file. If the probe ids must change (`tokens` makes the file again from
the current pin), make all steps of the page again in the same PR.

    uv run --frozen python -m aula_voice.listen tokens --root /path/to/aula-voice   # needs aula
"""

import argparse
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# The rows of the page, in order: run -> label. To add a run, add one line here and put its audio in
# listen/audio/<run>/step-XXXXXXXX/ and its chart rows in listen/metrics/<run>.jsonl. A run shows on the
# page once it has audio. `pull` gets a run from Drive only when it is in STUDENT_RUNS (below).
RUNS = {
    "run0": "run 0 (tiny-voca)",
    "run1": "run 1 (ours, run1-bf16)",
    "run2": "run 2 (run 1's recipe, RMVPE pitch)",
    "run3": "run 3 (tiny-voca's head, run 1's data)",
    "run4": "run 4 (run 1's recipe, aula 0.1.1 tokens, Kokoro F0 pitch)",
}
DRIVE_RUN0 = "aula-drive:aula-voice/runs/run0"
DRIVE_RUN1 = "aula-drive:aula-voice/runs/run1-bf16"
DRIVE_RUN2 = "aula-drive:aula-voice/runs/run2"
DRIVE_RUN3 = "aula-drive:aula-voice/runs/run3"
# The runs of our trainer (aula_voice.train): each milestone is spoken by aula_voice.model.Student, with the
# head of its checkpoint's configuration. Run 4 is not here: it is not on Drive, and its checkpoints need the
# code of its branch (Config.voiced_vowels, PR #68). Its audio is spoken from the local checkpoints with that code.
STUDENT_RUNS = {"run1": DRIVE_RUN1, "run2": DRIVE_RUN2, "run3": DRIVE_RUN3}
STEP = re.compile(r"^step-(\d{8})$")
LISTEN = Path(__file__).resolve().parents[2] / "listen"
BIN = 500  # the steps of one bin of a train series in listen/metrics


def load_probes(listen=LISTEN):
    return json.loads((Path(listen) / "probes.json").read_text(encoding="utf-8"))


def load_probe_tokens(listen, probes):
    """The batches (phonemes and token ids, no pads) of each probe, from listen/probe-tokens.json.
    Each probe of probes.json must be in it, with the same text."""
    saved = json.loads((Path(listen) / "probe-tokens.json").read_text(encoding="utf-8"))
    tokens = {p["id"]: p for p in saved["probes"]}
    for probe in probes:
        entry = tokens.get(probe["id"])
        if entry is None or entry["text"] != probe["text"]:
            raise ValueError(f"probe {probe['id']}: no token ids for its text in probe-tokens.json "
                             "(run `tokens`, then make all steps of the page again)")
    return {p["id"]: tokens[p["id"]]["batches"] for p in probes}


def make_probe_tokens(listen, probes):
    """Write listen/probe-tokens.json from aula's text code at the current pin."""
    from . import aula_text

    found = aula_text.token_batches([p["text"] for p in probes])
    entries = []
    for probe, batches in zip(probes, found):
        if not batches:
            raise ValueError(f"probe {probe['id']} has no phonemes")
        entries.append({"id": probe["id"], "text": probe["text"],
                        "batches": [{"phonemes": b["phonemes"], "ids": b["ids"]} for b in batches]})
    text = json.dumps({"aula": aula_text.PIN, "probes": entries}, ensure_ascii=False, indent=1)
    # One line for each list of ids.
    text = re.sub(r"\[\s*(\d+(?:,\s*\d+)*)\s*\]", lambda m: "[" + ", ".join(re.findall(r"\d+", m.group(1))) + "]", text)
    (Path(listen) / "probe-tokens.json").write_text(text + "\n", encoding="utf-8")


def scan(audio, probes):
    """Find the audio files in `audio` (listen/audio). Returns the manifest: for each
    run, its steps in order, and for each step the file of each probe (None when
    there is no file), as a path under the site folder. Kokoro has one file for each probe."""
    audio = Path(audio)
    runs = []
    for run, label in RUNS.items():
        steps = []
        folder = audio / run
        for path in sorted(folder.iterdir()) if folder.is_dir() else []:
            match = STEP.match(path.name)
            if not match or not path.is_dir() or int(match.group(1)) % 10_000:
                continue  # only every 10k steps, the same steps for both runs
            files = {p: f"audio/{run}/{path.name}/{p}.flac" if (path / f"{p}.flac").is_file() else None for p in probes}
            if any(files.values()):
                steps.append({"step": int(match.group(1)), "files": files})
        steps.sort(key=lambda step: step["step"])
        if not steps and run not in ("run0", "run1"):
            continue  # a newer run shows once it has audio
        runs.append({"run": run, "label": label, "steps": steps})
    kokoro = {p: f"audio/kokoro/{p}.flac" if (audio / "kokoro" / f"{p}.flac").is_file() else None for p in probes}
    return {"runs": runs, "kokoro": kokoro}


def step_label(step):
    return f"{step // 1000}k" if step % 1000 == 0 else str(step)


def page(manifest, probes, losses=""):
    """One block for each probe: a table with a column for each step and a row
    for each run (the same step is in the same column), and a last row for Kokoro.
    Each cell is a link to its audio file. The page has no <audio> element: the
    small script (SCRIPT) plays the cells with one shared player, so the browser gets
    and decodes only the file that you play. Without the script, a link opens the file."""
    e = html.escape
    steps = sorted({s["step"] for run in manifest["runs"] for s in run["steps"]})
    head = "<th></th>" + "".join(f"<th>{step_label(step)}</th>" for step in steps)
    blocks = []
    for number, probe in enumerate(probes, 1):
        sentence = probe["id"]
        source = f' &middot; aula cue <code>{e(probe["source"])}</code>' if probe.get("source") else ""
        rows = []
        for run in manifest["runs"]:
            files = {s["step"]: s["files"].get(sentence) for s in run["steps"]}
            cells = "".join(cell(files.get(step), f'{run["run"]} {step_label(step)}') for step in steps)
            short = run["label"].split(" (")[0]  # "run 4"; the full label is in the title and in the list above
            rows.append(f'<tr data-run={e(run["run"])}><th class=run title="{e(run["label"])}">{e(short)}</th>{cells}</tr>')
        teacher = cell(manifest["kokoro"].get(sentence), "Kokoro", f" colspan={max(len(steps), 1)}")
        rows.append(f'<tr data-run=kokoro><th class=run title="Kokoro (teacher)">Kokoro</th>{teacher}</tr>')
        blocks.append(f"""<section>
<h2><button class=play hidden aria-label=Play title="Play (loops the probe)">&#9654;</button>
{number}. {e(probe["kind"])}: {e(probe["text"])}</h2>
<p class=why>Why: {e(probe["why"])}{source}</p>
<table>
<tr>{head}</tr>
{chr(10).join(rows)}
</table>
</section>""")
    runs = "".join(f"<li>{e(run['label'])}</li>" for run in manifest["runs"])
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><title>aula-voice: listen</title>
<style>
body {{ font-family: sans-serif; margin: 1em; }}
section {{ margin-bottom: 1.2em; }}
h2 {{ font-size: 15px; margin: 0; }}
p.why {{ color: #666; margin: 1px 0 3px; font-size: 13px; }}
button.play {{ font-size: 11px; width: 22px; height: 20px; padding: 0; margin-right: 4px; vertical-align: 1px;
  cursor: pointer; border: 1px solid #999; border-radius: 3px; background: #f6f6f6; }}
section.playing button.play {{ background: #ffe9a8; border-color: #c80; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #ddd; padding: 1px 2px; font-size: 11px; line-height: 14px; }}
th {{ font-weight: normal; color: #555; }}
th.run {{ text-align: left; background: #eef; white-space: nowrap; color: #000; }}
td {{ text-align: center; min-width: 22px; }}
td.cell a {{ color: #79a; text-decoration: none; }}
.js td.cell {{ cursor: pointer; }}
.js td.cell:hover {{ background: #f4f4ff; }}
td.selected {{ background: #ffe9a8 !important; outline: 2px solid #c80; }}
td.loading {{ background: #f0f0f0 !important; }}
section.playing h2 {{ color: #a50; }}
.charts {{ display: flex; flex-wrap: wrap; gap: 8px; }}
figure {{ margin: 0; width: 330px; }}
figcaption {{ font-size: 12px; color: #333; }}
</style></head><body>
<h1>aula-voice: listen to the training runs</h1>
<p><a href="https://github.com/lucasavila00/aula-voice">aula-voice</a> trains a small text-to-speech model for
<a href="https://github.com/lucasavila00/aula">aula</a>. The models are in the
<a href="https://github.com/lucasavila00/aula-voice/releases">releases</a>.</p>
<p><b>Run 0</b> is tiny-voca's own recipe, trained on our data (the baseline). <b>Run 1</b> is our model:
Kokoro bf_emma distilled into a model of about 8.4M parameters. The other runs change one part of run 1.
<b>Kokoro</b> is the teacher. The rows:</p>
<ul>{runs}<li>Kokoro (teacher)</li></ul>
<p>One block for each probe text. Columns: training steps. Rows: runs, then Kokoro. All of them are spoken on
the CPU from the same text: the runs of our model and Kokoro from aula's token ids, run 0 from tiny-voca's own
front end. The page is built by <code>python -m aula_voice.listen site</code> from the files in <code>listen/</code>.</p>
<p class=help hidden>Play loops the probe. Click a cell to hear it from the same point of the speech.
The page gets each audio file only when you play it.</p>
{chr(10).join(blocks)}
{losses}
<script>{SCRIPT}</script>
</body></html>
"""


def cell(path, label, span=""):
    """A cell with a link to its file (the label is in its title), or an empty cell when there is no file."""
    if path is None:
        return f"<td{span}></td>"
    e = html.escape
    return f'<td class=cell{span} title="{e(label)}"><a class=clip href="{e(path)}" aria-label="{e(label)}">&#9656;</a></td>'


# One sound at a time, from one shared player. Play loops the selected cell of a sentence. A click on
# another cell of the playing sentence goes on at the same fraction of the speech. The player gets a
# file only when it is played. While the new file loads, the old one plays on (two <audio> objects that
# change places), so the switch has no gap of silence.
SCRIPT = """
document.body.classList.add('js');
document.querySelector('.help').hidden = false;
const players = [new Audio(), new Audio()];
players.forEach(a => { a.loop = true; a.preload = 'auto'; a.clip = null; });
let current = null;   // the player that sounds
let section = null;   // the section that plays
let wanted = 0;       // the number of the last request; an older request does not start

function selected(s) {
  return s.querySelector('td.selected') || s.querySelector('td.cell');
}
function select(td) {
  td.closest('section').querySelectorAll('td.selected').forEach(c => c.classList.remove('selected'));
  td.classList.add('selected');
}
function button(s, playing) {
  const b = s.querySelector('.play');
  b.textContent = playing ? '\u25A0' : '\u25B6';
  b.setAttribute('aria-label', playing ? 'Stop' : 'Play');
  b.title = playing ? 'Stop' : 'Play (loops the probe)';
}
function stop() {
  wanted++;
  players.forEach(a => a.pause());
  document.querySelectorAll('td.loading').forEach(c => c.classList.remove('loading'));
  if (section) {
    section.classList.remove('playing');
    button(section, false);
  }
  current = section = null;
}
// The page gets each file once, whole, when it is first played (so a seek works on any server, also
// one with no range requests), and keeps it for the next play.
const files = new Map();  // file URL -> promise of an object URL
function file(url) {
  if (!files.has(url)) {
    files.set(url, fetch(url).then(r => { if (!r.ok) throw new Error(r.status); return r.blob(); })
      .then(blob => URL.createObjectURL(blob)));
    files.get(url).catch(() => files.delete(url));
  }
  return files.get(url);
}
function play(td) {
  const s = td.closest('section'), url = td.querySelector('a').href;
  if (section !== s) stop();
  select(td);
  section = s;
  s.classList.add('playing');
  button(s, true);
  const id = ++wanted;
  td.classList.add('loading');
  file(url).then(blob => {
    if (id !== wanted) return;
    const audio = players.find(a => a.clip === url) || players.find(a => a !== current);
    if (audio.clip !== url) { audio.clip = url; audio.src = blob; }
    const start = () => {
      if (id !== wanted) return;
      td.classList.remove('loading');
      const old = current;
      let fraction = 0;
      if (old && old !== audio && old.duration) fraction = old.currentTime / old.duration;
      if (old !== audio) audio.currentTime = fraction * audio.duration || 0;
      const p = audio.play();
      if (p) p.catch(() => {});
      if (old && old !== audio) old.pause();
      current = audio;
    };
    if (audio.readyState >= 1) start(); else audio.addEventListener('loadedmetadata', start, {once: true});
  }).catch(() => td.classList.remove('loading'));
}
function toggle(s) {
  if (section === s) stop();
  else if (selected(s)) play(selected(s));
}
document.querySelectorAll('section').forEach(s => {
  const button = s.querySelector('.play');
  button.hidden = false;
  button.addEventListener('click', () => toggle(s));
  const run1 = s.querySelectorAll('tr[data-run=run1] td.cell');
  const first = run1.length ? run1[run1.length - 1] : s.querySelector('td.cell');  // the newest step of run 1
  if (first) first.classList.add('selected');
});
document.querySelectorAll('td.cell').forEach(td => td.addEventListener('click', event => {
  event.preventDefault();
  const s = td.closest('section');
  if (section === s && td.classList.contains('selected')) stop();
  else play(td);
}));
"""


# The loss charts. Both runs write the same keys to metrics.jsonl (run 0's tiny-voca
# names them the same way). (key, title, train): a train series is noisy, so it is
# averaged in bins of steps; a validation series is drawn as it is.
SERIES = [
    ("loss", "train: total loss", True),
    ("mel", "train: mel loss", True),
    ("stft", "train: STFT loss", True),
    ("duration", "train: duration loss", True),
    ("adversarial", "train: adversarial (generator)", True),
    ("discriminator", "train: discriminator", True),
    ("validation_predicted_mel", "validation: mel, predicted durations", False),
    ("validation_predicted_stft", "validation: STFT, predicted durations", False),
    ("validation_duration", "validation: duration loss", False),
]
GAN_START = 8000  # both runs: the adversarial phase starts at step 8,000


def read_metrics(path, keys=tuple(k for k, _, _ in SERIES)):
    """{key: [(step, value), ...]} in step order. Only finite numbers. A step that
    is in the file twice (a run that resumed) keeps its last value."""
    return read_metrics_rows(jsonl(path), keys)


def smooth(points, bins=150):
    """The mean of the values in each of `bins` equal ranges of steps, at the mean step."""
    if len(points) <= bins:
        return points
    first, last = points[0][0], points[-1][0]
    width = (last - first) / bins or 1
    groups = {}
    for step, value in points:
        groups.setdefault(min(int((step - first) / width), bins - 1), []).append((step, value))
    return [(sum(s for s, _ in g) / len(g), sum(v for _, v in g) / len(g)) for _, g in sorted(groups.items())]


def trend(points, part=0.1):
    """Compare the mean of the last `part` of the steps with the part before it:
    "falling", "flat" (less than 1 % change) or "rising"."""
    if len(points) < 2:
        return "too few points"
    first, last = points[0][0], points[-1][0]
    span = (last - first) * part
    recent = [v for s, v in points if s > last - span]
    before = [v for s, v in points if last - 2 * span < s <= last - span] or [points[0][1]]
    a, b = sum(before) / len(before), sum(recent) / len(recent)
    change = (b - a) / abs(a) if a else 0.0
    word = "flat" if abs(change) < 0.01 else "falling" if change < 0 else "rising"
    return f"{word} ({change:+.1%} over the last {span / 1000:.0f}k steps)" if span >= 1000 else f"{word} ({change:+.1%})"


def chart(title, points, width=330, height=170):
    """One small line chart as inline SVG. Log y when the values span more than 20x."""
    left, right, top, bottom = 52, 10, 22, 30
    w, h = width - left - right, height - top - bottom
    steps = [s for s, _ in points]
    values = [v for _, v in points]
    x0, x1 = min(steps + [GAN_START]), max(steps)
    x1 = x1 if x1 > x0 else x0 + 1
    low, high = min(values), max(values)
    log = low > 0 and high / low > 20
    f = math.log10 if log else (lambda v: v)
    y0, y1 = f(low), f(high)
    if y1 == y0:
        y0, y1 = y0 - 1, y1 + 1

    def x(step):
        return left + (step - x0) / (x1 - x0) * w

    def y(value):
        return top + (1 - (f(value) - y0) / (y1 - y0)) * h

    line = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in points)
    ticks = []
    for value in (low, (low * high) ** 0.5 if log else (low + high) / 2, high):
        ticks.append(f'<text x={left - 4} y={y(value) + 4:.1f} text-anchor=end>{value:.3g}</text>'
                     f'<line x1={left} x2={left + w} y1={y(value):.1f} y2={y(value):.1f} stroke="#eee"/>')
    for step in (x0, (x0 + x1) / 2, x1):
        ticks.append(f'<text x={x(step):.1f} y={top + h + 14} text-anchor=middle>{step / 1000:.0f}k</text>')
    gan = ""
    if x0 <= GAN_START <= x1:
        gan = (f'<line x1={x(GAN_START):.1f} x2={x(GAN_START):.1f} y1={top} y2={top + h} stroke="#c33" '
               f'stroke-dasharray="3,3"/><text x={x(GAN_START) + 3:.1f} y={top + 10} fill="#c33">GAN</text>')
    return (f'<svg width={width} height={height} viewBox="0 0 {width} {height}" font-size=10 font-family=sans-serif>'
            f'<text x={left} y=13 font-size=12 font-weight=bold>{html.escape(title)}</text>'
            f'{"".join(ticks)}<rect x={left} y={top} width={w} height={h} fill=none stroke="#999"/>{gan}'
            f'<polyline points="{line}" fill=none stroke="#2a5db0" stroke-width=1.5/>'
            f'<text x={left + w / 2} y={height - 3} text-anchor=middle>step{" (y: log scale)" if log else ""}</text>'
            f'</svg>')


def charts(metrics):
    """{run: series from read_metrics} -> one HTML section with the charts of each run."""
    parts = []
    for run, series in metrics.items():
        figures = []
        for key, title, train in SERIES:
            if key not in series:
                continue
            points = smooth(series[key]) if train else series[key]
            caption = f"{key}: {trend(points)}. Last step {series[key][-1][0]:,}."
            figures.append(f"<figure>{chart(title, points)}<figcaption>{html.escape(caption)}</figcaption></figure>")
        if figures:
            parts.append(f"<h3>{html.escape(RUNS.get(run, run))}</h3>\n<div class=charts>{''.join(figures)}</div>")
    if not parts:
        return ""
    return ("<div class=losses>\n<h2>Losses</h2>\n<p>x: training step. y: the loss value (no unit). "
            "Train series are averaged over bins of steps; validation series are as measured. "
            f"The dashed red line is step {GAN_START:,}, where the adversarial (GAN) phase starts. "
            "The text under each chart compares the last 10 % of the steps with the 10 % before.</p>\n"
            + "\n".join(parts) + "\n</div>")


def rclone(*args):
    subprocess.run(["rclone", *args], check=True)


def drive_steps(remote, pattern, prefix):
    """{step: file name} of the checkpoints on Drive that match, every 10k steps only."""
    names = subprocess.run(["rclone", "lsf", "--files-only", remote, "--include", pattern],
                           check=True, capture_output=True, text=True).stdout.split()
    steps = {int(name.removeprefix(prefix)[:8]): name for name in names}
    return {step: name for step, name in sorted(steps.items()) if step % 10_000 == 0}


def done(folder, probes):
    return all((folder / f"{p['id']}.flac").is_file() for p in probes)


def write_flac(path, audio, sample_rate):
    """16-bit FLAC. The same audio gives the same bytes, so a new pull does not change git."""
    import numpy as np
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    soundfile.write(str(temporary), np.clip(np.asarray(audio, dtype=np.float32), -1, 1), sample_rate,
                    subtype="PCM_16", format="FLAC")
    os.replace(temporary, path)


def join_batches(batches, speak):
    """aula's way to join the batches of a cue: the silence at both ends of each
    batch is cut, and the pause that the last mark of a batch calls for follows it."""
    import numpy as np

    from .evaluate.systems import SAMPLE_RATE, pause_after, trim_span

    pieces = []
    for number, batch in enumerate(batches):
        audio = speak(batch["ids"])
        head, tail = trim_span(audio)
        pieces.append(audio[head:tail])
        if number < len(batches) - 1:
            pieces.append(np.zeros(int(pause_after(batch["phonemes"]) * SAMPLE_RATE), np.float32))
    return np.concatenate(pieces).astype(np.float32)


def student_from_checkpoint(state):
    """The Student of a checkpoint of aula_voice.train, in eval mode. It is made from the checkpoint's own
    configuration, which says which head the run has (run 3: the source-filter head)."""
    from .config import Config
    from .model import Student

    model = Student(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"])
    return model.eval()


def render_kokoro_and_run1(audio, cache, root, probes, tokens):
    """Kokoro once for each probe; run 1, run 2 and run 3 for each milestone on Drive that has no audio.
    All get the token ids of listen/probe-tokens.json (tokens: probe id -> batches)."""
    import torch

    from .config import Config

    config = Config()
    kokoro = None
    for probe in probes:
        target = audio / "kokoro" / f"{probe['id']}.flac"
        if not target.is_file():
            if kokoro is None:
                from .data.kokoro import Kokoro

                kokoro = Kokoro(root / "data/kokoro", "cpu")
            write_flac(target, join_batches(tokens[probe["id"]], lambda ids: kokoro(ids, 1.0)[0]),
                       config.sample_rate)
            print(f"kokoro: {probe['id']}", file=sys.stderr)
    milestones = []
    for run, remote in STUDENT_RUNS.items():
        try:
            found = drive_steps(remote, "milestone-*.pt", "milestone-")
        except subprocess.CalledProcessError:
            print(f"{run}: no milestones on Drive ({remote})", file=sys.stderr)
            continue
        milestones += [(run, remote, step, name) for step, name in found.items()]
    for run, remote, step, name in milestones:
        out = audio / run / f"step-{step:08d}"
        if done(out, probes):
            continue
        checkpoint = cache / run / name
        rclone("copyto", f"{remote}/{name}", str(checkpoint))
        model = student_from_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=True))

        def speak(ids):
            tokens = torch.tensor([[0, *ids, 0]])
            wave, _, _ = model.synthesize(tokens, torch.tensor([tokens.shape[1]]), torch.tensor([0]), speed=1.0)
            return wave[0].float().numpy()

        for probe in probes:
            write_flac(out / f"{probe['id']}.flac", join_batches(tokens[probe["id"]], speak), config.sample_rate)
        print(f"{run} step {step}: {len(probes)} probes", file=sys.stderr)
        checkpoint.unlink()


def render_run0(audio, cache, root, probes):
    """Speak the probes with each run 0 checkpoint on Drive that has no audio."""
    python = root / "data/run0/venv/bin/python"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TINY_VOCA_FRONTEND": "own",
           "DIZIONE_DATA": str(root / "data/run0/tiny-voca-weights/phonemizer")}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump({p["id"]: p["text"] for p in probes}, handle)
    for step, name in drive_steps(DRIVE_RUN0, "step-*.pt", "step-").items():
        out = audio / "run0" / f"step-{step:08d}"
        if done(out, probes):
            continue
        checkpoint = cache / "run0" / name
        rclone("copyto", f"{DRIVE_RUN0}/{name}", str(checkpoint))
        subprocess.run(["nice", "-n", "19", str(python), str(Path(__file__).parents[2] / "scripts/render_run0.py"),
                        str(checkpoint), str(out), handle.name], check=True, env=env)
        checkpoint.unlink()
    os.unlink(handle.name)


def reduce_metrics(rows, bin_steps=BIN, keys=tuple(k for k, _, _ in SERIES)):
    """The rows of listen/metrics: only the chart keys. A train series is averaged over
    bins of `bin_steps` steps (the row has the last step of the bin); validation rows stay
    as they are. One row for each step, in step order."""
    train = {key for key, _, is_train in SERIES if is_train}
    bins, out = {}, {}
    for key, points in read_metrics_rows(rows, keys).items():
        for step, value in points:
            if key in train:
                end = -(-step // bin_steps) * bin_steps
                bins.setdefault((end, key), []).append(value)
            else:
                out.setdefault(step, {})[key] = value
    for (end, key), values in bins.items():
        out.setdefault(end, {})[key] = round(sum(values) / len(values), 6)
    return [{"step": step, **dict(sorted(out[step].items()))} for step in sorted(out)]


def read_metrics_rows(rows, keys):
    series = {key: {} for key in keys}
    for row in rows:
        step = row.get("step")
        if not isinstance(step, int) or "event" in row:
            continue
        for key in keys:
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                series[key][step] = float(value)
    return {key: sorted(points.items()) for key, points in series.items() if points}


def pull_metrics(metrics, cache):
    """Copy each run's metrics.jsonl from Drive, and write its chart rows into
    listen/metrics/<run>.jsonl. The steps that are only in the old file stay."""
    for run, remote in (("run0", DRIVE_RUN0), *STUDENT_RUNS.items()):
        source = cache / "metrics" / f"{run}.jsonl"
        copied = subprocess.run(["rclone", "copyto", f"{remote}/metrics.jsonl", str(source)], capture_output=True)
        if copied.returncode or not source.is_file():
            print(f"Could not copy the metrics of {run} from Drive; listen/ keeps its rows", file=sys.stderr)
            continue
        target = metrics / f"{run}.jsonl"
        old = {row["step"]: row for row in jsonl(target)} if target.is_file() else {}
        new = {row["step"]: row for row in reduce_metrics(jsonl(source))}
        merged = [{**old.get(step, {}), **new.get(step, {})} for step in sorted(old.keys() | new.keys())]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in merged))


def jsonl(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut by a copy during the write
    return rows


def write_site(site, listen=LISTEN):
    """The page from listen/ only: index.html, manifest.json and a copy of the audio."""
    listen, site = Path(listen), Path(site)
    probes = load_probes(listen)
    manifest = scan(listen / "audio", [p["id"] for p in probes])
    manifest["probes"] = probes
    metrics = {}
    for run in RUNS:
        path = listen / "metrics" / f"{run}.jsonl"
        if path.is_file():
            metrics[run] = read_metrics(path)
    site.mkdir(parents=True, exist_ok=True)
    if (listen / "audio").is_dir():
        shutil.copytree(listen / "audio", site / "audio", dirs_exist_ok=True)
    (site / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (site / "index.html").write_text(page(manifest, probes, charts(metrics)))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["pull", "site", "build", "tokens"])
    parser.add_argument("--root", type=Path, default=Path.cwd(),
                        help="the aula-voice checkout with data/ (Kokoro, aula, tiny-voca) and runs/")
    parser.add_argument("--listen", type=Path, default=LISTEN, help="the inputs of the page (default: listen/ of this repo)")
    parser.add_argument("--site", type=Path, help="default: ROOT/runs/listen/site")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    site = (args.site or root / "runs/listen/site").resolve()
    if args.command == "tokens":
        make_probe_tokens(args.listen, load_probes(args.listen))
        print(f"Wrote {args.listen / 'probe-tokens.json'}: make all steps of the page again", file=sys.stderr)
        return
    if args.command in ("pull", "build"):
        os.nice(19)
        cache = root / "runs/listen/cache"
        probes = load_probes(args.listen)
        tokens = load_probe_tokens(args.listen, probes)
        render_kokoro_and_run1(args.listen / "audio", cache, root, probes, tokens)
        render_run0(args.listen / "audio", cache, root, probes)
        pull_metrics(args.listen / "metrics", cache)
    if args.command in ("site", "build"):
        manifest = write_site(site, args.listen)
        for run in manifest["runs"]:
            print(f'{run["run"]}: steps {[s["step"] for s in run["steps"]]}', file=sys.stderr)
        print(f"Wrote {site / 'index.html'}", file=sys.stderr)


if __name__ == "__main__":
    main()
