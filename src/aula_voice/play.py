"""Play the audio files of a folder in a grid, to compare samples by ear.

    uv run python -m aula_voice.play FOLDER [--port 8771] [--write-only]

The command finds the audio files (.wav, .mp3, .flac, .ogg) in FOLDER and in its subfolders. It writes
FOLDER/index.html and serves FOLDER on 127.0.0.1. If the port is in use, it takes the next free port.

The grid has one row for each item and one column for each variant. The name of a file gives its place:

    ITEM--VARIANT.wav          the text before the first "--" is the item, the text after it is the variant
    SUB/ITEM--VARIANT.wav      the same, and the item is "SUB/ITEM"
    VARIANT/ITEM.wav           a file in a subfolder with no "--": the subfolder path is the variant
    ITEM.wav                   a file at the top with no "--": a row of its own, with one button

Rows and columns are in natural order ("2-x" comes before "10-x"). An optional README.md or notes.txt in
FOLDER is shown above the grid.

On the page: a click on a button plays the file, and a second click stops it. Only one file plays at a time.
The keys 1 to 9 play variant 1 to 9 of the row that played last. Space plays and pauses. Escape stops.

The player panel (aula_voice.panel) on the right half of the page shows the views of the last played file, or of
the selected files (tick a box; a whole row or column cannot be selected, because many files crash the page). Each
file gets a waveform and a spectrogram (30 Hz to 12 kHz, log axis, one fixed dB range for all files), with a pitch
(F0) curve and a level (RMS) curve that you can turn on and off. With 2 files selected, a difference spectrogram
shows B minus A in dB, and the keys A and B switch between them at the same time position. The views share one time
axis from time 0 and always show the whole of the longest file. Click to play from a time. Drag a box on a
spectrogram: the sound loops over its time span and plays only its band; Escape clears it. The browser computes the
views (web/dsp.js) from the decoded audio. The page gets and decodes each file only when you play or select it, and
only once. """

import argparse
import errno
import html
import http.server
import re
import sys
import wave
from functools import partial
from pathlib import Path
from urllib.parse import quote

from aula_voice import panel

EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")
NOTES = ("README.md", "notes.txt")
SEP = "--"
SINGLE = ""  # the variant of a file at the top with no "--"


def natural(text):
    """A sort key that puts "2-x" before "10-x"."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part.lower()) for part in re.split(r"(\d+)", text)]


def audio_files(folder):
    """The audio files under folder, as paths relative to it. Hidden files and folders are skipped."""
    folder = Path(folder)
    found = []
    for path in folder.rglob("*"):
        rel = path.relative_to(folder)
        if path.is_file() and path.suffix.lower() in EXTENSIONS and not any(p.startswith(".") for p in rel.parts):
            found.append(rel)
    return sorted(found, key=lambda p: natural(p.as_posix()))


def place(rel):
    """The (item, variant) of a file, from its path relative to the folder."""
    rel = Path(rel)
    sub = rel.parent.as_posix() if rel.parent != Path(".") else ""
    stem = rel.stem
    if SEP in stem:
        item, variant = stem.split(SEP, 1)
        return (f"{sub}/{item}" if sub else item), variant
    if sub:
        return stem, sub
    return stem, SINGLE


def grid(files):
    """Group files into (items, variants, cells). cells maps (item, variant) to the file."""
    cells = {}
    for rel in files:
        key = place(rel)
        if key in cells:
            raise SystemExit(f"Two files have the same item and variant {key}: {cells[key]} and {rel}")
        cells[key] = Path(rel)
    for (item, variant), rel in cells.items():
        if variant == SINGLE and any(i == item and v != SINGLE for i, v in cells):
            raise SystemExit(f"The file {rel} has no variant, but other files have the item {item!r}")
    items = sorted({item for item, _ in cells}, key=natural)
    variants = sorted({v for _, v in cells if v != SINGLE}, key=natural)
    return items, variants, cells


def label(name):
    """A column name without its order prefix: "2-run1" shows as "run1"."""
    return re.sub(r"^\d+-", "", name) or name


def groups(variants):
    """Group variants that share a name before their last "-" ("run1-10k", "run1-20k"), when they are next to each
    other. Returns a list of (parent, [(n, variant, sub)]); a variant alone has the parent None and sub = its name."""
    out = []
    for n, v in enumerate(variants, 1):
        parent, sub = v.rsplit("-", 1) if "-" in v else (None, v)
        if out and parent is not None and out[-1][0] == parent:
            out[-1][1].append((n, v, sub))
        else:
            out.append((parent, [(n, v, sub)]))
    return [(p, cols) if len(cols) > 1 else (None, [(cols[0][0], cols[0][1], cols[0][1])]) for p, cols in out]


def info(path):
    """(seconds, sample rate) of an audio file, or (None, None) if it cannot be read."""
    path = Path(path)
    try:
        if path.suffix.lower() == ".wav":
            with wave.open(str(path)) as w:
                return w.getnframes() / w.getframerate(), w.getframerate()
    except (wave.Error, EOFError, OSError):
        pass
    try:
        import soundfile

        i = soundfile.info(str(path))
        return i.duration, i.samplerate
    except Exception:  # noqa: BLE001 - a file soundfile cannot read gets no duration
        return None, None


def notes(folder):
    for name in NOTES:
        path = Path(folder) / name
        if path.is_file():
            return path.read_text(errors="replace").strip()
    return ""


def cell(folder, rel, n):
    e = html.escape
    seconds, rate = info(Path(folder) / rel)
    name = rel.as_posix()
    length = "" if seconds is None else f"{seconds:.1f}s"
    title = name + (f" ({length})" if length else "") + (f" - key {n}" if n <= 9 else "")
    return (f'<td><input type=checkbox class=sel title="Select for the views">'
            f'<button data-src="{e(quote(name))}" data-name="{e(name)}" data-rate="{rate or ""}" title="{e(title)}" '
            f'aria-label="Play {e(name)}">&#9654;</button></td>')


def page(folder, title=None):
    """The HTML page for folder."""
    folder = Path(folder)
    e = html.escape
    items, variants, cells = grid(audio_files(folder))
    columns = variants or [SINGLE]
    top, sub = [], []
    for parent, cols in groups(columns):
        if parent is None:
            n, v, _ = cols[0]
            top.append(f'<th class=variant data-col={n} rowspan=2 title="{e(v)} - key {n}">{e(label(v)) if v else "&nbsp;"}</th>')
        else:
            top.append(f'<th class=group colspan={len(cols)}>{e(label(parent))}</th>')
            sub += [f'<th class=variant data-col={n} title="{e(v)} - key {n}">{e(s)}</th>' for n, v, s in cols]
    head = f'<tr><th rowspan=2></th>{"".join(top)}</tr>\n<tr>{"".join(sub)}</tr>'
    rows = []
    for item in items:
        tds = []
        for n, variant in enumerate(columns, 1):
            rel = cells.get((item, variant))
            if rel is None and n == 1:
                rel = cells.get((item, SINGLE))
            tds.append(cell(folder, rel, n) if rel is not None else "<td></td>")
        rows.append(f'<tr><th class=item>{e(item)}</th>{"".join(tds)}</tr>')
    title = title or folder.resolve().name
    legend = notes(folder)
    legend = f"<pre class=notes>{e(legend)}</pre>" if legend else ""
    style = """
body { font-family: sans-serif; }
h1 { font-size: 18px; margin: 0 0 4px; }
p.help { color: #666; font-size: 13px; margin: 2px 0 8px; }
pre.notes { font-size: 13px; white-space: pre-wrap; background: #f8f8f8; padding: 6px; margin: 0 0 8px; }
main table { border-collapse: collapse; }
main th, main td { border: 1px solid #ddd; padding: 1px 3px; font-size: 12px; text-align: center; white-space: nowrap; }
th.group { color: #000; background: #f4f4f4; }
main th { font-weight: normal; color: #555; }
th.item { text-align: left; color: #000; background: #eef; white-space: nowrap; }
td.selected { background: #e3f0ff; }
input.sel { margin: 0 2px 0 0; vertical-align: -2px; }
main button { font-size: 12px; width: 26px; height: 22px; padding: 0; cursor: pointer;
  border: 1px solid #999; border-radius: 3px; background: #f6f6f6; }
main button#clear { width: auto; padding: 0 6px; }
button.on { background: #ffe9a8; border-color: #c80; }
button.loading { background: #eee; color: #999; }
button.bad { background: #fcc; }
tr.current th.item { color: #a50; }
"""
    main = f"""<h1>{e(title)}</h1>
<p class=help>{len(cells)} files, {len(items)} rows, {len(variants)} variants. Click &#9654; to play, click again to stop.
Keys 1-9 play that variant of the last row you played. Space plays and pauses. Escape stops.
Tick a box to select a file for the views.
With 2 or more selected, A and B play the first and the second at the same time position.
<button id=clear>Clear selection</button></p>
{legend}
<table>
{head}
{chr(10).join(rows)}
</table>"""
    help_text = (panel.VIEWS_HELP + " All views share one time axis and start at time 0: the files are aligned at "
                 "their start, not by their content. The difference is B &minus; A in dB at the same time and frequency "
                 "(red: B is louder, blue: A is louder, grey: both quiet).")
    aside = panel.panel("Play a file or select files to see their views.", help_text, diff=True)
    return panel.page(title, style, main, aside, panel.asset("folder.js"))


def write(folder, title=None):
    path = Path(folder) / "index.html"
    path.write_text(page(folder, title))
    return path


class Server(http.server.ThreadingHTTPServer):
    # Never share a port with another server.
    allow_reuse_address = False
    allow_reuse_port = False


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002 - the name of the base class
        pass


def serve(folder, port, tries=50):
    """A server for folder on 127.0.0.1, on the first free port from port on."""
    handler = partial(Handler, directory=str(folder))
    for p in range(port, port + tries):
        try:
            return Server(("127.0.0.1", p), handler)
        except OSError as err:
            if err.errno != errno.EADDRINUSE:
                raise
    raise SystemExit(f"No free port in {port}-{port + tries - 1}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m aula_voice.play", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the folder of audio files")
    parser.add_argument("--port", type=int, default=8771, help="the first port to try (default: 8771)")
    parser.add_argument("--title", help="the title of the page (default: the name of the folder)")
    parser.add_argument("--write-only", action="store_true", help="write index.html, and do not serve")
    args = parser.parse_args(argv)
    folder = args.folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f"Not a folder: {folder}")
    path = write(folder, args.title)
    print(f"Wrote {path}", file=sys.stderr)
    if args.write_only:
        return
    server = serve(folder, args.port)
    print(f"http://127.0.0.1:{server.server_address[1]}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
