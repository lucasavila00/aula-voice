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
The keys 1 to 9 play variant 1 to 9 of the row that played last. Escape stops. The page gets each file only
when you play it.
"""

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


def duration(path):
    """The length of an audio file in seconds, or None if it cannot be read."""
    path = Path(path)
    try:
        if path.suffix.lower() == ".wav":
            with wave.open(str(path)) as w:
                return w.getnframes() / w.getframerate()
    except (wave.Error, EOFError, OSError):
        pass
    try:
        import soundfile

        return soundfile.info(str(path)).duration
    except Exception:  # noqa: BLE001 - a file soundfile cannot read gets no duration
        return None


def notes(folder):
    for name in NOTES:
        path = Path(folder) / name
        if path.is_file():
            return path.read_text(errors="replace").strip()
    return ""


def button(rel, seconds, n):
    e = html.escape
    url = quote(Path(rel).as_posix())
    length = "" if seconds is None else f"{seconds:.1f}s"
    title = f"{rel.as_posix()}" + (f" ({length})" if length else "") + (f" - key {n}" if n <= 9 else "")
    return (f'<td><button data-src="{e(url)}" title="{e(title)}" aria-label="Play {e(rel.as_posix())}">&#9654;</button>'
            f"<small>{e(length)}</small></td>")


def page(folder, title=None):
    """The HTML page for folder."""
    folder = Path(folder)
    e = html.escape
    items, variants, cells = grid(audio_files(folder))
    columns = variants or [SINGLE]
    head = "".join(f"<th>{e(v) if v else '&nbsp;'}<br><small>{n}</small></th>" for n, v in enumerate(columns, 1))
    rows = []
    for item in items:
        tds = []
        for n, variant in enumerate(columns, 1):
            rel = cells.get((item, variant))
            if rel is None and n == 1:
                rel = cells.get((item, SINGLE))
            tds.append(button(rel, duration(folder / rel), n) if rel is not None else "<td></td>")
        rows.append(f"<tr><th class=item>{e(item)}</th>{''.join(tds)}</tr>")
    title = title or folder.resolve().name
    legend = notes(folder)
    legend = f"<pre class=notes>{e(legend)}</pre>" if legend else ""
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><title>{e(title)}</title>
<style>
body {{ font-family: sans-serif; margin: 1em; }}
h1 {{ font-size: 18px; margin: 0 0 4px; }}
p.help {{ color: #666; font-size: 13px; margin: 2px 0 8px; }}
pre.notes {{ font-size: 13px; white-space: pre-wrap; max-width: 1000px; background: #f8f8f8; padding: 6px; margin: 0 0 8px; }}
table {{ border-collapse: collapse; }}
th, td {{ border: 1px solid #ddd; padding: 2px 6px; font-size: 12px; text-align: center; }}
th {{ font-weight: normal; color: #555; }}
th.item {{ text-align: left; color: #000; background: #eef; white-space: nowrap; }}
th small, td small {{ color: #999; font-size: 10px; margin-left: 3px; }}
button {{ font-size: 12px; width: 26px; height: 22px; padding: 0; cursor: pointer;
  border: 1px solid #999; border-radius: 3px; background: #f6f6f6; }}
button.on {{ background: #ffe9a8; border-color: #c80; }}
tr.current th.item {{ color: #a50; }}
</style></head><body>
<h1>{e(title)}</h1>
<p class=help>{len(cells)} files, {len(items)} rows, {len(variants)} variants. Click to play, click again to stop.
Keys 1-9 play that variant of the last row you played. Escape stops.</p>
{legend}
<table>
<tr><th></th>{head}</tr>
{chr(10).join(rows)}
</table>
<script>{SCRIPT}</script>
</body></html>
"""


# One Audio object. It gets a file only on a click (preload none), so a large folder stays fast.
SCRIPT = r"""
const audio = new Audio();
audio.preload = 'none';
let cur = null;
function off() {
  if (cur) { cur.classList.remove('on'); cur.closest('tr').classList.remove('current'); }
}
function stop() { audio.pause(); off(); }
function play(b) {
  if (cur === b && !audio.paused) { stop(); return; }
  off();
  cur = b;
  b.classList.add('on');
  b.closest('tr').classList.add('current');
  audio.src = b.dataset.src;
  audio.currentTime = 0;
  audio.play().catch(err => { if (err.name !== 'AbortError') { console.warn(err); off(); } });
}
audio.onended = () => { if (cur) cur.classList.remove('on'); };
audio.onerror = () => { if (cur) cur.classList.remove('on'); };
document.querySelectorAll('button[data-src]').forEach(b => b.onclick = () => play(b));
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'Escape') { stop(); return; }
  const n = +e.key;
  if (!(n >= 1 && n <= 9)) return;
  const row = cur ? cur.closest('tr') : document.querySelector('tr:has(button[data-src])');
  const b = row && row.children[n] && row.children[n].querySelector('button[data-src]');
  if (b) play(b);
});
"""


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
