"""The player panel: the shared right half of the listening page (aula_voice.listen) and of the folder page
(aula_voice.play).

The code of the panel is in web/: dsp.js (the math), panel.js (the views and the playback) and panel.css.
A page puts its own content on the left and the panel on the right, and gives its own script (web/listen.js
or web/folder.js) that calls Panel.create(). The page inlines all the files, so it works from file:// and
from any static server. There is no build step: the files are plain scripts.
"""

import html
from pathlib import Path

WEB = Path(__file__).parent / "web"
# The scales of the views, for the text of the pages. They must be the same as in web/dsp.js (a test checks it).
DB_MIN, DB_MAX, F0_MIN, F0_MAX = -100, -20, 28, 600

VIEWS_HELP = (f"The waveform, then the spectrogram (30 Hz to 12 kHz on a log axis; color from {DB_MIN} to {DB_MAX} dB "
              f"re full scale, the same for all files). Pitch: YIN, {F0_MIN} to {F0_MAX} Hz. Click or drag on a view "
              "to play from that time. Wheel: zoom; shift+wheel: move.")


def asset(name):
    return (WEB / name).read_text()


def panel(empty, help_text=VIEWS_HELP, diff=False, extra=""):
    """The HTML of the panel. diff: a toggle for the difference view (B - A) of 2 files. extra: more controls."""
    e = html.escape
    toggle = "<label><input type=checkbox class=opt-diff> difference B &minus; A</label>" if diff else ""
    return f"""<aside class=panel id=panel aria-label="Player">
<div class=panel-title></div>
<div class=controls>
<label><input type=checkbox class=opt-f0> pitch (F0, cyan)</label>
<label><input type=checkbox class=opt-level> level (RMS, orange)</label>
{toggle}<label>zoom <input type=range class=zoom min=0 max=99 value=0></label>
<span class=range></span>
<button class=reset>Reset zoom</button>{extra}
</div>
<p class=help>{help_text}</p>
<div class=readout></div>
<p class=empty>{e(empty)}</p>
<div class=stack></div>
</aside>"""


def page(title, head_style, main, aside, script):
    """A whole page: main on the left half, the panel (aside) on the right half, and the shared scripts once."""
    e = html.escape
    return f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><title>{e(title)}</title><link rel=icon href="data:,">
<style>
{asset("panel.css")}
{head_style}
</style></head><body class=split>
<main>
{main}
</main>
{aside}
<script>{asset("dsp.js")}</script>
<script>{asset("panel.js")}</script>
<script>{script}</script>
</body></html>
"""
