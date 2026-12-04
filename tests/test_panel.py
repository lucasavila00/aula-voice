"""The player panel (aula_voice.panel) on both pages: the HTML of the listening page and of the folder page."""

import json
import re
import wave
from pathlib import Path

import pytest

from aula_voice import listen, panel, play


def tone(path, seconds=0.25, rate=8000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))


def listen_page(tmp_path):
    folder = tmp_path / "listen"
    folder.mkdir(parents=True)
    probes = [{"id": "a", "kind": "Question", "text": "Hello?", "why": "the pitch should rise."}]
    (folder / "probes.json").write_text(json.dumps(probes))
    for path in ("audio/run1/step-00010000/a.flac", "audio/kokoro/a.flac"):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(b"fLaC")
    listen.write_site(tmp_path / "site", folder)
    return (tmp_path / "site" / "index.html").read_text()


def folder_page(tmp_path):
    for item in ("a", "b"):
        for variant in ("1-x", "2-y"):
            tone(tmp_path / "audio" / f"{item}--{variant}.wav")
    return play.page(tmp_path / "audio")


@pytest.fixture(params=["listen", "folder"])
def page(request, tmp_path):
    return listen_page(tmp_path) if request.param == "listen" else folder_page(tmp_path)


def test_the_page_has_one_panel_on_the_right_half(page):
    # The page is in <main> (the left half), then the panel (the right half), in a grid of two equal columns.
    assert "<body class=split>" in page
    assert re.search(r"body\.split \{[^}]*grid-template-columns: 50% 50%;", page)
    assert page.count("<aside class=panel id=panel") == 1
    assert page.index("<main>") < page.index("</main>") < page.index("<aside class=panel")
    # Each half scrolls on its own: the panel is the full height of the window.
    assert re.search(r"aside\.panel \{[^}]*height: 100vh; overflow: auto;", page)
    assert "body.split > main { min-width: 0; min-height: 0; padding: 1em; overflow: auto;" in page


def test_the_shared_code_is_in_the_page_once(page):
    assert page.count("const DSP = ") == 1
    assert page.count("const Panel = ") == 1
    assert page.count("= Panel.create(") == 1
    assert page.count("<style>") == 1 and page.count("aside.panel {") == 1
    # Nothing is fetched at page load: the panel gets a file only in load(), on a play or a selection.
    assert page.count("fetch(") == 1


def test_the_panel_has_the_transport_the_views_and_the_zoom_bar(page):
    for part in ("class=play-pause", "class=stop", "class=time", "class=panel-title", "class=opt-f0",
                 "class=opt-level", "class=opt-remove", "class=reset-box", "class=selection", "class=readout",
                 "class=stack", "class=overview", "class=fit"):
        assert page.count(part) == 1, part
    # The zoom bar is the only zoom control: no wheel zoom.
    assert "'wheel'" not in page


def test_the_empty_state_of_each_page(tmp_path):
    assert "<p class=empty>Click a sample.</p>" in listen_page(tmp_path / "l")
    assert "<p class=empty>Play a file or select files to see their views.</p>" in folder_page(tmp_path / "f")


def test_only_the_folder_page_has_the_difference_and_the_grid(tmp_path):
    lp, fp = listen_page(tmp_path / "l"), folder_page(tmp_path / "f")
    assert "class=opt-diff" in fp and "class=opt-diff" not in lp
    assert fp.count("data-src=") == 4 and "<button id=clear>" in fp
    # Each page gives its own script: the grid on the folder page, the cells on the listening page.
    assert "td.cell" in lp and "td.cell" not in fp
    assert "th.group" in fp


def test_the_panel_html_has_the_given_parts():
    html = panel.panel("Empty <here>.", diff=True)
    assert "<p class=empty>Empty &lt;here&gt;.</p>" in html
    assert "class=opt-diff" in html
    assert "class=opt-diff" not in panel.panel("x")


def test_only_one_animation_loop():
    # Each play calls tick; tick must cancel the loop that runs, or every seek adds one more loop.
    js = (Path(panel.__file__).parent / "web" / "panel.js").read_text()
    body = js[js.index("function tick() {") :]
    body = body[: body.index("\n    }")]
    assert "cancelAnimationFrame(frame)" in body
    assert "frame = requestAnimationFrame(tick)" in body
