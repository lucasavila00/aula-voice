import socket
import wave

import pytest

from aula_voice import play


def tone(path, seconds=0.5, rate=8000):
    """A silent mono wav file of the given length."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))


def test_place_follows_the_rules():
    assert play.place("a-bank--1-now.wav") == ("a-bank", "1-now")
    assert play.place("a--b--c.wav") == ("a", "b--c")
    assert play.place("sub/a--x.flac") == ("sub/a", "x")
    assert play.place("run4/step-10k/hello.wav") == ("hello", "run4/step-10k")
    assert play.place("lonely.mp3") == ("lonely", play.SINGLE)


def test_grid_of_items_and_variants_in_natural_order(tmp_path):
    for item in ("two", "a-bank"):
        for variant in ("10-last", "2-mid", "1-first"):
            tone(tmp_path / f"{item}--{variant}.wav")
    tone(tmp_path / "solo.wav")
    (tmp_path / "skip.txt").write_text("not audio")
    tone(tmp_path / ".hidden/x--1-first.wav")
    items, variants, cells = play.grid(play.audio_files(tmp_path))
    assert items == ["a-bank", "solo", "two"]
    assert variants == ["1-first", "2-mid", "10-last"]
    assert len(cells) == 7


def test_subfolders_are_variants(tmp_path):
    for variant in ("kokoro", "run4"):
        for item in ("a", "b"):
            tone(tmp_path / variant / f"{item}.wav")
    items, variants, _ = play.grid(play.audio_files(tmp_path))
    assert items == ["a", "b"]
    assert variants == ["kokoro", "run4"]


def test_two_files_in_one_cell_is_an_error(tmp_path):
    tone(tmp_path / "a--x.wav")
    tone(tmp_path / "a--x.flac")
    with pytest.raises(SystemExit, match="same item and variant"):
        play.grid(play.audio_files(tmp_path))


def test_a_file_without_variant_cannot_share_its_item(tmp_path):
    tone(tmp_path / "a--x.wav")
    tone(tmp_path / "a.wav")
    with pytest.raises(SystemExit, match="no variant"):
        play.grid(play.audio_files(tmp_path))


def test_info_of_a_wav_and_of_a_bad_file(tmp_path):
    tone(tmp_path / "a.wav", seconds=1.5, rate=24000)
    (tmp_path / "bad.ogg").write_bytes(b"not audio")
    seconds, rate = play.info(tmp_path / "a.wav")
    assert seconds == pytest.approx(1.5)
    assert rate == 24000
    assert play.info(tmp_path / "bad.ogg") == (None, None)


def test_page_has_one_row_per_item_and_one_button_per_file(tmp_path):
    for item in ("a", "b", "c", "d"):
        for n in range(1, 7):
            tone(tmp_path / f"{item}--{n}-v.wav", seconds=0.25)
    tone(tmp_path / "solo.wav")
    (tmp_path / "notes.txt").write_text("Six versions <of> the end.")
    path = play.write(tmp_path, "Heading <E>")
    text = path.read_text()
    assert path == tmp_path / "index.html"
    assert text.count("<tr><th class=item") == 5
    assert text.count("data-src=") == 25
    assert 'data-src="a--1-v.wav"' in text
    assert "(0.2s)" in text or "(0.3s)" in text
    assert "Six versions &lt;of&gt; the end." in text
    assert "<title>Heading &lt;E&gt;</title>" in text
    assert 'data-rate="8000"' in text
    assert text.count("<input type=checkbox class=sel") == 25
    assert text.count("<th class=variant data-col=") == 6
    assert "aligned at their start" in text
    # Nothing is fetched at page load: the script gets a file only in load(), on a play or a selection.
    assert text.count("fetch(") == 1
    # The solo file is in the first column of its own row.
    solo = text.split('<th class=item>solo</th>')[1].split("</tr>")[0]
    assert 'data-src="solo.wav"' in solo.split("</td>")[0]
    assert solo.count("<td></td>") == 5


def test_urls_are_quoted(tmp_path):
    tone(tmp_path / "my take/a b.wav")
    text = play.page(tmp_path)
    assert 'data-src="my%20take/a%20b.wav"' in text


def test_serve_takes_the_next_port_when_one_is_in_use(tmp_path):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        server = play.serve(tmp_path, port)
        try:
            assert server.server_address[0] == "127.0.0.1"
            assert server.server_address[1] > port
        finally:
            server.server_close()


def test_write_only_does_not_serve(tmp_path, capsys):
    tone(tmp_path / "a--x.wav")
    play.main([str(tmp_path), "--write-only"])
    assert (tmp_path / "index.html").exists()
    assert "Wrote" in capsys.readouterr().err


def test_groups_put_steps_under_one_run():
    got = play.groups(["1-kokoro", "2-run1-10k", "2-run1-20k", "3-run5-10k", "4-x"])
    assert got == [
        (None, [(1, "1-kokoro", "1-kokoro")]),
        ("2-run1", [(2, "2-run1-10k", "10k"), (3, "2-run1-20k", "20k")]),
        (None, [(4, "3-run5-10k", "3-run5-10k")]),
        (None, [(5, "4-x", "4-x")]),
    ]


def test_page_has_a_group_header(tmp_path):
    for v in ("1-kokoro", "2-run1-10k", "2-run1-20k"):
        tone(tmp_path / f"0--{v}.wav")
    text = play.page(tmp_path)
    assert "<th class=group colspan=2>run1</th>" in text
    assert ">kokoro</th>" in text
