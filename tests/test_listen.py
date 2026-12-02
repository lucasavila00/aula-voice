import json

from aula_voice import listen


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF")


def test_scan_keeps_10k_steps_in_order_and_marks_missing_files(tmp_path):
    touch(tmp_path / "run1/step-00020000/a.wav")
    touch(tmp_path / "run1/step-00020000/b.wav")
    touch(tmp_path / "run1/step-00010000/a.wav")
    touch(tmp_path / "run0/step-00008000/b.wav")
    touch(tmp_path / "run0/step-00010000/b.wav")
    touch(tmp_path / "run0/notes/a.wav")
    (tmp_path / "run0/step-00090000").mkdir()
    touch(tmp_path / "kokoro/a.wav")

    manifest = listen.scan(tmp_path, ["a", "b"])

    run0, run1 = manifest["runs"]
    assert run0["run"] == "run0"
    assert [s["step"] for s in run0["steps"]] == [10000]
    assert run0["steps"][0]["files"] == {"a": None, "b": "run0/step-00010000/b.wav"}
    assert [s["step"] for s in run1["steps"]] == [10000, 20000]
    assert run1["steps"][1]["files"] == {"a": "run1/step-00020000/a.wav", "b": "run1/step-00020000/b.wav"}
    assert manifest["kokoro"] == {"a": "kokoro/a.wav", "b": None}


def test_scan_of_an_empty_site(tmp_path):
    manifest = listen.scan(tmp_path, ["a"])
    assert [r["steps"] for r in manifest["runs"]] == [[], []]
    assert manifest["kokoro"] == {"a": None}


def test_write_site_gives_one_player_for_each_file(tmp_path):
    touch(tmp_path / "run1/step-00010000/a.wav")
    touch(tmp_path / "run0/step-00010000/a.wav")
    touch(tmp_path / "kokoro/a.wav")
    texts = {"a": "Hello <world>.", "b": "Two."}

    listen.write_site(tmp_path, texts)

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["sentences"] == [{"id": "a", "text": "Hello <world>."}, {"id": "b", "text": "Two."}]
    index = (tmp_path / "index.html").read_text()
    # Each file is a selectable cell with a plain looping player, also for Kokoro.
    assert index.count("<td class=cell") == 3
    assert index.count("<audio controls loop preload=none") == 3
    assert index.count("(no file)") == 3
    assert "Hello &lt;world&gt;." in index
    assert 'src="run1/step-00010000/a.wav"' in index
    assert 'src="kokoro/a.wav"' in index
    assert "run0 10k" in index
    # One Play button for each sentence (shown by the script) and one inline script.
    assert index.count("<button class=play hidden>Play</button>") == 2
    assert index.count("<script>") == 1


def test_read_texts(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"id": "a", "text": "A."}\n{"id": "c", "text": "C."}\n')
    assert listen.read_texts(path, ["a", "b"]) == {"a": "A.", "b": ""}
