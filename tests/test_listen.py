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


def test_read_metrics_keeps_finite_values_and_the_last_value_of_a_step(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [
        {"event": "start", "step": 8000},
        {"step": 8000, "loss": 3.0, "mel": 0.5},
        {"step": 8050, "loss": float("nan"), "mel": 0.4},
        {"step": 8100, "loss": 2.0, "mel": True},
        {"step": 8000, "loss": 2.5},  # resumed: the same step again
        {"step": 8100, "validation_predicted_mel": 0.3},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + '\n{"step": 82')  # a cut last line

    series = listen.read_metrics(path)

    assert series["loss"] == [(8000, 2.5), (8100, 2.0)]
    assert series["mel"] == [(8000, 0.5), (8050, 0.4)]
    assert series["validation_predicted_mel"] == [(8100, 0.3)]
    assert "stft" not in series


def test_smooth_averages_bins_of_steps():
    points = [(step, float(step % 2)) for step in range(100)]
    smoothed = listen.smooth(points, bins=10)
    assert len(smoothed) == 10
    assert all(abs(v - 0.5) < 1e-9 for _, v in smoothed)
    assert listen.smooth(points[:5], bins=10) == points[:5]


def test_trend():
    assert listen.trend([(s, 100.0 - s) for s in range(100)]).startswith("falling")
    assert listen.trend([(s, 5.0) for s in range(100)]).startswith("flat")
    assert listen.trend([(s, 1.0 + s) for s in range(100)]).startswith("rising")
    assert listen.trend([(0, 1.0)]) == "too few points"


def test_chart_uses_a_log_scale_for_a_large_range_and_marks_the_gan_start():
    wide = listen.chart("t", [(1000, 100.0), (50000, 1.0)])
    assert "log scale" in wide
    assert "GAN" in wide
    assert "log scale" not in listen.chart("t", [(10000, 2.0), (50000, 1.0)])


def test_write_site_draws_the_losses_of_each_run(tmp_path):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    lines = [json.dumps({"step": s, "loss": 10.0 / s}) for s in range(10, 300, 10)]
    (metrics / "run1.jsonl").write_text("\n".join(lines) + "\n")
    site = tmp_path / "site"
    site.mkdir()

    listen.write_site(site, {"a": "A."}, metrics)

    index = (site / "index.html").read_text()
    assert "<h2>Losses</h2>" in index
    assert index.count("<svg") == 1
    assert "loss: falling" in index
