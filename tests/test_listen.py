import json
import re

from aula_voice import listen

PROBES = [
    {"id": "a", "kind": "Question", "text": "Hello <world>?", "why": "the pitch should rise."},
    {"id": "b", "kind": "Real aula cue", "text": "Two.", "why": "a lesson.", "source": "project/chapter/01"},
]


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fLaC")


def listen_dir(tmp_path):
    folder = tmp_path / "listen"
    folder.mkdir()
    (folder / "probes.json").write_text(json.dumps(PROBES))
    return folder


def test_scan_keeps_10k_steps_in_order_and_marks_missing_files(tmp_path):
    touch(tmp_path / "run1/step-00020000/a.flac")
    touch(tmp_path / "run1/step-00020000/b.flac")
    touch(tmp_path / "run1/step-00010000/a.flac")
    touch(tmp_path / "run0/step-00008000/b.flac")
    touch(tmp_path / "run0/step-00010000/b.flac")
    touch(tmp_path / "run0/step-00010000/b.wav")
    touch(tmp_path / "run0/notes/a.flac")
    (tmp_path / "run0/step-00090000").mkdir()
    touch(tmp_path / "kokoro/a.flac")

    manifest = listen.scan(tmp_path, ["a", "b"])

    run0, run1 = manifest["runs"]
    assert run0["run"] == "run0"
    assert [s["step"] for s in run0["steps"]] == [10000]
    assert run0["steps"][0]["files"] == {"a": None, "b": "audio/run0/step-00010000/b.flac"}
    assert [s["step"] for s in run1["steps"]] == [10000, 20000]
    assert run1["steps"][1]["files"] == {"a": "audio/run1/step-00020000/a.flac", "b": "audio/run1/step-00020000/b.flac"}
    assert manifest["kokoro"] == {"a": "audio/kokoro/a.flac", "b": None}


def test_scan_of_an_empty_folder(tmp_path):
    manifest = listen.scan(tmp_path, ["a"])
    assert [r["steps"] for r in manifest["runs"]] == [[], []]
    assert manifest["kokoro"] == {"a": None}


def test_write_site_gives_one_cell_for_each_file(tmp_path):
    folder = listen_dir(tmp_path)
    touch(folder / "audio/run1/step-00010000/a.flac")
    touch(folder / "audio/run0/step-00010000/a.flac")
    touch(folder / "audio/kokoro/a.flac")
    site = tmp_path / "site"

    listen.write_site(site, folder)

    manifest = json.loads((site / "manifest.json").read_text())
    assert manifest["probes"] == PROBES
    assert (site / "audio/run1/step-00010000/a.flac").read_bytes() == b"fLaC"
    index = (site / "index.html").read_text()
    # Each file is a selectable cell with a link to its file, also for Kokoro. The page has no <audio>
    # element: one shared player gets a file only when it is played.
    assert index.count("<td class=cell") == 3
    assert index.count("<a class=clip href=") == 3
    assert "<audio" not in index
    assert "not yet" not in index  # a step that a run does not have is an empty cell
    assert len(re.findall(r"<td( colspan=\d+)?></td>", index)) == 3
    assert 'href="audio/run1/step-00010000/a.flac"' in index
    assert 'href="audio/kokoro/a.flac"' in index
    assert "<tr data-run=run1>" in index
    assert "run0 10k" in index
    # The heading has the number, the kind and the text; then why, and the cue id of an aula cue.
    assert "1. Question: Hello &lt;world&gt;?</h2>" in index
    assert "Why: the pitch should rise." in index
    assert "project/chapter/01" in index
    # No play buttons in the probes: the transport is in the player panel (tests/test_panel.py).
    assert "<section" in index and "button class=play " not in index


def test_the_probes_of_the_repository_are_complete():
    probes = listen.load_probes()
    assert len(probes) == 9
    assert [p["id"] for p in probes] == [f"p{n}" for n in range(9)]
    for probe in probes:
        assert probe["kind"] and probe["text"] and probe["why"]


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
    folder = listen_dir(tmp_path)
    (folder / "metrics").mkdir()
    lines = [json.dumps({"step": s, "loss": 10.0 / s}) for s in range(10, 300, 10)]
    (folder / "metrics/run1.jsonl").write_text("\n".join(lines) + "\n")
    site = tmp_path / "site"

    listen.write_site(site, folder)

    index = (site / "index.html").read_text()
    assert "<h2>Training losses (from each run's training log)</h2>" in index
    assert index.count("<svg") == 1
    assert "loss: falling" in index


def test_write_site_draws_no_validation_series_of_the_training_logs(tmp_path):
    folder = listen_dir(tmp_path)
    (folder / "metrics").mkdir()
    lines = [json.dumps({"step": s, "loss": 10.0 / s, "validation_predicted_mel": 1.0 / s}) for s in range(10, 300, 10)]
    (folder / "metrics/run1.jsonl").write_text("\n".join(lines) + "\n")

    listen.write_site(tmp_path / "site", folder)

    index = (tmp_path / "site/index.html").read_text()
    assert index.count("<svg") == 1
    assert "validation: mel" not in index


SHARED_ROW = {"clips": 419, "teacher_mel": 0.25, "predicted_mel": 0.26, "free_mel": 0.31, "teacher_stft": 0.93,
              "predicted_stft": 0.94, "free_stft": 1.08, "length_ratio": 0.98, "pitch_error_cents": 80.0,
              "voicing_accuracy": 0.84, "voicing_accuracy_raw": 0.84, "glide": 0.57, "glide_f0": 0.43,
              "smooth_glide": 0.55, "jitter": 0.4, "glide_median": 0.7, "jitter_median": 1.2}


def test_write_site_draws_the_shared_validation_set_with_one_line_for_each_run(tmp_path):
    folder = listen_dir(tmp_path)
    (folder / "shared").mkdir()
    for run, steps in (("run1", (10000, 20000)), ("run5", (10000,))):
        (folder / f"shared/{run}.jsonl").write_text("".join(json.dumps({**SHARED_ROW, "step": s}) + "\n" for s in steps))

    listen.write_site(tmp_path / "site", folder)

    index = (tmp_path / "site/index.html").read_text()
    assert "<h2>Validation on one shared set</h2>" in index
    assert "the same 419 validation clips" in index
    assert index.count("<svg") == len(listen.SHARED_SERIES)
    assert index.count("<title>run 1</title>") == len(listen.SHARED_SERIES)
    assert index.count("<title>run 5</title>") == len(listen.SHARED_SERIES)
    assert "glide (Kokoro = 1" in index and "pitch error against Kokoro" in index


def test_the_shared_rows_of_the_repository_use_one_set():
    rows = listen.read_shared()
    assert {"run1", "run2", "run3", "run4", "run5"} <= set(rows)
    assert len({(row["clips"], row["shared_set"]) for found in rows.values() for row in found}) == 1
    for found in rows.values():
        for row in found:
            assert {key for key, _, _, _ in listen.SHARED_SERIES} <= set(row)


def test_the_probe_token_ids_of_the_repository_cover_each_probe():
    probes = listen.load_probes()
    tokens = listen.load_probe_tokens(listen.LISTEN, probes)
    assert list(tokens) == [p["id"] for p in probes]
    for batches in tokens.values():
        assert batches and all(b["phonemes"] and b["ids"] for b in batches)


def test_the_portuguese_page_uses_its_probes_and_its_runs(tmp_path):
    """The Portuguese page reads probes-pt-br.json and the runs of this issue.
    A run with no audio does not appear. English audio in the same folder stays off the page."""
    folder = tmp_path / "listen"
    folder.mkdir()
    probes = json.loads((listen.LISTEN / "probes-pt-br.json").read_text(encoding="utf-8"))
    (folder / "probes-pt-br.json").write_text(json.dumps(probes), encoding="utf-8")
    touch(folder / "audio/run1/step-00010000/p0.flac")
    touch(folder / "audio/pt-br-smoke/step-00010000/p0.flac")
    (folder / "audio/pt-br-main").mkdir(parents=True)

    listen.write_site(tmp_path / "site", folder, language="pt-BR")

    manifest = json.loads((tmp_path / "site/manifest.json").read_text())
    assert [p["id"] for p in manifest["probes"]] == [f"p{n}" for n in range(9)]
    assert [r["run"] for r in manifest["runs"]] == ["pt-br-smoke"]
    index = (tmp_path / "site/index.html").read_text()
    assert "pt-br smoke" in index and "pf_dora" in index
    assert "data-run=run1" not in index and "data-run=pt-br-main" not in index
    assert "Ele roda a vinte e quatro quilohertz" in index


def test_the_pt_br_probe_tokens_of_the_repository_cover_each_probe():
    """The fixed tokens of the Brazilian Portuguese probes (issue #165, step 1), made with Python misaki."""
    from aula_voice.text import tokenize

    probes = json.loads((listen.LISTEN / "probes-pt-br.json").read_text(encoding="utf-8"))
    saved = json.loads((listen.LISTEN / "probe-tokens-pt-br.json").read_text(encoding="utf-8"))
    assert saved["language"] == "pt-br"
    assert [p["id"] for p in probes] == [f"p{n}" for n in range(9)]
    assert [p["id"] for p in saved["probes"]] == [p["id"] for p in probes]
    for probe, entry in zip(probes, saved["probes"], strict=True):
        assert entry["text"] == probe["text"]
        assert len(entry["batches"]) == 1
        batch = entry["batches"][0]
        assert batch["ids"] and tokenize(batch["phonemes"]) == batch["ids"]  # no symbol outside Kokoro's table


def test_the_aula_pin_does_not_change_the_probe_token_ids(monkeypatch, tmp_path):
    from aula_voice import aula_text

    probes = listen.load_probes()
    before = listen.load_probe_tokens(listen.LISTEN, probes)

    def no_aula(texts):
        raise AssertionError("the page must not ask aula for token ids")

    monkeypatch.setattr(aula_text, "PIN", "another-pin")
    monkeypatch.setattr(aula_text, "token_batches", no_aula)
    assert listen.load_probe_tokens(listen.LISTEN, probes) == before


def test_a_probe_text_without_token_ids_is_an_error(tmp_path):
    folder = listen_dir(tmp_path)
    tokens = {"aula": "x", "probes": [{"id": "a", "text": "Hello <world>?", "batches": [{"phonemes": "h", "ids": [1]}]},
                                      {"id": "b", "text": "Another text.", "batches": [{"phonemes": "t", "ids": [2]}]}]}
    (folder / "probe-tokens.json").write_text(json.dumps(tokens))
    try:
        listen.load_probe_tokens(folder, PROBES)
    except ValueError as error:
        assert "probe b" in str(error)
    else:
        raise AssertionError("expected a ValueError")


def test_make_probe_tokens_adds_a_new_probe_and_keeps_the_ids_of_the_others(monkeypatch, tmp_path):
    """The committed file: probes 1 to 8 from the first pin, then probe 0 added from aula-cli 0.1.1."""
    from aula_voice import aula_text

    committed = (listen.LISTEN / "probe-tokens.json").read_text(encoding="utf-8")
    saved = json.loads(committed)
    added = [p for p in saved["probes"] if "aula" in p]
    assert [p["id"] for p in added] == ["p0"]
    folder = tmp_path / "listen"
    folder.mkdir()
    before = {**saved, "probes": [p for p in saved["probes"] if "aula" not in p]}
    (folder / "probe-tokens.json").write_text(json.dumps(before), encoding="utf-8")
    asked = []

    def token_batches(texts):
        asked.extend(texts)
        return [p["batches"] for p in added]

    monkeypatch.setattr(aula_text, "PIN", added[0]["aula"])
    monkeypatch.setattr(aula_text, "token_batches", token_batches)
    listen.make_probe_tokens(folder, listen.load_probes())
    assert asked == [added[0]["text"]]  # only the new probe
    assert (folder / "probe-tokens.json").read_text(encoding="utf-8") == committed


def test_make_probe_tokens_all_makes_every_probe_again_at_one_pin(tmp_path):
    folder = listen_dir(tmp_path)
    old = {"aula": "old", "probes": [{"id": "a", "text": "Hello <world>?", "batches": [{"phonemes": "h", "ids": [1]}]}]}
    (folder / "probe-tokens.json").write_text(json.dumps(old))
    batches = {"Hello <world>?": [{"phonemes": "x", "ids": [9]}], "Two.": [{"phonemes": "t", "ids": [2]}]}

    listen.make_probe_tokens(folder, PROBES, token_batches=lambda texts: [batches[t] for t in texts], pin="new")
    kept = json.loads((folder / "probe-tokens.json").read_text())
    assert kept["aula"] == "old"
    assert [p.get("aula") for p in kept["probes"]] == [None, "new"]
    assert kept["probes"][0]["batches"][0]["ids"] == [1]

    listen.make_probe_tokens(folder, PROBES, everything=True, token_batches=lambda texts: [batches[t] for t in texts],
                             pin="new")
    remade = json.loads((folder / "probe-tokens.json").read_text())
    assert remade["aula"] == "new"
    assert [p.get("aula") for p in remade["probes"]] == [None, None]
    assert remade["probes"][0]["batches"][0]["ids"] == [9]


PITCH_ROWS = {"run1": [{"step": 10000, "error_cents": 63.5, "glide": 0.57, "frames": 378, "curve": [[None, 10, 20]]},
                       {"step": 20000, "error_cents": 55.0, "glide": 0.56, "frames": 380, "curve": [[None, 12, 18]]}],
              "run4": [{"step": 10000, "error_cents": 60.1, "glide": 1.22, "frames": 439, "curve": [[5, None, 30]]}],
              "run5": [{"step": 10000, "error_cents": 58.0, "glide": 0.90, "frames": 440, "curve": [[7, 8, None]],
                        "smooth_glide": 0.88, "jitter": 1.44, "glide_median": 1.01, "jitter_median": 1.34}]}
PITCH_REFERENCE = {"probe": "p0", "error_cents": 0.0, "glide": 1.0, "frames": 441, "curve": [[0, 15, 25]],
                   "batches": [{"durations": [1, 2], "f0": [200, 202, 204]}]}


def test_write_site_shows_the_pitch_numbers_under_probe_0(tmp_path):
    folder = listen_dir(tmp_path)
    probes = [{"id": "p0", "kind": "Pitch stress test", "text": "It runs.", "why": "a glide."}, *PROBES]
    (folder / "probes.json").write_text(json.dumps(probes))
    touch(folder / "audio/run1/step-00010000/p0.flac")
    (folder / "pitch").mkdir()
    (folder / "pitch/kokoro.json").write_text(json.dumps(PITCH_REFERENCE))
    for run, rows in PITCH_ROWS.items():
        (folder / f"pitch/{run}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    listen.write_site(tmp_path / "site", folder)

    index = (tmp_path / "site/index.html").read_text()
    # Probe p0 is "0.", the others keep their place in the list.
    assert "0. Pitch stress test: It runs.</h2>" in index
    assert "2. Question: Hello &lt;world&gt;?</h2>" in index
    first = index.index("0. Pitch stress test")
    numbers = index.index("<div class=pitch>")
    assert first < numbers < index.index("2. Question")
    # Two charts against the step and one curve chart for each run, and a table with both numbers.
    assert index.count("<svg") == 3
    assert "pitch error (cents" in index and "glide (Kokoro = 1" in index
    # One curve chart: run 1 and the sibling runs 4 and 5 against Kokoro, every step in the page, and a
    # selector of the steps of all runs, with the newest step that all have (else any has) selected.
    assert "run 1, run 4 and run 5 against Kokoro" in index
    curves = json.loads(re.search(r"<script type=application/json class=curve-data>(.*?)</script>", index).group(1))
    assert curves["curves"] == {"run1": {"10000": [None, 10, 20], "20000": [None, 12, 18]},
                                "run4": {"10000": [5, None, 30]}, "run5": {"10000": [7, 8, None]}}
    assert "<option value=10000 selected>10k</option><option value=20000>20k</option>" in index
    assert "<td>0.56</td>" in index and "<td>55</td>" in index and "<td>1.22</td>" in index
    # The measures of the movement: a row for each, empty for a row made before the measure.
    assert "run 5 jitter</th><td>1.44</td>" in index and "run 5 jitter (median)</th><td>1.34</td>" in index
    assert "run 1 smooth glide</th><td></td><td></td>" in index


def test_pitch_table_prints_kokoro_then_each_step():
    table = listen.pitch_table(PITCH_REFERENCE, PITCH_ROWS).splitlines()
    assert table[0] == ("| run | step | error (cents) | glide | smooth glide | jitter | glide (median) "
                        "| jitter (median) | frames |")
    assert table[2] == "| Kokoro |  | 0.0 | 1.00 |  |  |  |  | 441 |"
    assert table[3] == "| run1 | 10k | 63.5 | 0.57 |  |  |  |  | 378 |"
    assert table[-1] == "| run5 | 10k | 58.0 | 0.90 | 0.88 | 1.44 | 1.01 | 1.34 | 440 |"


def test_the_pitch_numbers_of_the_repository_match_the_probes():
    reference, rows = listen.read_pitch()
    tokens = listen.load_probe_tokens(listen.LISTEN, listen.load_probes())[listen.STRESS]
    assert reference["glide"] == 1.0 and reference["error_cents"] == 0.0
    assert len(reference["batches"]) == len(tokens)
    for batch, ref in zip(tokens, reference["batches"]):
        assert len(ref["durations"]) == len(batch["ids"]) + 2  # the two pads
        assert sum(ref["durations"]) == len(ref["f0"])
    assert "run1" in rows
    for found in rows.values():
        for row in found:
            assert [len(c) for c in row["curve"]] == [len(r["f0"]) for r in reference["batches"]]
