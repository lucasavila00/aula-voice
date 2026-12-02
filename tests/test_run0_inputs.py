"""Run 0's inputs: the splits and the layout that tiny-voca's `prepare` reads."""

import importlib.util
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run0_inputs", ROOT / "scripts" / "run0_inputs.py")
r0 = importlib.util.module_from_spec(spec)
sys.modules["run0_inputs"] = r0
spec.loader.exec_module(r0)


def rows(n, split="train"):
    return [{"id": f"{split}-{i}", "text": f"Sentence number {i} of {split}.", "split": split} for i in range(n)]


def test_test_split_is_half_of_validation_by_text():
    planned = r0.plan_splits(rows(50) + rows(200, "validation"), None, 0)
    assert len(planned["train"]) == 50
    assert 70 < len(planned["test"]) < 130
    assert len(planned["validation"]) + len(planned["test"]) == 200
    assert not {r["id"] for r in planned["validation"]} & {r["id"] for r in planned["test"]}
    again = r0.plan_splits(rows(50) + rows(200, "validation"), None, 0)
    assert [r["id"] for r in again["test"]] == [r["id"] for r in planned["test"]]


def test_test_set_and_borrow():
    test = rows(3, "test") + [{"id": "dup", "text": "Sentence number 1 of train.", "split": "train"}]
    planned = r0.plan_splits(rows(10), test, 2)
    assert [r["id"] for r in planned["test"]] == ["test-0", "test-1", "test-2"]  # a train text is left out
    assert len(planned["validation"]) == 2 and len(planned["train"]) == 8
    with pytest.raises(SystemExit):
        r0.plan_splits(rows(1), None, 1)


def test_wav_keeps_the_samples():
    pcm = np.array([0, 1, -1, 32767, -32767, 1234], np.int16)
    back, rate = sf.read(io.BytesIO(r0.wav_bytes(pcm)), dtype="int16")
    assert rate == 24000 and np.array_equal(back, pcm)


def test_write_split_layout(tmp_path):
    some = rows(3)
    audio = {r["id"]: np.full(2400, 100, np.int16) for r in some}
    names = r0.write_split(tmp_path, "train", some, audio, per_file=2)
    assert names == ["train-00000.parquet", "train-00001.parquet"]
    table = pq.read_table(tmp_path / names[0]).to_pylist()
    assert table[0]["voice_id"] == "bf_emma" and table[0]["split"] == "train" and table[0]["audio"]["path"] is None
    wave, rate = sf.read(io.BytesIO(table[0]["audio"]["bytes"]), dtype="float32")
    assert rate == 24000 and len(wave) == 2400


def test_scripts_are_valid(tmp_path):
    script = tmp_path / "run0.sh"
    script.write_text(r0.run0_script("aula-voice:x"))
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    assert "--gan-start 8000 --gan-ratio 0.7 --teacher-final 0" in script.read_text()
    compile(r0.MERGE, "merge_features.py", "exec")
