import numpy as np
import pytest
import torch
from safetensors import safe_open

from aula_voice.config import Config
from aula_voice.f16 import (
    F16_WEIGHTS,
    MIXED_WEIGHTS,
    TEXT_PROSODY_SIDE,
    TEXT_SIDE,
    compare,
    dequantize,
    half_model,
    load_f16,
    quantize,
    rounding_report,
    snr_db,
    speak,
    write_f16,
)
from aula_voice.model import Student
from aula_voice.release import release


def student(tmp_path):
    torch.manual_seed(0)
    model = Student(Config()).eval()
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": model.config.to_dict(), "step": 7, "model": model.state_dict()}, path)
    return model, path


def test_quantize_rounds_to_the_nearest_half_and_dequantize_is_exact():
    state = {"a": torch.tensor([1.0, 0.1, -3.14159, 65504.0, 1e-8]), "b": torch.tensor([0.5, 2.0 ** -20])}
    half = quantize(state)
    assert all(t.dtype == torch.float16 for t in half.values())
    wide = dequantize(half)
    assert wide["a"].dtype == torch.float32
    assert wide["a"][0] == 1.0 and wide["a"][3] == 65504.0 and wide["b"][0] == 0.5
    assert wide["a"][1] != 0.1 and abs(float(wide["a"][1]) - 0.1) < 1e-4
    assert wide["a"][4] == 0.0
    again = dequantize(quantize(wide))
    assert all(torch.equal(again[n], wide[n]) for n in wide)
    report = rounding_report(state)
    assert report["values"] == 7 and report["flushed_to_zero"] == 1 and report["changed"] >= 3


def test_quantize_keeps_the_named_tensors_in_float32():
    state = {"encoder.w": torch.randn(4), "head.w": torch.randn(4)}
    half = quantize(state, keep=("encoder.",))
    assert half["encoder.w"].dtype == torch.float32 and torch.equal(half["encoder.w"], state["encoder.w"])
    assert half["head.w"].dtype == torch.float16


def test_quantize_refuses_a_value_that_float16_cannot_hold():
    with pytest.raises(ValueError, match="cannot hold"):
        quantize({"a": torch.tensor([70000.0])})
    with pytest.raises(ValueError, match="not float32"):
        quantize({"a": torch.tensor([1], dtype=torch.int64)})


def test_the_f16_files_make_the_model_that_the_engine_runs(tmp_path):
    model, path = student(tmp_path)
    release(path, tmp_path / "release", onnx=False)
    paths = write_f16(tmp_path / "release", tmp_path / "out", onnx=False)
    assert [p.name for p in paths] == [F16_WEIGHTS, MIXED_WEIGHTS]
    with safe_open(str(paths[0]), "pt") as f:
        assert {f.get_tensor(n).dtype for n in f.keys()} == {torch.float16}
    with safe_open(str(paths[1]), "pt") as f:
        dtypes = {n: f.get_tensor(n).dtype for n in f.keys()}
    assert all((d == torch.float32) == n.startswith(TEXT_SIDE) for n, d in dtypes.items())
    assert paths[0].stat().st_size < paths[1].stat().st_size < (tmp_path / "release" / "model.safetensors").stat().st_size
    for file, keep in ((paths[0], ()), (paths[1], TEXT_SIDE)):
        loaded, expected = load_f16(file, model.config), half_model(model, keep)
        for name, tensor in expected.state_dict().items():
            assert torch.equal(loaded.state_dict()[name], tensor), name


def test_compare_measures_the_difference_of_two_renderings():
    wave = np.sin(np.linspace(0, 100, 24000)).astype(np.float32)
    same = compare((wave, [3, 4]), (wave.copy(), [3, 4]))
    assert same["same_samples"] and same["same_durations"] and same["snr_db"] == float("inf")
    other = compare((wave, [3, 4]), (wave + 0.01, [3, 5]))
    assert not other["same_durations"] and other["max_duration_difference_frames"] == 1
    assert abs(other["max_sample_difference"] - 0.01) < 1e-6 and 30 < other["snr_db"] < 50
    assert snr_db(wave, wave * 0.9) == pytest.approx(20, abs=0.01)


def test_the_half_model_speaks_with_the_same_number_of_tokens(tmp_path):
    model, _ = student(tmp_path)
    ids = [[20, 30, 40, 50, 60, 70, 80]]
    full_wave, full_frames = speak(model, ids)
    half_wave, half_frames = speak(half_model(model), ids)
    assert len(full_frames) == len(half_frames) == 9
    assert full_wave.dtype == half_wave.dtype == np.float32
    assert abs(full_wave.size - half_wave.size) <= 300 * 9


def test_the_prosody_side_keeps_the_pitch_of_fp32():
    """With the text side and the prosody in float32, the durations and the pitch, voicing and energy of every
    frame are the same as fp32; with the text side only, the durations are, but the prosody moves."""
    torch.manual_seed(0)
    model = Student(Config(head="convnext-src", source_phase="seeded")).eval()
    ids = torch.randint(16, 170, (1, 30), generator=torch.Generator().manual_seed(1))
    ids[0, 0] = ids[0, -1] = 0

    def prosody(m):
        with torch.inference_mode():
            hidden, mask = m.encode(ids, torch.tensor([30]), torch.tensor([0]))
            durations = m.predict_durations(hidden, mask)
            frames, frame_mask, _, _ = m.expand(hidden, durations, mask, torch.tensor([0]))
            return durations, m.predict_prosody(frames, frame_mask)[1]

    durations, reference = prosody(model)
    kept_durations, kept = prosody(half_model(model, TEXT_PROSODY_SIDE))
    text_durations, text = prosody(half_model(model, TEXT_SIDE))
    assert torch.equal(kept_durations, durations) and torch.equal(kept, reference)
    assert torch.equal(text_durations, durations) and not torch.equal(text, reference)
