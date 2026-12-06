"""The mix of the harmonic phase and the noise phase in the head convnext-src (issue #115): --source-mix."""

import json
import warnings

import numpy as np
import onnxruntime as ort
import pytest
import torch
from test_convnext_src_stable import gliding_condition
from test_train import arguments, fake_data

from aula_voice.config import Config
from aula_voice.export import export
from aula_voice.model import NOISE_FRAMES, Student, noise_phases
from aula_voice.train import EXPORT_MIN_SNR_DB_SOURCE, Trainer, mix_start_weights, snr_db

LIMIT = 0.2083   # arm 23's band limit
BASE = Config(head="convnext-src", source_phase="seeded", harmonic_limit=LIMIT)
APERIODIC = Config(head="convnext-src", source_phase="seeded", harmonic_limit=LIMIT, source_aperiodic=True)
MIX = Config(head="convnext-src", source_phase="seeded", harmonic_limit=LIMIT, source_mix=True)


def spectrum(head, hidden, condition):
    with torch.no_grad():
        real, imaginary = head.spectrum(hidden, condition, None)
    return torch.complex(real, imaginary)


def test_the_configuration():
    assert Config.from_dict(MIX.to_dict()) == MIX and MIX.to_dict()["source_mix"]
    # Off by default: the configuration of arm 23 has no new key.
    assert "source_mix" not in APERIODIC.to_dict()
    with pytest.raises(ValueError, match="source_mix"):
        Config(head="harmonic", source_mix=True)
    with pytest.raises(ValueError, match="source_mix"):
        Config(head="convnext-src", source_mix=True, source_aperiodic=True)


def test_an_unvoiced_frame_has_only_the_noise_phase():
    torch.manual_seed(0)
    model = Student(MIX).eval()
    with torch.no_grad():   # a mix that is not at its start value: the trunk would choose the harmonic phase
        model.head.out.weight[2 * model.head.bins:].normal_(0.0, 0.5)
        model.head.out.bias[2 * model.head.bins:] = 3.0
    frames = NOISE_FRAMES + 20   # past the end of the table: frame t has row t mod NOISE_FRAMES
    hidden, condition = torch.randn(1, frames, MIX.channels), gliding_condition(frames)
    condition[..., 1] = 0.0
    total = spectrum(model.head, hidden, condition)[0]
    table = noise_phases(model.head.bins)[torch.arange(frames) % NOISE_FRAMES]
    expected = torch.polar(torch.ones_like(table), table)
    phasor = total.to(torch.complex128) / total.abs().to(torch.float64)
    assert float((phasor - expected).abs().max()) < 1e-5
    # Voiced, the same weights give another phase: the mix is on.
    condition[..., 1] = 1.0
    voiced = spectrum(model.head, hidden, condition)[0]
    assert float((voiced.to(torch.complex128) / voiced.abs() - expected).abs().mean()) > 0.1


def test_a_warm_start_from_arm_23_keeps_the_voiced_sound():
    torch.manual_seed(0)
    arm23 = Student(APERIODIC).eval()
    with torch.no_grad():
        arm23.head.out.bias[2 * arm23.head.bins:] = 0.0   # a loud aperiodic part, which the mix drops
    weights = arm23.state_dict()
    # The head without the mix and without the aperiodic part, with the same weights.
    plain = Student(BASE).eval()
    plain.load_state_dict({k: (v[:2 * plain.head.bins] if k.startswith("head.out.") else v) for k, v in weights.items()})
    mixed = Student(MIX).eval()
    mixed.load_state_dict(mix_start_weights(mixed, weights))
    hidden, condition = torch.randn(1, 60, MIX.channels), gliding_condition(60, seed=2)
    expected, got = spectrum(plain.head, hidden, condition), spectrum(mixed.head, hidden, condition)
    assert float((got - expected).abs().max()) <= 1e-4 * float(expected.abs().max())
    # Unvoiced, the warm start changes the sound: the noise phase in place of the harmonic phase.
    condition[..., 1] = 0.0
    expected, got = spectrum(plain.head, hidden, condition), spectrum(mixed.head, hidden, condition)
    assert float((got - expected).abs().mean()) > 0.1 * float(expected.abs().mean())


def run(path, ids):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"input_ids": ids.numpy(), "voice": np.array([0]), "speed": np.array([1.0], dtype=np.float32)})


def test_the_same_tokens_give_the_same_bytes_in_pytorch_and_in_onnx(tmp_path):
    torch.manual_seed(0)
    model = Student(MIX).eval()
    with torch.no_grad():   # a mix between 0 and 1, so both phases are heard
        model.head.out.weight[2 * model.head.bins:].normal_(0.0, 0.5)
        model.head.out.bias[2 * model.head.bins:] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = export(model, tmp_path / "student.onnx")
    ids = torch.randint(16, 170, (1, 30), generator=torch.Generator().manual_seed(5))
    ids[0, 0] = ids[0, -1] = 0
    first, _, durations = model.synthesize(ids, torch.tensor([30]), torch.tensor([0]))
    second, _, _ = model.synthesize(ids, torch.tensor([30]), torch.tensor([0]))
    assert torch.equal(first, second)
    audio, onnx_durations = run(path, ids)
    again, _ = run(path, ids)
    assert np.array_equal(audio, again)
    assert np.array_equal(onnx_durations, durations.numpy())
    assert snr_db(first.numpy(), audio) >= EXPORT_MIN_SNR_DB_SOURCE


def test_a_run_starts_from_a_checkpoint_of_arm_23(tmp_path):
    data = fake_data(tmp_path / "data")
    base = ("--head", "convnext-src", "--source-phase", "seeded", "--harmonic-limit", str(LIMIT))
    old = Trainer(arguments(data, tmp_path / "arm23", *base, "--source-aperiodic"), log=lambda _: None)
    assert np.isfinite(old.train_step()["loss"])
    old.save()
    checkpoint = sorted((tmp_path / "arm23").glob("*.pt"))[0]
    logs = []
    new = Trainer(arguments(data, tmp_path / "arm26", *base, "--source-mix", "--init-from", str(checkpoint)),
                  log=logs.append)
    assert any(json.loads(line).get("mix_started") for line in logs)
    head = new.system.model.head
    assert torch.equal(head.out.weight[:2 * head.bins], old.system.model.head.out.weight[:2 * head.bins])
    for _ in range(2):   # the second step is in the adversarial phase
        assert np.isfinite(new.train_step()["loss"])
