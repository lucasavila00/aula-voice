"""The soft edge of the source of the head convnext-src (issue #138, arm 36): Config.source_fade."""

import math
import warnings

import numpy as np
import onnxruntime as ort
import pytest
import torch
from test_convnext_src_export import Source, gliding_condition
from test_train import arguments, fake_data

from aula_voice.config import Config
from aula_voice.export import export
from aula_voice.model import SEEDED_PHASES, Student, harmonic_train
from aula_voice.train import EXPORT_MIN_SNR_DB_SOURCE, Trainer, snr_db

LIMIT = 0.1042   # 2.5 kHz, arm 35
ARM35 = Config(head="convnext-src", source_phase="seeded", source_aperiodic=True, harmonic_limit=LIMIT, head_fft=600)
EDGE = Config(head="convnext-src", source_phase="seeded", source_aperiodic=True, harmonic_limit=LIMIT, head_fft=600,
              source_fade=1.0)
HZ = LIMIT * EDGE.sample_rate
MARGIN = 2 * EDGE.sample_rate / EDGE.istft_fft   # the main lobe of the window


def test_the_configuration():
    assert Config.from_dict(EDGE.to_dict()) == EDGE and EDGE.to_dict()["source_fade"] == 1.0
    # Off by default: the configuration of arm 35 has no new key, so its checkpoints load as before.
    assert "source_fade" not in ARM35.to_dict()
    assert Config.from_dict(ARM35.to_dict()).source_fade == 0
    for wrong in (dict(source_fade=-1.0), dict(source_fade=1.0, harmonic_limit=0.47),
                  dict(source_fade=1.0, source_phase="pulse"), dict(source_fade=3.0)):
        with pytest.raises(ValueError, match="source_fade"):
            Config(**{**ARM35.__dict__, **wrong})
    with pytest.raises(ValueError, match="source_fade"):
        Config(head="harmonic", harmonic_limit=LIMIT, source_phase="seeded", source_fade=1.0)


def old_harmonic_train(f0, sample_rate, hop, limit, phases):
    """The source before issue #138, written out: the reference for source_fade 0."""
    frames = f0.shape[1]
    knots = torch.log(f0.double().clamp_min(1.0))
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = torch.exp(knots[:, low] * (1 - weight) + knots[:, low + 1] * weight)
    theta = torch.remainder(2 * math.pi * torch.cumsum(frequency / sample_rate, dim=1), 2 * math.pi)
    harmonics = (limit * sample_rate / frequency).clamp_min(1.0)
    top = int(math.ceil(float(harmonics.max())))
    theta, harmonics = theta.float(), harmonics.float()
    full = int(math.floor(float(harmonics.min())))
    wave = torch.zeros_like(theta)
    for k in range(1, top + 1):
        part = torch.cos(k * theta + phases[k])
        wave += part if k <= full else (harmonics - (k - 1)).clamp(0.0, 1.0) * part
    return wave * torch.sqrt(2.0 / harmonics)


def test_no_fade_gives_the_source_as_before():
    head = Student(ARM35).head
    f0 = head.frequency(gliding_condition(60)[..., 0])
    expected = old_harmonic_train(f0, ARM35.sample_rate, ARM35.hop, LIMIT, SEEDED_PHASES)
    # The harmonics are summed in blocks (model.harmonic_sum): the same up to the rounding of the sum.
    close = dict(atol=2e-5, rtol=0)
    torch.testing.assert_close(harmonic_train(f0, ARM35.sample_rate, ARM35.hop, LIMIT, SEEDED_PHASES), expected, **close)
    with torch.no_grad():
        torch.testing.assert_close(head.source(gliding_condition(60), None), expected, **close)


def test_no_fade_gives_the_audio_of_arm_35():
    """The same weights with source_fade 0 and with the configuration of arm 35 (no key): the same audio."""
    torch.manual_seed(0)
    old = Student(ARM35).eval()
    new = Student(Config(**{**ARM35.__dict__, "source_fade": 0.0})).eval()
    new.load_state_dict(old.state_dict())
    hidden, condition = torch.randn(1, 40, ARM35.channels), gliding_condition(40)
    with torch.no_grad():
        assert torch.equal(new.head(hidden, condition), old.head(hidden, condition))


def source_spectrum(config, frames=80):
    head = Student(config).head.eval()
    with torch.no_grad():
        spectrum = head.source_spectrum(head.source(gliding_condition(frames), None), frames)
    return head, spectrum, torch.fft.rfftfreq(config.istft_fft, 1 / config.sample_rate)


def test_the_edge_has_harmonics_up_to_one_octave_above_the_limit():
    _, edge, bins = source_spectrum(EDGE)
    _, sharp, _ = source_spectrum(ARM35)
    def share(spectrum, band):
        power = spectrum.abs().square()
        return float(power[..., band].sum() / power.sum())

    # In the edge: much more than the leakage of the sharp limit (the pitch glides fast in this curve).
    inside = (bins > HZ + MARGIN) & (bins < 2 * HZ - MARGIN)
    assert share(edge, inside) > 0.1 and share(edge, inside) > 10 * share(sharp, inside)
    # Above the end of the edge, only leakage, as above the sharp limit.
    assert share(edge, bins > 2 * HZ + MARGIN) < 1e-4
    # Below the limit, the harmonics keep their level (at a steady pitch: no leakage from the glide).
    steady = torch.zeros(1, 40, 3)
    steady[..., 1] = 1.0
    below = bins < HZ - MARGIN
    levels = []
    for config in (EDGE, ARM35):
        head = Student(config).head.eval()
        with torch.no_grad():
            levels.append(head.source_spectrum(head.source(steady, None), 40)[:, 4:-4, below].abs())
    torch.testing.assert_close(levels[0], levels[1], atol=1e-4 * float(levels[1].max()), rtol=0)


def test_the_head_sees_the_edge_but_uses_the_source_phase_only_below_the_limit():
    head, spectrum, bins = source_spectrum(EDGE)
    features, phasor = head.source_features(spectrum)
    log_magnitude = features[..., :head.bins]
    silent = (math.log(1e-4) + 4) / 5   # the feature of a bin with no source
    # The input: the source up to the end of the edge, no source above it.
    assert bool((log_magnitude[..., (bins > HZ + MARGIN) & (bins < 1.8 * HZ)] > silent + 0.5).any())
    assert torch.equal(log_magnitude[..., bins > 2 * HZ + MARGIN], torch.full_like(log_magnitude[..., bins > 2 * HZ + MARGIN], silent))
    # The output: the source phasor below the limit, 1 above it.
    above = bins > HZ + MARGIN
    assert torch.equal(phasor[..., above], torch.ones_like(phasor[..., above]))
    below = bins < HZ - MARGIN
    assert float((phasor[..., below] - 1).abs().mean()) > 0.5


def test_a_row_in_a_batch_gives_the_same_audio_as_alone():
    torch.manual_seed(0)
    model = Student(EDGE).eval()
    hidden, condition = torch.randn(2, 30, EDGE.channels), gliding_condition(30).repeat(2, 1, 1)
    mask = torch.arange(30)[None] < torch.tensor([30, 20])[:, None]
    with torch.no_grad():
        batch = model.head(hidden, condition, mask)
        alone = model.head(hidden[1:, :20], condition[1:, :20])
    torch.testing.assert_close(batch[1:, :20 * EDGE.hop], alone, atol=1e-5, rtol=1e-4)


def session(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def test_the_source_in_the_graph_has_the_edge(tmp_path):
    head = Student(EDGE).head.eval()
    condition = gliding_condition(300)
    f0 = head.frequency(condition[..., 0])
    path = tmp_path / "source.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(Source(EDGE), (f0,), str(path), input_names=["f0"],
                          dynamic_axes={"f0": {1: "frames"}}, opset_version=17, dynamo=False)
    wave, = session(path).run(None, {"f0": f0.numpy()})
    with torch.no_grad():
        expected = head.source(condition, None).numpy()
    assert wave.shape == expected.shape and np.abs(wave - expected).max() < 1e-4


def test_the_onnx_graph_gives_the_audio_of_pytorch(tmp_path):
    torch.manual_seed(0)
    model = Student(EDGE).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = export(model, tmp_path / "student.onnx")
    ids = torch.randint(16, 170, (1, 30), generator=torch.Generator().manual_seed(5))
    ids[0, 0] = ids[0, -1] = 0
    audio, durations = session(path).run(
        None, {"input_ids": ids.numpy(), "voice": np.array([0]), "speed": np.array([1.0], dtype=np.float32)})
    wave, _, expected = model.synthesize(ids, torch.tensor([30]), torch.tensor([0]))
    assert np.array_equal(durations, expected.numpy())
    assert snr_db(wave.numpy(), audio) >= EXPORT_MIN_SNR_DB_SOURCE


def test_a_run_with_the_edge_starts_from_a_run_without_it(tmp_path):
    data = fake_data(tmp_path / "data")
    base = ("--head", "convnext-src", "--source-phase", "seeded", "--source-aperiodic",
            "--harmonic-limit", str(LIMIT), "--head-fft", "600")
    first = Trainer(arguments(data, tmp_path / "35", *base), log=lambda _: None)
    first.train_step()
    first.save()
    checkpoint = sorted((tmp_path / "35").glob("*.pt"))[0]
    logs = []
    edge = ("--source-fade", "1", "--init-from", str(checkpoint))
    trainer = Trainer(arguments(data, tmp_path / "36", *base, *edge), log=logs.append)
    assert '"fresh": []' in logs[-1]   # every weight comes from the run without the edge
    assert trainer.config.source_fade == 1.0
    for _ in range(2):
        assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    assert Trainer(arguments(data, tmp_path / "36", *base, *edge), log=lambda _: None).step == 2
    with pytest.raises(ValueError, match="configuration"):   # the edge is in the model configuration
        Trainer(arguments(data, tmp_path / "36", *base), log=lambda _: None)
