"""The harmonic head (issue #78): the ConvNeXt head with a pulse-train source at F0."""

import math

import numpy as np
import pytest
import torch
from test_train import arguments, fake_data

from aula_voice.config import HARMONIC_FIELDS, Config
from aula_voice.export import export
from aula_voice.listen import student_from_checkpoint
from aula_voice.model import SCHROEDER_PHASES, SEEDED_PHASES, HarmonicHead, Student, harmonic_train, hash32, parameter_counts
from aula_voice.source_filter import pulse_train
from aula_voice.train import Trainer

HARMONIC = Config(head="harmonic")
HOP, RATE = HARMONIC.hop, HARMONIC.sample_rate


def tokens(length=24, seed=0):
    ids = torch.randint(16, 170, (1, length), generator=torch.Generator().manual_seed(seed))
    ids[0, 0] = ids[0, -1] = 0
    return ids


def flat_pitch(hz, frames, batch=1):
    condition = torch.zeros(batch, frames, 3)
    condition[..., 0] = math.log(hz / HARMONIC.pitch_reference_hz)
    condition[..., 1] = 1.0
    return condition


def pure_source(head):
    """Weights for a gain of 1 on every bin and no aperiodic part: the head then gives its source."""
    with torch.no_grad():
        head.out.weight.zero_()
        head.out.bias.zero_()
        head.out.bias[head.bins:2 * head.bins] = -40.0


def test_the_configuration_and_the_shapes():
    assert Config.from_dict(HARMONIC.to_dict()) == HARMONIC
    assert set(HARMONIC.to_dict()) - set(Config().to_dict()) == set(HARMONIC_FIELDS) - {"aperiodic_cap", "source_phase",
                                                                                 "phase_cutoff_hz"}
    model = Student(HARMONIC)
    assert isinstance(model.head, HarmonicHead)
    counts, default = parameter_counts(model), parameter_counts(Student(Config()))
    # One more output for each of the 601 bins: the log gain of the source.
    assert counts["head"] - default["head"] == 256 * 601 + 601
    assert {k: v for k, v in counts.items() if k not in ("head", "total")} == {
        k: v for k, v in default.items() if k not in ("head", "total")}

    head = model.head.eval()
    hidden, condition = torch.randn(2, 30, HARMONIC.channels), flat_pitch(150, 30, 2)
    mask = torch.arange(30)[None] < torch.tensor([30, 20])[:, None]
    with torch.no_grad():
        assert head.source(condition, mask).shape == (2, 30 * HOP)
        assert head.source_spectrum(head.source(condition, mask), 30).shape == (2, 30, HARMONIC.n_fft // 2 + 1)
        wave = head(hidden, condition, mask)
    assert wave.shape == (2, 30 * HOP)
    assert float(wave[1, 20 * HOP:].abs().max()) == 0
    # The outputs start at the biases of the configuration.
    assert torch.all(head.out.bias[:head.bins] == HARMONIC.harmonic_gain_bias)
    assert torch.all(head.out.bias[head.bins:2 * head.bins] == HARMONIC.aperiodic_bias)


def test_two_runs_give_the_same_audio():
    torch.manual_seed(0)
    model = Student(HARMONIC).eval()
    ids = tokens()
    first, samples, durations = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    second, _, _ = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    assert torch.equal(first, second)
    assert first.shape[1] == int(samples) == int(durations.sum()) * HOP
    assert float(first.abs().max()) > 0

    # Training mode has no random part in the head either.
    head = model.head.train()
    hidden = torch.randn(2, 40, HARMONIC.channels)
    condition = flat_pitch(180, 40, 2)
    condition[..., 0] += 0.1 * torch.randn(2, 40)
    mask = torch.arange(40)[None] < torch.tensor([40, 25])[:, None]
    with torch.no_grad():
        assert torch.equal(head(hidden, condition, mask), head(hidden, condition, mask))
        # In a batch, padded after a longer row, a row gives the same audio as alone.
        head.eval()
        batch = head(hidden * mask[..., None], condition, mask)
        alone = head(hidden[1:, :25], condition[1:, :25], mask[1:, :25])
    torch.testing.assert_close(batch[1, :25 * HOP], alone[0], atol=1e-5, rtol=0)


@pytest.mark.parametrize("source_phase", ["pulse", "seeded", "schroeder", "learned", "hybrid"])
@pytest.mark.parametrize("hz", [120.0, 140.0, 220.0])
def test_the_source_phase_follows_f0(hz, source_phase):
    """At a fixed F0 on a bin (bins are 20 Hz apart), the phase of harmonic k moves 2 pi k F0 hop / rate
    from one frame to the next, whatever its start phase or the learned all-pass filter."""
    head = Student(Config(head="harmonic", source_phase=source_phase)).head
    if source_phase == "learned":
        with torch.no_grad():
            head.dispersion.copy_(torch.randn(len(head.dispersion), generator=torch.Generator().manual_seed(0)))
    frames = 40
    spectrum = head.source_spectrum(head.source(flat_pitch(hz, frames), None), frames)[0]
    step = RATE / HARMONIC.n_fft
    for k in (1, 2, 5, 12):
        bin_ = round(k * hz / step)
        phase = spectrum[4:-4, bin_].angle().double()
        moved = torch.remainder(phase[1:] - phase[:-1], 2 * math.pi)
        expected = math.remainder(2 * math.pi * k * hz * HOP / RATE, 2 * math.pi) % (2 * math.pi)
        error = torch.remainder(moved - expected + math.pi, 2 * math.pi) - math.pi
        assert float(error.abs().max()) < 1e-3, (hz, k)


def test_a_gain_of_1_gives_the_harmonic_spectrum_of_the_source():
    head = Student(HARMONIC).head.eval()
    pure_source(head)
    frames, hz = 80, 200.0
    condition = flat_pitch(hz, frames)
    with torch.no_grad():
        wave = head(torch.randn(1, frames, HARMONIC.channels), condition)
        source = head.source(condition, None)
    # Gain 1 and no aperiodic part: the inverse STFT gives the source back.
    torch.testing.assert_close(wave, source, atol=1e-4, rtol=0)
    # The spectrum is harmonic: peaks at the multiples of F0 up to 0.47 x 24 kHz (the top one fades in
    # as the pitch falls), nothing between them.
    middle = wave[0, 8 * HOP:72 * HOP].double().numpy()
    power = np.abs(np.fft.rfft(middle * np.hanning(len(middle)))) ** 2
    frequency = np.fft.rfftfreq(len(middle), 1 / RATE)
    whole = int(HARMONIC.harmonic_limit * RATE / hz)
    harmonics = np.arange(1, whole + 2) * hz
    near = np.min(np.abs(frequency[:, None] - harmonics[None]), axis=1) < 30
    assert power[near].sum() / power.sum() > 0.99999
    levels = [power[np.argmin(np.abs(frequency - f))] for f in harmonics[:whole]]
    assert max(levels) / min(levels) < 1.1   # all harmonics at the same level
    assert power[frequency > HARMONIC.harmonic_limit * RATE + 2 * hz].sum() / power.sum() < 1e-6


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_fp16_autocast_on_a_gpu():
    model = Student(HARMONIC).cuda().eval()
    hidden, condition = torch.randn(2, 30, HARMONIC.channels, device="cuda"), flat_pitch(150, 30, 2).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        half = model.head(hidden, condition)
    with torch.no_grad():
        full = model.head(hidden, condition)
    # The head turns autocast off: in fp16 training it gives the float32 audio.
    assert half.dtype == torch.float32 and torch.isfinite(half).all()
    torch.testing.assert_close(half, full, atol=1e-4, rtol=1e-4)


def test_only_the_convnext_head_exports(tmp_path):
    with pytest.raises(ValueError, match="ConvNeXt"):
        export(Student(HARMONIC), tmp_path / "student.onnx")


def test_fp16_autocast_gives_finite_gradients():
    """The trunk runs in autocast; the source, its STFT and the inverse STFT in float32 (as on the GPU)."""
    torch.manual_seed(0)
    model = Student(HARMONIC)
    hidden = torch.randn(2, 30, HARMONIC.channels, requires_grad=True)
    condition = flat_pitch(150, 30, 2)
    with torch.autocast("cpu", dtype=torch.float16):
        wave = model.head(hidden, condition)
    assert wave.dtype == torch.float32 and torch.isfinite(wave).all()
    wave.square().mean().backward()
    grads = [p.grad for p in model.head.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert float(model.head.out.weight.grad[:model.head.bins].abs().sum()) > 0


def test_a_training_step_with_the_harmonic_head(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    trainer = Trainer(arguments(data, out, "--head", "harmonic"), log=lambda _: None)
    assert isinstance(trainer.system.model.head, HarmonicHead)
    before = [p.detach().clone() for p in trainer.system.model.head.parameters()]
    metrics = trainer.train_step()
    assert np.isfinite(metrics["loss"])
    metrics = trainer.train_step()  # the adversarial phase
    assert "discriminator" in metrics and np.isfinite(metrics["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.system.model.head.parameters()))
    first, second = trainer.validate(), trainer.validate()
    assert first == second and np.isfinite(first["validation_predicted_mel"])

    trainer.save()
    resumed = Trainer(arguments(data, out, "--head", "harmonic"), log=lambda _: None)
    assert resumed.step == 2
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out), log=lambda _: None)
    state = torch.load(sorted(out.glob("checkpoint-*.pt"))[-1], map_location="cpu", weights_only=True)
    model = student_from_checkpoint(state)
    assert isinstance(model.head, HarmonicHead) and not model.training
    ids = tokens()
    wave, _, _ = model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    expected, _, _ = trainer.system.model.eval().synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))
    assert torch.equal(wave, expected)


GATED = Config(head="harmonic", aperiodic_cap=0.5)


def test_the_voiced_limit_configuration():
    # Off by default: the configuration of the head of PR #80 has no new key.
    assert "aperiodic_cap" not in HARMONIC.to_dict()
    assert GATED.to_dict()["aperiodic_cap"] == 0.5
    assert Config.from_dict(GATED.to_dict()) == GATED
    with pytest.raises(ValueError):
        Config(aperiodic_cap=0.5)
    with pytest.raises(ValueError):
        Config(head="harmonic", aperiodic_cap=-1.0)
    assert parameter_counts(Student(GATED)) == parameter_counts(Student(HARMONIC))


def test_the_voiced_limit_keeps_the_aperiodic_part_below_the_source():
    head = Student(GATED).head.eval()
    frames = 20
    condition = flat_pitch(150, frames)
    condition[0, 10:, 1] = 0.0   # the second half is unvoiced
    log_magnitude = torch.full((1, frames, head.bins), 5.0)   # a loud aperiodic part
    gain = torch.full((1, frames, head.bins), 0.1)
    source = head.source_spectrum(head.source(condition, None), frames)
    magnitude = torch.exp(log_magnitude)
    limited = head.voiced_limit(magnitude, log_magnitude, gain, source, condition[..., 1])
    level = source.abs().square().mean(-1).sqrt()
    # Voiced: at most cap x gain x the RMS level of the source. Unvoiced: free.
    assert torch.all(limited[0, :10] <= GATED.aperiodic_cap * 0.1 * level[0, :10, None] + 1e-6)
    assert torch.all(limited[0, :10] > 0.9 * GATED.aperiodic_cap * 0.1 * level[0, :10, None])
    assert torch.equal(limited[0, 10:], magnitude[0, 10:])

    # The whole head: the same audio on every run, and a row in a batch as alone.
    hidden = torch.randn(2, 30, GATED.channels)
    condition = flat_pitch(150, 30, 2)
    condition[:, ::3, 1] = 0.0
    mask = torch.arange(30)[None] < torch.tensor([30, 18])[:, None]
    with torch.no_grad():
        batch = head(hidden * mask[..., None], condition, mask)
        assert torch.equal(batch, head(hidden * mask[..., None], condition, mask))
        alone = head(hidden[1:, :18], condition[1:, :18], mask[1:, :18])
    torch.testing.assert_close(batch[1, :18 * HOP], alone[0], atol=1e-5, rtol=0)


def test_a_training_step_with_the_voiced_limit(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    trainer = Trainer(arguments(data, out, "--head", "harmonic", "--aperiodic-cap", "0.5"), log=lambda _: None)
    assert trainer.config.aperiodic_cap == 0.5
    assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out, "--head", "harmonic"), log=lambda _: None)
    assert Trainer(arguments(data, out, "--head", "harmonic", "--aperiodic-cap", "0.5"), log=lambda _: None).step == 1


SEEDED = Config(head="harmonic", aperiodic_cap=0.5, source_phase="seeded")


def test_the_seeded_phases_configuration():
    assert "source_phase" not in GATED.to_dict()
    assert SEEDED.to_dict()["source_phase"] == "seeded"
    assert Config.from_dict(SEEDED.to_dict()) == SEEDED
    with pytest.raises(ValueError):
        Config(source_phase="seeded")
    with pytest.raises(ValueError):
        Config(head="harmonic", source_phase="other")
    # The table is fixed: a change would change every trained model (and aula's engine must match it).
    assert hash32(0) == 0 and hash32(1) == 0x688990C0
    assert [round(p, 6) for p in SEEDED_PHASES[1:4]] == [1.028134, 0.71024, 0.607621]
    assert all(0 <= p < 2 * math.pi for p in SEEDED_PHASES)


def gliding_pitch(frames=120):
    return 140 * torch.exp(0.3 * torch.sin(torch.arange(frames) / 15.0))[None]


def test_the_seeded_source_is_the_pulse_train_with_other_start_phases():
    f0 = gliding_pitch()
    zero = harmonic_train(f0, RATE, HOP, HARMONIC.harmonic_limit, [0.0] * len(SEEDED_PHASES))
    torch.testing.assert_close(zero, pulse_train(f0, RATE, HOP, HARMONIC.harmonic_limit), atol=1e-3, rtol=0)
    seeded = harmonic_train(f0, RATE, HOP, HARMONIC.harmonic_limit, SEEDED_PHASES)
    assert torch.equal(seeded, harmonic_train(f0, RATE, HOP, HARMONIC.harmonic_limit, SEEDED_PHASES))
    # The same power, and a much lower crest factor (peak / RMS) than the in-phase pulse train.
    def crest(x):
        return float(x.abs().max() / x.square().mean().sqrt())
    assert abs(float(seeded.square().mean()) - float(zero.square().mean())) < 0.02
    assert crest(seeded) < 0.4 * crest(zero)


def test_a_gain_of_1_gives_the_seeded_source_and_the_same_audio_twice():
    head = Student(SEEDED).head.eval()
    pure_source(head)
    frames = 60
    condition = flat_pitch(200, frames)
    hidden = torch.randn(1, frames, SEEDED.channels)
    with torch.no_grad():
        wave = head(hidden, condition)
        assert torch.equal(wave, head(hidden, condition))
        source = head.source(condition, None)
    torch.testing.assert_close(wave, source, atol=1e-4, rtol=0)
    # The magnitude spectrum is the one of the pulse train: only the phases differ.
    pulse = Student(GATED).head.source(condition, None)
    spectrum = [torch.fft.rfft(x[0, 10 * HOP:50 * HOP]).abs() for x in (source, pulse)]
    peaks = spectrum[1] > 0.1 * spectrum[1].max()
    torch.testing.assert_close(spectrum[0][peaks], spectrum[1][peaks], rtol=0.02, atol=0)


def test_a_training_step_with_seeded_phases(tmp_path):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    extra = ("--head", "harmonic", "--aperiodic-cap", "0.5", "--source-phase", "seeded")
    trainer = Trainer(arguments(data, out, *extra), log=lambda _: None)
    assert trainer.config.source_phase == "seeded"
    assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out, "--head", "harmonic", "--aperiodic-cap", "0.5"), log=lambda _: None)
    assert Trainer(arguments(data, out, *extra), log=lambda _: None).step == 1


def crest(x):
    return float(x.abs().max() / x.square().mean().sqrt())


def test_the_schroeder_source():
    assert Config.from_dict(Config(head="harmonic", source_phase="schroeder").to_dict()).source_phase == "schroeder"
    assert SCHROEDER_PHASES[1] == 0.0 and abs(SCHROEDER_PHASES[2] - math.pi * 2 / 64) < 1e-12
    f0 = gliding_pitch()
    pulse = pulse_train(f0, RATE, HOP, HARMONIC.harmonic_limit)
    schroeder = harmonic_train(f0, RATE, HOP, HARMONIC.harmonic_limit, SCHROEDER_PHASES)
    assert torch.equal(schroeder, harmonic_train(f0, RATE, HOP, HARMONIC.harmonic_limit, SCHROEDER_PHASES))
    assert abs(float(schroeder.square().mean()) - float(pulse.square().mean())) < 0.02
    assert crest(schroeder) < 0.4 * crest(pulse)
    head = Student(Config(head="harmonic", aperiodic_cap=0.5, source_phase="schroeder")).head.eval()
    hidden, condition = torch.randn(1, 40, HARMONIC.channels), flat_pitch(150, 40)
    with torch.no_grad():
        assert torch.equal(head(hidden, condition), head(hidden, condition))


def test_the_learned_all_pass_source():
    config = Config(head="harmonic", aperiodic_cap=0.5, source_phase="learned")
    assert Config.from_dict(config.to_dict()) == config
    model = Student(config)
    head = model.head
    # 16 parameters more than the in-phase head; they start at 0, so the source starts as the pulse train.
    assert parameter_counts(model)["head"] - parameter_counts(Student(GATED))["head"] == 16
    pulse_head = Student(GATED).head
    frames = 40
    condition = flat_pitch(130, frames)
    source = head.source(condition, None)
    torch.testing.assert_close(head.source_spectrum(source, frames), pulse_head.source_spectrum(source, frames))
    # With other coefficients: the same magnitudes, other phases, and the same audio twice.
    with torch.no_grad():
        head.dispersion.copy_(torch.randn(16, generator=torch.Generator().manual_seed(1)))
    turned = head.source_spectrum(source, frames)
    torch.testing.assert_close(turned.abs(), pulse_head.source_spectrum(source, frames).abs())
    assert not torch.allclose(turned, pulse_head.source_spectrum(source, frames))
    head.eval()
    hidden = torch.randn(1, frames, config.channels)
    with torch.no_grad():
        assert torch.equal(head(hidden, condition), head(hidden, condition))
    # It learns: the loss gives the coefficients a gradient.
    head.train()
    head(hidden, condition).square().mean().backward()
    assert head.dispersion.grad is not None and float(head.dispersion.grad.abs().sum()) > 0


@pytest.mark.parametrize("source_phase", ["schroeder", "learned", "hybrid"])
def test_a_training_step_with_each_new_source_phase(tmp_path, source_phase):
    data = fake_data(tmp_path / "data")
    out = tmp_path / "run"
    extra = ("--head", "harmonic", "--aperiodic-cap", "0.5", "--source-phase", source_phase)
    trainer = Trainer(arguments(data, out, *extra), log=lambda _: None)
    assert np.isfinite(trainer.train_step()["loss"])
    trainer.save()
    assert Trainer(arguments(data, out, *extra), log=lambda _: None).step == 1


def test_the_hybrid_source():
    config = Config(head="harmonic", aperiodic_cap=0.5, source_phase="hybrid", phase_cutoff_hz=800.0)
    assert Config.from_dict(config.to_dict()) == config and config.to_dict()["phase_cutoff_hz"] == 800.0
    assert "phase_cutoff_hz" not in Config(head="harmonic", source_phase="seeded").to_dict()
    f0 = gliding_pitch()
    limit = HARMONIC.harmonic_limit
    hybrid = harmonic_train(f0, RATE, HOP, limit, SEEDED_PHASES, cutoff=1000.0)
    assert torch.equal(hybrid, harmonic_train(f0, RATE, HOP, limit, SEEDED_PHASES, cutoff=1000.0))
    pulse = pulse_train(f0, RATE, HOP, limit)
    seeded = harmonic_train(f0, RATE, HOP, limit, SEEDED_PHASES)
    # The same power, and a much lower crest factor than the pulse train.
    assert abs(float(hybrid.square().mean()) - float(pulse.square().mean())) < 0.02
    assert crest(hybrid) < 0.4 * crest(pulse)
    # Below the cutoff it is the pulse train, above cutoff + width the seeded source.
    def band(x, low, high):
        spectrum = torch.fft.rfft(x[0])
        frequency = torch.fft.rfftfreq(x.shape[1], 1 / RATE)
        spectrum[(frequency < low) | (frequency >= high)] = 0
        return torch.fft.irfft(spectrum, n=x.shape[1])
    middle = slice(20 * HOP, 100 * HOP)
    torch.testing.assert_close(band(hybrid, 0, 600)[middle], band(pulse, 0, 600)[middle], atol=2e-3, rtol=0)
    torch.testing.assert_close(band(hybrid, 2000, 8000)[middle], band(seeded, 2000, 8000)[middle], atol=2e-3, rtol=0)
    # A smooth step, not a switch: the magnitude spectrum has the harmonics only (no click between them).
    flat = harmonic_train(torch.full((1, 120), 200.0), RATE, HOP, limit, SEEDED_PHASES, cutoff=1000.0)
    power = torch.fft.rfft(flat[0, 20 * HOP:100 * HOP] * torch.hann_window(80 * HOP)).abs().square()
    frequency = torch.fft.rfftfreq(80 * HOP, 1 / RATE)
    near = (frequency / 200.0 - torch.round(frequency / 200.0)).abs() * 200.0 < 30
    assert float(power[near].sum() / power.sum()) > 0.99999
    head = Student(config).head.eval()
    hidden, condition = torch.randn(1, 40, HARMONIC.channels), flat_pitch(150, 40)
    with torch.no_grad():
        assert torch.equal(head(hidden, condition), head(hidden, condition))
