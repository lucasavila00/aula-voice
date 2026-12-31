"""Real noise in the highs of unvoiced frames (Config.unvoiced_noise) and its losses (losses.NoiseRegion)."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_time_noise import FLAGS, TIME
from test_pretrain import arguments, fake_data
from test_twang_fixes import gliding_condition

from aula_voice.config import Config
from aula_voice.export import export_head
from aula_voice.losses import NoiseRegion, PhaseLoss, SpectralLoss
from aula_voice.model import Student
from aula_voice.pretrain import EXPORT_MIN_SNR_DB_SOURCE, Trainer, snr_db

ABOVE = 4000.0
RULE = replace(TIME, unvoiced_noise=ABOVE)
FRAMES = 60
UNVOICED = slice(20, 40)


def heads():
    """The same weights without and with the rule, and an input with unvoiced frames in the middle."""
    torch.manual_seed(0)
    plain, rule = Student(TIME).eval(), Student(RULE).eval()
    rule.load_state_dict(plain.state_dict())
    condition = gliding_condition(FRAMES)
    condition[..., 1] = 1.0
    condition[:, UNVOICED, 1] = 0.0
    return plain.head, rule.head, torch.randn(1, FRAMES, TIME.channels), condition


def test_the_configuration():
    assert "unvoiced_noise" not in TIME.to_dict()
    assert Config.from_dict(RULE.to_dict()) == RULE
    with pytest.raises(ValueError, match="unvoiced_noise"):
        Config(unvoiced_noise=ABOVE)


def test_only_the_highs_of_unvoiced_frames_change():
    plain, rule, hidden, condition = heads()
    with torch.no_grad():
        before = torch.complex(*plain.spectrum(hidden, condition, None))[0]
        after = torch.complex(*rule.spectrum(hidden, condition, None))[0]
        waves = [head(hidden, condition)[0] for head in (plain, rule, rule)]
        output = rule.trunk(hidden, condition, None, extra=rule.source_in(rule.source_features(
            rule.source_spectrum(rule.source(condition, None), FRAMES))[0]))[0]
    region = torch.zeros_like(before, dtype=torch.bool)
    region[UNVOICED, int(ABOVE * TIME.istft_fft / TIME.sample_rate) + 1:] = True
    assert torch.equal(after[~region], before[~region])
    # The region is the noise, at the level of the two parts together.
    log_magnitude, _, aperiodic = output.split(rule.bins, dim=-1)
    level = ((2 * log_magnitude).exp() + (2 * aperiodic).exp()).sqrt()
    torch.testing.assert_close(after[region], (level * rule.noise_rows(FRAMES))[region], rtol=1e-4, atol=1e-6)
    # The audio of the voiced frames that no unvoiced window reaches is the same, and two runs are equal.
    first, last = UNVOICED.start - 1, UNVOICED.stop + 1
    assert torch.equal(waves[1][:first * TIME.hop], waves[0][:first * TIME.hop])
    assert torch.equal(waves[1][last * TIME.hop:], waves[0][last * TIME.hop:])
    assert not torch.equal(waves[1], waves[0]) and torch.equal(waves[1], waves[2])


def noises(level=0.1):
    """Two different noises above ABOVE, [1, samples] each, and the region: all frames are unvoiced."""
    size = 200 * TIME.hop
    waves = []
    for seed in (1, 2):
        spectrum = torch.fft.rfft(torch.randn(1, size, generator=torch.Generator().manual_seed(seed)))
        spectrum[:, :int((ABOVE + 500) * size / TIME.sample_rate)] = 0
        waves.append(level * torch.fft.irfft(spectrum))
    region = NoiseRegion(torch.full((1, 200), ABOVE), TIME.hop, TIME.sample_rate)
    return waves[0], waves[1], torch.tensor([size]), region


@pytest.mark.parametrize("resolutions", [((512, 128), (1024, 256)), ((256, 64),)], ids=["default", "short"])
def test_the_phase_loss_ignores_the_region(resolutions):
    predicted, target, lengths, region = noises()
    loss = PhaseLoss(resolutions=resolutions)
    assert min(float(x) for x in loss(predicted, target, lengths)) > 0.5
    predicted.requires_grad_()
    ignored = sum(loss(predicted, target, lengths, region))
    assert float(ignored) < 0.02   # only the bins just below the limit
    # No unvoiced frame: the loss is as without the region.
    voiced = replace(region, limit=torch.full_like(region.limit, math.inf))
    for x, y in zip(loss(predicted, target, lengths, voiced), loss(predicted, target, lengths)):
        assert float(x) == float(y)


def test_the_spectral_losses_compare_levels_in_the_region():
    predicted, target, lengths, region = noises()
    loss = SpectralLoss(TIME.sample_rate)
    exact, exact_mel = loss(predicted, target, lengths)
    level, level_mel = loss(predicted, target, lengths, region)
    # The mel bands are averages already, so the mel distance falls less.
    assert float(level) < 0.6 * float(exact) and float(level_mel) < 0.85 * float(exact_mel)
    # A level that is 6 dB too high still costs, and the gradient makes it lower.
    gain = torch.tensor(2.0, requires_grad=True)
    _, louder = loss(gain * predicted, target, lengths, region)
    louder.backward()
    assert float(louder) > 3 * float(level_mel) and float(gain.grad) > 0 and math.isfinite(float(gain.grad))
    voiced = replace(region, limit=torch.full_like(region.limit, math.inf))
    assert [float(x) for x in loss(predicted, target, lengths, voiced)] == [float(exact), float(exact_mel)]


def test_a_run_goes_on_from_a_checkpoint_with_its_critics(tmp_path):
    data = fake_data(tmp_path / "data")
    flags = (*FLAGS, "--phase-loss", "2", "--short-windows", "--prosody-critic", "1", "--gan-start", "0")
    first = Trainer(arguments(data, tmp_path / "39", *flags), log=lambda _: None)
    first.train_step()
    first.save()
    checkpoint = str(next((tmp_path / "39").glob("*.pt")))
    rule = (*flags, "--unvoiced-noise", str(ABOVE), "--init-from", checkpoint, "--init-critics")
    trainer = Trainer(arguments(data, tmp_path / "41", *rule), log=lambda _: None)
    for name in ("system", "critics", "prosody_critic"):
        old, new = getattr(first, name).state_dict(), getattr(trainer, name).state_dict()
        assert old.keys() == new.keys() and all(torch.equal(old[k], new[k]) for k in old)
    for _ in range(2):
        assert np.isfinite(list(trainer.train_step().values())).all()


def test_the_onnx_graph_has_the_rule(tmp_path):
    """The head's graph gives PyTorch's audio with voiced and unvoiced frames, and for all lengths."""
    import onnxruntime as ort

    plain, rule, hidden, condition = heads()
    students = [Student(config).eval() for config in (TIME, RULE)]
    for student, head in zip(students, (plain, rule)):
        student.head.load_state_dict(head.state_dict())
    paths = [export_head(student, tmp_path / f"{i}.onnx") for i, student in enumerate(students)]
    without, session = (ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]) for path in paths)
    for frames in (UNVOICED.start, FRAMES):   # voiced frames only, then both kinds
        inputs = {"hidden": hidden[:, :frames].numpy(), "condition": condition[:, :frames].numpy()}
        with torch.no_grad():
            wave = rule(hidden[:, :frames], condition[:, :frames]).numpy()
        audio, = session.run(None, inputs)
        assert snr_db(wave, audio) >= EXPORT_MIN_SNR_DB_SOURCE
        assert np.array_equal(audio, without.run(None, inputs)[0]) == (frames == UNVOICED.start)
