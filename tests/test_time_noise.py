"""The aperiodic noise in time of the head convnext-src (issue #146): the noise of Config.source_aperiodic."""

import math

import numpy as np
import pytest
import torch
from test_pretrain import arguments, fake_data
from test_twang_fixes import aperiodic_level, gliding_condition

from aula_voice.config import Config
from aula_voice.export import TimeNoiseGraph, export, time_noise_graph
from aula_voice.model import NOISE_SEED, Student, hann, hash32, istft_crop, time_noise, time_noise_spectrum
from aula_voice.pretrain import EXPORT_MIN_SNR_DB_SOURCE, snr_db

LIMIT = 0.1042   # 2.5 kHz, arm 35
TIME = Config(head="convnext-src", source_phase="seeded", source_aperiodic=True, harmonic_limit=LIMIT, head_fft=600,
              source_fade=1.0)
FLAGS = ("--head", "convnext-src", "--source-phase", "seeded", "--source-aperiodic", "--harmonic-limit", str(LIMIT),
         "--head-fft", "600", "--source-fade", "1")


def test_the_configuration():
    assert Config.from_dict(TIME.to_dict()) == TIME and "aperiodic_noise" not in TIME.to_dict()
    # The checkpoints of arms 37 and 38 and the release v0.2.12 have "aperiodic_noise": "time": they load.
    assert Config.from_dict({**TIME.to_dict(), "aperiodic_noise": "time"}) == TIME
    # The fixed phase table (issue #101) was removed.
    with pytest.raises(ValueError, match="aperiodic_noise"):
        Config.from_dict({**TIME.to_dict(), "aperiodic_noise": "table"})


def test_the_noise_is_the_hash_of_the_sample_index():
    samples = time_noise(-150, 1000).double()
    for n in (-150, -1, 0, 7, 849):
        expected = ((hash32(NOISE_SEED + n) + 0.5) / 2 ** 32 - 0.5) * math.sqrt(12)
        assert samples[n + 150].item() == pytest.approx(expected, abs=1e-6)
    many = time_noise(0, 200_000).double()
    assert abs(float(many.mean())) < 0.01 and float(many.var()) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("config", [TIME, Config(**{**TIME.__dict__, "head_fft": 0})], ids=["600", "1200"])
def test_the_noise_never_repeats_within_max_frames(config):
    noise = Student(config).head.noise
    assert noise.shape == (config.max_frames, config.istft_fft // 2 + 1)
    rows = {row.numpy().tobytes() for row in noise}
    assert len(rows) == config.max_frames
    # Each bin has a mean power of 1.
    assert float(noise.abs().square().mean()) == pytest.approx(1.0, abs=0.02)


def test_a_row_of_the_noise_is_the_same_for_every_length():
    head = Student(TIME).head
    torch.testing.assert_close(time_noise_spectrum(TIME, 40), head.noise[:40], rtol=0, atol=1e-6)
    # Longer than max_frames: computed on the call, with the same rows.
    torch.testing.assert_close(head.noise_rows(TIME.max_frames + 5)[:TIME.max_frames], head.noise, rtol=0, atol=1e-5)


def output_level_db(config, frames=400, magnitude=0.3):
    """The aperiodic part alone with a constant magnitude: the power of its output's STFT (the same frames)
    over the power that it requests, in dB. The frames near the ends are left out."""
    head = Student(config).head
    size = config.istft_fft
    spectrum = magnitude * head.noise_rows(frames)[None]
    wave = istft_crop(torch.fft.irfft(spectrum, n=size, dim=-1), hann(size), config.hop, frames)
    output = head.source_spectrum(wave, frames)[0, 4:-4]
    return 10 * math.log10(float(output.abs().square().mean()) / magnitude ** 2)


@pytest.mark.parametrize("head_fft", [600, 0], ids=["600", "1200"])
def test_the_output_has_the_level_that_the_head_requests(head_fft):
    assert abs(output_level_db(Config(**{**TIME.__dict__, "head_fft": head_fft}))) < 0.5


def test_the_same_tokens_give_the_same_audio_bit_for_bit():
    torch.manual_seed(0)
    model = Student(TIME).eval()
    aperiodic_level(model.head, 0.0)
    again = Student(TIME).eval()
    again.load_state_dict(model.state_dict())   # the noise is not in the state: each model makes its own
    ids = torch.randint(16, 170, (1, 30), generator=torch.Generator().manual_seed(5))
    ids[0, 0] = ids[0, -1] = 0
    waves = [m.synthesize(ids, torch.tensor([30]), torch.tensor([0]))[0] for m in (model, model, again)]
    assert torch.equal(waves[0], waves[1]) and torch.equal(waves[0], waves[2])
    assert "head.noise" not in model.state_dict()


def test_a_row_in_a_batch_gives_the_same_audio_as_alone():
    torch.manual_seed(0)
    model = Student(TIME).eval()
    aperiodic_level(model.head, 1.0)
    hidden, condition = torch.randn(2, 30, TIME.channels), gliding_condition(30).repeat(2, 1, 1)
    mask = torch.arange(30)[None] < torch.tensor([30, 20])[:, None]
    with torch.no_grad():
        batch = model.head(hidden, condition, mask)
        alone = model.head(hidden[1:, :20], condition[1:, :20])
    torch.testing.assert_close(batch[1:, :20 * TIME.hop], alone, atol=1e-5, rtol=1e-4)


def test_a_checkpoint_of_arm_38_resumes(tmp_path):
    """The checkpoints of arms 37 and 38 have "aperiodic_noise": "time" in their configuration: they resume."""
    from aula_voice.pretrain import Trainer

    data = fake_data(tmp_path / "data")
    out = tmp_path / "38"
    first = Trainer(arguments(data, out, *FLAGS), log=lambda _: None)
    assert np.isfinite(first.train_step()["loss"])
    first.save()
    saved = sorted(out.glob("*.pt"))
    assert saved

    def write(value):
        for path in saved:
            state = torch.load(path, map_location="cpu", weights_only=True)
            state["config"]["aperiodic_noise"] = value
            torch.save(state, path)

    write("time")
    trainer = Trainer(arguments(data, out, *FLAGS), log=lambda _: None)
    assert trainer.step == 1 and np.isfinite(trainer.train_step()["loss"])
    write("table")   # the fixed phase table was removed
    with pytest.raises(ValueError, match="configuration"):
        Trainer(arguments(data, out, *FLAGS), log=lambda _: None)


def test_a_run_starts_from_the_weights_of_a_checkpoint_of_arm_36(tmp_path):
    """--init-from takes the weights only. The noise was never a weight (with the table of arm 36 too), so a
    checkpoint of v0.2.11 and earlier gives every weight to a new run."""
    from aula_voice.pretrain import Trainer

    data = fake_data(tmp_path / "data")
    first = Trainer(arguments(data, tmp_path / "36", *FLAGS), log=lambda _: None)
    first.train_step()
    first.save()
    checkpoint = sorted((tmp_path / "36").glob("*.pt"))[0]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert not [k for k in state["model"] if "noise" in k]
    logs = []
    trainer = Trainer(arguments(data, tmp_path / "39", *FLAGS, "--init-from", str(checkpoint)), log=logs.append)
    assert '"fresh": []' in logs[-1]   # every weight comes from the checkpoint
    for _ in range(2):
        assert np.isfinite(trainer.train_step()["loss"])
    check = trainer.export_check()   # the ONNX graph has the noise in time (issue #147)
    assert check["export_durations_equal"] and check["export_pass"], check


class NoiseSamples(torch.nn.Module):
    def forward(self, n):
        return time_noise_graph(n)


def test_the_graph_makes_the_samples_of_the_noise_bit_for_bit(tmp_path):
    """The noise in the ONNX graph (issue #147): hash32 with arithmetic only, the same float32 samples."""
    import onnxruntime as ort

    start, count = -450, 20_000
    n = torch.arange(start, start + count)
    # Also indices far from 0, where every bit of the hash input is used.
    far = torch.tensor([2 ** 31 - 1, 2 ** 31, 2 ** 32 - NOISE_SEED - 1, 2 ** 32 - NOISE_SEED, 3_000_000_123])
    path = tmp_path / "noise.onnx"
    torch.onnx.export(NoiseSamples(), (n,), str(path), input_names=["n"], dynamic_axes={"n": {0: "count"}},
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for indices in (n, far):
        samples, = session.run(None, {"n": indices.numpy()})
        expected = torch.cat([time_noise(int(i), 1) for i in indices]) if indices is far else time_noise(start, count)
        assert np.array_equal(samples, expected.numpy())
        assert torch.equal(time_noise_graph(indices), expected)


@pytest.mark.parametrize("head_fft", [600, 0], ids=["600", "1200"])
def test_the_noise_spectrum_in_the_graph_is_the_noise_of_the_head(head_fft):
    config = Config(**{**TIME.__dict__, "head_fft": head_fft})
    head = Student(config).head
    real, imaginary = TimeNoiseGraph(config)(torch.arange(300), torch.zeros(1, 1, dtype=torch.int64))
    torch.testing.assert_close(torch.complex(real, imaginary), head.noise[:300], rtol=0, atol=1e-5)


def test_the_onnx_graph_gives_the_audio_of_pytorch(tmp_path):
    import onnxruntime as ort

    torch.manual_seed(0)
    model = Student(TIME).eval()
    aperiodic_level(model.head, 1.0)   # a loud aperiodic part, so the noise counts in the audio
    path = export(model, tmp_path / "student.onnx")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for length, seed in ((12, 1), (40, 2)):
        ids = torch.randint(16, 170, (1, length), generator=torch.Generator().manual_seed(seed))
        ids[0, 0] = ids[0, -1] = 0
        audio, durations = session.run(None, {"input_ids": ids.numpy(), "voice": np.array([0]),
                                              "speed": np.array([1.0], dtype=np.float32)})
        with torch.no_grad():
            wave, _, expected = model.synthesize(ids, torch.tensor([length]), torch.tensor([0]))
        assert np.array_equal(durations, expected.numpy())
        assert audio.shape == tuple(wave.shape) and snr_db(wave.numpy(), audio) >= EXPORT_MIN_SNR_DB_SOURCE
