import json
from pathlib import Path

import pytest
import torch

from aula_voice.config import Config
from aula_voice.model import Student
from aula_voice.release import CONFIG, ONNX, WEIGHTS, load, release, sha256
from aula_voice.text import VOWEL_IDS

ROOT = Path(__file__).resolve().parents[1]


def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = Student(Config()).eval()
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": model.config.to_dict(), "step": 7, "model": model.state_dict()}, path)
    return model, path


def synthesize(model):
    torch.manual_seed(1)
    ids = torch.randint(16, 170, (1, 30))
    ids[0, 0] = ids[0, -1] = 0
    return model.synthesize(ids, torch.tensor([ids.shape[1]]), torch.tensor([0]))


def test_the_release_files_make_the_same_model_again(tmp_path):
    model, path = checkpoint(tmp_path)
    paths = release(path, tmp_path / "out", onnx=False)
    assert [p.name for p in paths] == [WEIGHTS, CONFIG]
    again = load(tmp_path / "out")
    for name, tensor in model.state_dict().items():
        assert torch.equal(again.state_dict()[name], tensor), name
    wave, samples, durations = synthesize(model)
    wave2, samples2, durations2 = synthesize(again)
    assert torch.equal(durations, durations2)
    assert torch.equal(samples, samples2)
    assert torch.equal(wave, wave2)
    config = json.loads((tmp_path / "out" / CONFIG).read_text())
    assert config["sample_rate"] == 24000 and config["hop"] == 300 and config["voices"] == ["bf_emma"]
    assert config["tokens"]["size"] == 178 and config["tokens"]["pad_id"] == 0
    assert config["tokens"]["vowel_ids"] == VOWEL_IDS
    assert config["source_checkpoint"] == {"sha256": sha256(path), "step": 7}
    assert config["weights"]["parameters"] == sum(p.numel() for p in model.parameters())


def test_two_exports_give_the_same_bytes(tmp_path):
    _, path = checkpoint(tmp_path)
    first = release(path, tmp_path / "a")
    second = release(path, tmp_path / "b")
    assert [p.name for p in first] == [WEIGHTS, CONFIG, ONNX]
    import onnx

    graph = onnx.load(str(first[-1]), load_external_data=False)
    assert [i.name for i in graph.graph.input] == ["input_ids", "voice", "speed"]
    assert [o.name for o in graph.graph.output] == ["audio", "durations"]
    for a, b in zip(first, second):
        assert a.read_bytes() == b.read_bytes(), a.name


def test_config_json_has_every_setting():
    """config.json writes every field of Config, also at its default, and reads back the same (#140).
    English omits the language, so an English release keeps its bytes. A Portuguese release writes it."""
    from dataclasses import fields

    from aula_voice.config import LANGUAGE_EN, LANGUAGE_PT, Config
    from aula_voice.release import release_config

    for config in (Config(), Config(head="convnext-src", source_phase="seeded", source_aperiodic=True,
                                    harmonic_limit=0.1042, head_fft=600)):
        written = release_config(config, {}, "x")["student_config"]
        names = {field.name for field in fields(Config)}
        names.remove("language")
        names.remove("parts")
        names.remove("g2p")
        names.remove("breath_noise")
        names.remove("eq")
        names.remove("high_levels")
        names.remove("pops")
        names.remove("lively")
        names.remove("reading_encoder")
        names.remove("text_states")
        names.remove("prosody")
        names.remove("durations")
        assert config.language == LANGUAGE_EN and "language" not in written and "parts" not in written
        # `context` of the removed context encoder: always false, because aula's engine checks it.
        assert written.pop("context") is False
        assert set(written) == names
        assert Config.from_dict(written) == config

    portuguese = Config(language=LANGUAGE_PT, speakers=("pf_dora",))
    written = release_config(portuguese, {}, "x")["student_config"]
    assert written["language"] == LANGUAGE_PT and written["speakers"] == ["pf_dora"]
    assert "parts" not in written
    assert Config.from_dict(written) == portuguese


def test_config_json_says_which_phonemes_the_voice_reads(tmp_path):
    """A voice of the set of our G2P writes `g2p`. For a checkpoint that does not say it, the caller does."""
    import pytest

    from aula_voice.pretrain import set_g2p

    assert (set_g2p({"text": {}}), set_g2p({"text": {"g2p": "a hash"}})) == ("misaki", "aula-en")
    config = Config()
    torch.save({"config": config.to_dict(), "model": Student(config).state_dict(), "step": 1}, tmp_path / "old.pt")
    release(tmp_path / "old.pt", tmp_path / "out", onnx=False, g2p="aula-en")
    assert json.loads((tmp_path / "out" / CONFIG).read_text())["student_config"]["g2p"] == "aula-en"
    with pytest.raises(ValueError, match="g2p"):
        Config(g2p="other")


def test_the_equalizer_is_only_a_setting_of_config_json(tmp_path):
    """A release with --eq has the same weights and the same graph, and its config.json has the values of the file."""
    _, path = checkpoint(tmp_path)
    eq = json.loads((ROOT / "scripts" / "george_voiced_eq.json").read_text())
    plain = release(path, tmp_path / "plain")
    equalized = release(path, tmp_path / "eq", eq=eq)
    for a, b in zip(plain, equalized):
        assert (a.read_bytes() == b.read_bytes()) is (a.name != CONFIG), a.name
    before, after = (json.loads(paths[1].read_text()) for paths in (plain, equalized))
    assert after["student_config"].pop("eq") == eq and after == before
    model = load(tmp_path / "eq")
    assert model.config.eq == eq and Config.from_dict(model.config.to_dict()) == model.config
    assert torch.equal(synthesize(model)[0], synthesize(load(tmp_path / "plain"))[0])


# The student_config of the release v0.2.10 (exports/v0.2.10/config.json): every setting of its day, also the
# settings of experiments that were removed later.
V0_2_10 = {
    "acoustic_layers": 5, "aperiodic_bias": -3.0, "aperiodic_cap": 0.0, "cep_anti": 16, "cep_causal": 80,
    "channels": 192, "dropout": 0.1, "duration_labels": "own-sound", "encoder_layers": 4, "energy_mean": -4.0,
    "energy_scale": 2.0, "f0_max": 600.0, "f0_min": 50.0, "feedforward": 640, "harmonic_gain_bias": -2.5,
    "harmonic_limit": 0.1042, "head": "convnext-src", "head_blocks": 8, "head_channels": 256, "head_fft": 600,
    "head_inner": 768, "head_kernel": 7, "heads": 4, "hop": 300, "kernel": 7, "max_frames": 6000,
    "max_tokens": 512, "n_fft": 1200, "n_mels": 80, "noise_cep": 32, "noise_hop": 75, "pitch_reference_hz": 200.0,
    "predictor_channels": 128, "prosody_layers": 2, "sample_rate": 24000, "source_aperiodic": True,
    "source_phase": "seeded", "speakers": ["bf_emma"], "src_features": "phase", "synth_hop": 150,
    "vocab_size": 178, "voiced_vowels": False,
}


def test_the_config_of_v0_2_10_loads(tmp_path):
    """A release folder of v0.2.10 makes its Student: the settings of removed experiments, at their old values,
    are dropped."""
    config = Config.from_dict(V0_2_10)
    assert (config.head, config.source_phase, config.source_aperiodic) == ("convnext-src", "seeded", True)
    assert (config.harmonic_limit, config.head_fft, config.duration_labels) == (0.1042, 600, "own-sound")
    model = Student(config).eval()
    out = tmp_path / "v0.2.10"
    out.mkdir()
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / WEIGHTS))
    (out / CONFIG).write_text(json.dumps({"format": "aula-voice-raw", "format_version": 1, "student_config": V0_2_10}))
    again = load(out)
    assert torch.equal(synthesize(model)[0], synthesize(again)[0])


def test_a_removed_experiment_does_not_load():
    """A removed setting at another value is a model that this code cannot make."""
    import pytest

    with pytest.raises(ValueError, match="synth_hop"):
        Config.from_dict({**V0_2_10, "synth_hop": 100})


def language_model(folder, table=128):
    """A small ELECTRA with random weights and its vocabulary, and a scale: (the folder, the file of the scale, the model)."""
    from transformers import ElectraConfig, ElectraModel

    pieces = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "##b", "."]
    theirs = ElectraModel(ElectraConfig(vocab_size=len(pieces), embedding_size=table)).eval()
    theirs.save_pretrained(folder)
    (folder / "vocab.txt").write_text("\n".join(pieces) + "\n")
    torch.save({"layers": [6, 12], "mean": torch.randn(512), "scale": torch.rand(512) + 0.5}, folder / "scale.pt")
    return folder, folder / "scale.pt", theirs


@pytest.mark.parametrize("table", (128, 256))   # ELECTRA-small, SELECTRA small
def test_a_voice_that_knows_the_words_has_its_language_model(tmp_path, table):
    """The release gives the states of the transformers library, and its graph says what PyTorch says."""
    import numpy as np
    import onnxruntime

    folder, scale, theirs = language_model(tmp_path / "electra", table)
    torch.manual_seed(0)
    model = Student(Config(head="convnext-src", source_phase="seeded", source_aperiodic=True, harmonic_limit=0.1042, head_fft=600,
                           prosody="flow", durations="flow", reading_encoder=True, text_states=512)).eval()
    torch.nn.init.normal_(model.text_states.weight, std=0.01)
    torch.save({"config": model.config.to_dict(), "step": 7, "model": model.state_dict()}, tmp_path / "voice.pt")
    with pytest.raises(ValueError, match="language model"):
        release(tmp_path / "voice.pt", tmp_path / "out")
    release(tmp_path / "voice.pt", tmp_path / "out", text_model=(folder, scale))
    twice = release(tmp_path / "voice.pt", tmp_path / "twice", onnx=False, text_model=(folder, scale))
    assert twice[0].read_bytes() == (tmp_path / "out" / WEIGHTS).read_bytes()
    again = load(tmp_path / "out")
    assert again.text_model.vocabulary.split("\n")[4:] == ["a", "##b", "."]
    ids = torch.tensor([[0, 43, 44, 16, 45, 4, 0]])
    pieces, piece_words, words = (torch.tensor([row]) for row in ([2, 4, 5, 4, 6, 3], [0, 1, 1, 2, 3, 0], [0, 1, 1, 0, 2, 3, 0]))
    with torch.inference_mode():
        hidden = theirs(pieces, output_hidden_states=True).hidden_states
        states = torch.cat((hidden[6], hidden[12]), -1)[0]
        s = torch.load(scale, weights_only=True)
        a, b, mark = ((states[rows].mean(0) - s["mean"]) / s["scale"] for rows in ([1, 2], [3], [4]))
        none = torch.zeros(512)
        known = again.text_model(pieces, piece_words, words)
        assert torch.allclose(known[0], torch.stack((none, a, a, none, b, mark, none)), atol=1e-4)
        _, _, durations = again.synthesize(ids, torch.tensor([7]), torch.tensor([0]), known=known)
    session = onnxruntime.InferenceSession(str(tmp_path / "out" / ONNX), providers=["CPUExecutionProvider"])
    given = {"input_ids": ids, "voice": torch.tensor([0]), "pieces": pieces, "piece_words": piece_words, "words": words}
    _, theirs_durations = session.run(None, {name: value.numpy() for name, value in given.items()} | {"speed": np.ones(1, np.float32)})
    assert (theirs_durations == durations.numpy()).all()
