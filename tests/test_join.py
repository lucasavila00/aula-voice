"""The sound part of one training in the voice of another (aula_voice.join), and its release files at both rates."""

import dataclasses
import json

import numpy as np
import onnxruntime
import pytest
import torch
from test_levels import CALL, IDS, VOICE, voice

from aula_voice import to_48k
from aula_voice.config import FLOW, Config
from aula_voice.join import main
from aula_voice.learn_reading import COPIES
from aula_voice.learn_symbol import HYPHEN
from aula_voice.pretrain import TEXT_PART
from aula_voice.release import CONFIG, load, release


@pytest.mark.parametrize("rate, pops", ((24000, False), (24000, True), (48000, True)))
def test_the_release_has_the_sound_part_of_one_and_the_reading_of_the_other(tmp_path, rate, pops):
    before = voice(dataclasses.replace(VOICE, high_levels=True, durations=FLOW, pops=pops))
    if pops:
        torch.nn.init.normal_(before.head.pop_out.weight, std=0.05)
    before.duration_flow.mean.fill_(2.0)
    torch.nn.init.normal_(before.duration_flow.out.weight, std=0.1)
    before.head.out.bias.data[:] = -3.0   # levels as in speech
    config, weights = (before.config, before.state_dict()) if rate == 24000 else to_48k.convert(before.config, before.state_dict())

    def other(names):   # as after a training of these parts
        return {k: v + 0.01 * torch.randn_like(v) if k.partition(".")[0] in names else v for k, v in weights.items()}

    sound, reading = other(("acoustic_stack", "head")), other(("prosody_flow", "duration_flow"))
    reading |= {f"{COPIES[part]}.{rest}": v for k, v in weights.items() for part, _, rest in [k.partition(".")] if part in COPIES}
    reading["tokens.weight"] = weights["tokens.weight"].clone()
    reading["tokens.weight"][HYPHEN] += 1
    both = dataclasses.replace(config, reading_encoder=True)
    reading = {k: v for k, v in reading.items() if not k.startswith("head.pop_out.")}   # a voice of before the pops
    paths = {name: tmp_path / f"{name}.pt" for name in ("sound", "voice", "out")}
    torch.save({"config": config.to_dict(), "model": sound, "step": 5}, paths["sound"])
    torch.save({"config": dataclasses.replace(both, pops=False).to_dict(), "model": reading, "step": 7}, paths["voice"])
    flags = [word for name, path in paths.items() for word in (f"--{name}", str(path))]
    main(flags)
    state = torch.load(paths["out"], weights_only=True)
    assert Config.from_dict(state["config"]) == both and set(state["model"]) == set(reading) | set(sound)
    assert all(torch.equal(v, (sound if k.startswith(("acoustic_stack.", "head.")) else reading)[k]) for k, v in state["model"].items())

    release(paths["out"], tmp_path / "release")
    settings = json.loads((tmp_path / "release" / CONFIG).read_text())
    assert (settings["sample_rate"], settings["hop"]) == (rate, rate // 80)
    wave, _, durations = load(tmp_path / "release").synthesize(*CALL)
    session = onnxruntime.InferenceSession(str(tmp_path / "release/model.onnx"), providers=["CPUExecutionProvider"])
    audio, frames = session.run(None, {"input_ids": np.array([IDS]), "voice": np.array([0]), "speed": np.ones(1, np.float32)})
    assert np.array_equal(frames, durations.numpy()) and audio.shape == wave.shape == (1, frames.sum() * rate // 80)
    assert np.square(audio - wave.numpy()).sum() < 1e-3 * np.square(wave.numpy()).sum()   # 30 dB

    trained = {k: v + 1 if k.partition(".")[0] in TEXT_PART else v for k, v in sound.items()}
    torch.save({"config": config.to_dict(), "model": trained, "step": 5}, paths["sound"])
    with pytest.raises(SystemExit, match="another"):
        main(flags)
    main([*flags, "--text-part"])
    model = torch.load(paths["out"], weights_only=True)["model"]
    assert all(torch.equal(model[k], (trained if k.partition(".")[0] in (*TEXT_PART, "acoustic_stack", "head") else reading)[k]) for k in model)

    sound["voices.weight"] = sound["voices.weight"] + 1
    torch.save({"config": config.to_dict(), "model": sound, "step": 5}, paths["sound"])
    with pytest.raises(SystemExit, match="another voices.weight"):
        main(flags)
