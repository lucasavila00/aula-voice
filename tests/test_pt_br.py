"""Portuguese is a setting (issue #165, step 2). English settings stay the English hash."""

import json
import sys
from pathlib import Path

import pytest
import torch

from aula_voice.config import LANGUAGE_EN, LANGUAGE_PT, Config
from aula_voice.data.build import settings
from aula_voice.data.pins import (
    KOKORO_FILES,
    KOKORO_PT_FILE,
    VOICE_PT,
    WHISPER_PT_REPO,
    WHISPER_PT_REVISION,
    WHISPER_REPO,
    WHISPER_REVISION,
)
from aula_voice.data.screen import NORMALIZATION, NORMALIZATION_PT
from aula_voice.train import refuse_other_language

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import training_texts  # noqa: E402
from training_texts import A_SECONDS, B_TOKENS_PER_SECOND, estimate_seconds, frozen_phonemes  # noqa: E402


def test_english_settings_keep_the_english_hash():
    made = settings(1.0, 15.0, 256)
    assert "language" not in made and "voice" not in made and "parts" not in made
    assert made["normalization"] == "fixed-2" == NORMALIZATION
    assert made["whisper"] == {"repo": "openai/whisper-small.en", "revision": WHISPER_REVISION}
    assert made["whisper"]["repo"] == WHISPER_REPO
    assert list(made["kokoro"]["files"]) == ["model.onnx", "tokenizer.json", "bf_emma.bin"]
    assert made["kokoro"]["files"] == {name: sha for name, (_, sha) in KOKORO_FILES.items()}
    assert "pf_dora.bin" not in made["kokoro"]["files"]
    assert settings(1.0, 15.0, 256, "pyin", 0, LANGUAGE_EN, "bf_emma") == made


def test_portuguese_settings_name_the_language_and_the_voice():
    made = settings(1.0, 15.0, 256, language=LANGUAGE_PT)
    assert made["language"] == "pt-BR" and made["voice"] == VOICE_PT == "pf_dora"
    assert made["normalization"] == NORMALIZATION_PT == "fixed-pt-2"
    assert list(made["kokoro"]["files"]) == ["model.onnx", "tokenizer.json", "pf_dora.bin"]
    assert made["kokoro"]["files"]["pf_dora.bin"] == KOKORO_PT_FILE[1]
    assert made["kokoro"]["files"]["model.onnx"] == KOKORO_FILES["model.onnx"][1]
    assert "bf_emma.bin" not in made["kokoro"]["files"]
    assert made["whisper"] == {"repo": WHISPER_PT_REPO, "revision": WHISPER_PT_REVISION}
    assert WHISPER_PT_REPO == "openai/whisper-small"


def test_english_config_omits_the_language():
    assert "language" not in Config().to_dict()
    assert "parts" not in Config().to_dict()
    assert Config.from_dict(Config().to_dict()) == Config()
    portuguese = Config(language=LANGUAGE_PT, speakers=(VOICE_PT,))
    assert portuguese.to_dict()["language"] == LANGUAGE_PT
    assert portuguese.to_dict()["speakers"] == (VOICE_PT,)
    assert Config.from_dict(portuguese.to_dict()) == portuguese
    # An old checkpoint has no language key.
    old = Config().to_dict()
    assert Config.from_dict(old).language == LANGUAGE_EN


def test_init_from_refuses_another_language(tmp_path):
    """The check train runs before it loads the weights. No training step."""
    english = tmp_path / "english"
    english.mkdir()
    (english / "manifest.json").write_text(json.dumps({"settings": {"audio": {}}}))
    portuguese = {"config": {"language": LANGUAGE_PT, "speakers": [VOICE_PT]}, "model": {}}
    with pytest.raises(ValueError, match="same language"):
        refuse_other_language(english, portuguese)
    # A missing language on both sides is English, and the fine-tune of one language is allowed.
    refuse_other_language(english, {"config": Config().to_dict(), "model": {}})
    refuse_other_language(tmp_path / "no-manifest", {"config": {}})
    folder = tmp_path / "pt"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({"settings": {"language": LANGUAGE_PT, "voice": VOICE_PT}}))
    refuse_other_language(folder, portuguese)


def test_train_refuses_init_from_across_languages(tmp_path):
    from test_train import arguments, fake_data

    from aula_voice.train import Trainer

    data = fake_data(tmp_path / "data")
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["settings"]["language"] = LANGUAGE_PT
    manifest["settings"]["voice"] = VOICE_PT
    (data / "manifest.json").write_text(json.dumps(manifest))
    checkpoint = tmp_path / "english.pt"
    torch.save({"config": Config().to_dict(), "model": {}, "step": 1}, checkpoint)
    with pytest.raises(ValueError, match="same language"):
        Trainer(arguments(data, tmp_path / "run", "--init-from", str(checkpoint)), log=lambda _: None)


def test_english_phonemes_stay_and_portuguese_phonemes_differ():
    from aula_voice.text import VOCAB, tokenize

    assert frozen_phonemes("Hello.") == "həlˈəʊ."
    assert frozen_phonemes("coração") == "kəɹˈasaʊ"
    portuguese = frozen_phonemes("coração", "pt-br")
    assert portuguese == "kˌoɾasˈɐ̃ʊ̃"
    assert portuguese != "kəɹˈasaʊ"
    assert all(symbol in VOCAB for symbol in portuguese)
    assert frozen_phonemes("coração", "pt-BR") == portuguese
    count = len(tokenize(portuguese))
    assert estimate_seconds(count) == A_SECONDS + count / B_TOKENS_PER_SECOND


def test_portuguese_list_shares_and_sources():
    assert round(sum(training_texts.PT_SHARES.values()), 10) == 1
    for path in (training_texts.PT_PROSE, training_texts.PT_HEADINGS, training_texts.PT_EXAMPLES):
        assert path.is_file()
    assert training_texts.CV_PT_COMMIT == "5a4c810093f785121d45fe2f6c6b034042a1b1b4"


def test_the_portuguese_normalizer_keeps_the_fixed_rules():
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    from aula_voice.data.screen import Normalizer, spell_pt_numbers

    normalizer = Normalizer(BasicTextNormalizer(), version=NORMALIZATION_PT, spell=spell_pt_numbers)
    assert normalizer.version == "fixed-pt-2"
    assert Normalizer.version == "fixed-2"
    # Brackets, spelled letters and a file dot. The basic normalizer is the raw step.
    assert normalizer.compare("O arquivo (o pequeno) carrega.", "O arquivo, o pequeno, carrega.")["errors"] == 0
    assert normalizer.compare("Abra index.ts agora.", "Abra index dot t s agora.")["errors"] == 0
    assert normalizer.compare("Rode aula check.", "Rode Aller check.")["errors"] == 0


def test_portuguese_numbers_are_words_on_both_sides():
    from aula_voice.data.screen import pt_cardinal, spell_pt_numbers

    assert [pt_cardinal(n) for n in (0, 16, 21, 100, 101, 230, 1000, 1050, 2000, 2026, 1000000)] == [
        "zero", "dezesseis", "vinte e um", "cem", "cento e um", "duzentos e trinta", "mil", "mil e cinquenta",
        "dois mil", "dois mil e vinte e seis", "um milhão",
    ]
    assert spell_pt_numbers("R$ 200 mil") == "duzentos mil reais"
    assert spell_pt_numbers("60%") == "sessenta por cento"
    assert spell_pt_numbers("24 kHz e 60Hz") == "vinte e quatro quilohertz e sessenta hertz"
    assert spell_pt_numbers("1,5") == "um vírgula cinco"


def test_portuguese_refusals_from_the_data_build_now_pass():
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    from aula_voice.data.screen import Normalizer, spell_pt_numbers

    normalizer = Normalizer(BasicTextNormalizer(), version=NORMALIZATION_PT, spell=spell_pt_numbers)
    pairs = [
        ("Num ano 2026, 60Hz e 144 Hz.", "Num ano dois mil e vinte e seis, sessenta hertz e cento e quarenta e quatro hertz."),
        ("Uma vila tem mil casas. Reconstruir custa duzentos mil reais.", "Uma vila tem mil casas. Reconstruir custa R$ 200 mil."),
        ("O mesmo com sessenta por cento dos eleitores.", "O mesmo com 60% dos eleitores."),
    ]
    for text, heard in pairs:
        assert normalizer.compare(text, heard)["errors"] == 0, text


def test_the_report_names_the_normalizer_of_the_language():
    from aula_voice.evaluate.__main__ import report

    base = {
        "date": "t",
        "commit": "c",
        "testset": {"cues": 1, "all_cues": 1, "aula_commit": "abc"},
        "whisper": "openai/whisper-small.en@abc",
        "normalization": "fixed-2",
        "systems": {},
    }
    english = report(base)
    assert "Whisper's English normalizer" in english
    assert "basic normalizer" not in english
    assert "aula's `projects/`" in english
    portuguese = report({
        **base,
        "language": LANGUAGE_PT,
        "normalization": "fixed-pt-2",
        "whisper": f"{WHISPER_PT_REPO}@{WHISPER_PT_REVISION}",
    })
    assert "basic normalizer" in portuguese and "fixed-pt-2" in portuguese
    assert "Whisper's English normalizer" not in portuguese


def test_the_portuguese_test_set_is_validation_plus_the_probes(tmp_path):
    from test_train import fake_data

    from aula_voice.evaluate.cues import load_cues, portuguese_cues, write_cues

    root = fake_data(tmp_path / "set", clips=4)
    cues = portuguese_cues(root)
    assert len(cues) == 10
    assert cues[0]["text"] == "Fake clip 0."
    assert cues[0]["id"] == "validation/fake-0"
    assert {key for key in cues[0]} >= {"id", "project", "chapter", "cue", "text"}
    assert [c["id"] for c in cues[1:]] == [f"probe/p{n}" for n in range(9)]
    path = tmp_path / "testset.jsonl"
    write_cues(cues, path)
    assert load_cues(path) == cues
