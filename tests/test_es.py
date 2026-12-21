"""Spanish is a setting (issue #172, step 2). English settings stay the English hash."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from aula_voice.config import LANGUAGE_EN, LANGUAGE_ES, LANGUAGE_PT, Config
from aula_voice.data.build import settings
from aula_voice.data.pins import (
    KOKORO_ES_FILE,
    KOKORO_FILES,
    VOICE_ES,
    VOICE_PT,
    WHISPER_ES_REPO,
    WHISPER_ES_REVISION,
    WHISPER_LANGUAGE_ES,
    WHISPER_PT_REVISION,
    WHISPER_REPO,
    WHISPER_REVISION,
    default_voice,
    kokoro_file_table,
)
from aula_voice.data.screen import NORMALIZATION, NORMALIZATION_ES, NORMALIZATION_PT
from aula_voice.train import refuse_other_language

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

ROOT = Path(__file__).resolve().parent.parent


def test_english_settings_keep_the_english_hash():
    made = settings(1.0, 15.0, 256)
    assert "language" not in made and "voice" not in made and "parts" not in made
    assert made["normalization"] == "fixed-2" == NORMALIZATION
    assert made["whisper"] == {"repo": "openai/whisper-small.en", "revision": WHISPER_REVISION}
    assert made["whisper"]["repo"] == WHISPER_REPO
    assert list(made["kokoro"]["files"]) == ["model.onnx", "tokenizer.json", "bf_emma.bin"]
    assert made["kokoro"]["files"] == {name: sha for name, (_, sha) in KOKORO_FILES.items()}
    assert "pf_dora.bin" not in made["kokoro"]["files"] and "ef_dora.bin" not in made["kokoro"]["files"]
    assert settings(1.0, 15.0, 256, "pyin", 0, LANGUAGE_EN, "bf_emma") == made


def test_spanish_settings_name_the_language_and_the_voice(monkeypatch):
    monkeypatch.delenv("AULA_CLI", raising=False)
    made = settings(1.0, 15.0, 256, language=LANGUAGE_ES)
    assert made["language"] == "es-419" and made["voice"] == VOICE_ES == "ef_dora"
    assert made["normalization"] == NORMALIZATION_ES == "fixed-es-1"
    assert NORMALIZATION == "fixed-2" and NORMALIZATION_PT == "fixed-pt-2"
    assert list(made["kokoro"]["files"]) == ["model.onnx", "tokenizer.json", "ef_dora.bin"]
    assert made["kokoro"]["files"]["ef_dora.bin"] == (
        "f66ec66bd295acb18372e37008533a9a3228483ccd294e7538d5d9294ac9a532"
    )
    assert made["kokoro"]["files"]["ef_dora.bin"] == KOKORO_ES_FILE[1]
    assert made["kokoro"]["files"]["model.onnx"] == KOKORO_FILES["model.onnx"][1]
    assert "bf_emma.bin" not in made["kokoro"]["files"] and "pf_dora.bin" not in made["kokoro"]["files"]
    assert made["whisper"] == {"repo": WHISPER_ES_REPO, "revision": WHISPER_ES_REVISION}
    assert WHISPER_ES_REPO == "openai/whisper-small"
    # The Portuguese pinned revision, not the name main.
    assert WHISPER_ES_REVISION == WHISPER_PT_REVISION == "973afd24965f72e36ca33b3055d56a652f456b4d"
    assert WHISPER_LANGUAGE_ES == "es"
    assert "aula_tokens" not in made["text"]


def test_spanish_settings_record_the_local_aula_revision(monkeypatch):
    # A data build sets AULA_CLI to a checkout; its git revision joins the shard settings. A file
    # of this checkout stands for it: the walk up finds this repository.
    monkeypatch.setenv("AULA_CLI", str(ROOT / "package.json"))
    expected = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    made = settings(1.0, 15.0, 256, language=LANGUAGE_ES)
    assert made["text"]["aula_tokens"] == expected
    assert made["text"]["aula"] == settings(1.0, 15.0, 256)["text"]["aula"]


def test_the_spanish_kokoro_table_and_the_default_voices():
    assert KOKORO_ES_FILE == (
        "voices/ef_dora.bin",
        "f66ec66bd295acb18372e37008533a9a3228483ccd294e7538d5d9294ac9a532",
    )
    table = kokoro_file_table(VOICE_ES)
    assert list(table) == ["model.onnx", "tokenizer.json", "ef_dora.bin"]
    assert table["ef_dora.bin"] == KOKORO_ES_FILE
    assert table["model.onnx"] == KOKORO_FILES["model.onnx"]
    assert default_voice(LANGUAGE_ES) == VOICE_ES
    assert default_voice(LANGUAGE_PT) == VOICE_PT
    assert default_voice(LANGUAGE_EN) == "bf_emma"
    assert default_voice(None) == "bf_emma"
    with pytest.raises(ValueError, match="unknown Kokoro voice"):
        kokoro_file_table("ef_nope")


def test_english_config_omits_the_language_and_spanish_writes_es_419():
    assert "language" not in Config().to_dict()
    assert Config.from_dict(Config().to_dict()) == Config()
    spanish = Config(language=LANGUAGE_ES, speakers=(VOICE_ES,))
    assert spanish.to_dict()["language"] == "es-419"
    assert spanish.to_dict()["speakers"] == (VOICE_ES,)
    assert Config.from_dict(spanish.to_dict()) == spanish
    # An old checkpoint has no language key.
    assert Config.from_dict(Config().to_dict()).language == LANGUAGE_EN
    # The language is always es-419: never "es" and never "es-ES".
    with pytest.raises(ValueError, match="language must be"):
        Config(language="es")
    with pytest.raises(ValueError, match="language must be"):
        Config(language="es-ES")


def _manifest(tmp_path, name, language=None, voice=None):
    folder = tmp_path / name
    folder.mkdir()
    settings_in = {"audio": {}}
    if language:
        settings_in["language"] = language
    if voice:
        settings_in["voice"] = voice
    (folder / "manifest.json").write_text(json.dumps({"settings": settings_in}))
    return folder


def test_init_from_refuses_another_language(tmp_path):
    """The check train runs before it loads the weights. No training step."""
    english = _manifest(tmp_path, "english")
    spanish = _manifest(tmp_path, "spanish", LANGUAGE_ES, VOICE_ES)
    portuguese = _manifest(tmp_path, "portuguese", LANGUAGE_PT, VOICE_PT)
    spanish_ckpt = {"config": {"language": LANGUAGE_ES, "speakers": [VOICE_ES]}, "model": {}}
    with pytest.raises(ValueError, match="same language"):
        refuse_other_language(english, spanish_ckpt)
    with pytest.raises(ValueError, match="same language"):
        refuse_other_language(spanish, {"config": Config().to_dict(), "model": {}})
    with pytest.raises(ValueError, match="same language"):
        refuse_other_language(spanish, {"config": {"language": LANGUAGE_PT}, "model": {}})
    with pytest.raises(ValueError, match="same language"):
        refuse_other_language(portuguese, spanish_ckpt)
    # The same language is the fine-tune, and it is allowed.
    refuse_other_language(spanish, spanish_ckpt)
    refuse_other_language(english, {"config": Config().to_dict(), "model": {}})
    refuse_other_language(tmp_path / "no-manifest", {"config": {}})


def test_train_refuses_init_from_across_languages(tmp_path):
    from test_train import arguments, fake_data

    from aula_voice.train import Trainer

    data = fake_data(tmp_path / "data")
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["settings"]["language"] = LANGUAGE_ES
    manifest["settings"]["voice"] = VOICE_ES
    (data / "manifest.json").write_text(json.dumps(manifest))
    checkpoint = tmp_path / "english.pt"
    torch.save({"config": Config().to_dict(), "model": {}, "step": 1}, checkpoint)
    with pytest.raises(ValueError, match="same language"):
        Trainer(arguments(data, tmp_path / "run", "--init-from", str(checkpoint)), log=lambda _: None)


def test_spanish_token_batches_send_es_419_to_the_local_cli(monkeypatch, tmp_path):
    from test_aula_text import _capture_tokens

    from aula_voice import aula_text

    script = tmp_path / "cli.ts"
    script.write_text("// local\n")
    monkeypatch.setenv("AULA_CLI", str(script))
    commands = _capture_tokens(monkeypatch)
    aula_text.token_batches(["Hola."])
    aula_text.token_batches(["Hola."], language="es-419")
    assert commands == [
        ["aula", "tokens", "--language", "en"],
        ["node", str(script), "tokens", "--language", "es-419"],
    ]


def test_spanish_token_batches_need_a_local_cli(monkeypatch):
    from aula_voice import aula_text

    monkeypatch.delenv("AULA_CLI", raising=False)
    with pytest.raises(RuntimeError, match="--language es-419"):
        aula_text.token_batches(["Hola."], language="es-419")


@pytest.mark.skipif(not os.environ.get("AULA_CLI"), reason="AULA_CLI is not set: no local aula")
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_spanish_words_match_the_pinned_aula():
    from aula_voice import aula_text

    got = aula_text.token_batches(["cielo", "zapato", "lluvia"], language="es-419")
    assert [b[0]["phonemes"] for b in got] == ["sjˈelo", "sapˈato", "ʝˈuβja"]


def test_the_spanish_probes_cover_the_sounds_and_their_tokens_are_on_file():
    from aula_voice.text import VOCAB, tokenize

    probes = json.loads((ROOT / "listen" / "probes-es.json").read_text(encoding="utf-8"))
    assert len(probes) == 9
    text = " ".join(p["text"] for p in probes)
    lowered = text.lower()
    for marker in ("¿", "¡", "ñ", "ll", "rr", "zapato", "cielo", "cerca", "zona"):
        assert marker in lowered, marker
    assert "cielo" in lowered and "ciudad" in lowered  # c before e and i
    saved = json.loads((ROOT / "listen" / "probe-tokens-es.json").read_text(encoding="utf-8"))
    assert saved["language"] == "es-419"
    assert [p["id"] for p in saved["probes"]] == [p["id"] for p in probes]
    assert [p["text"] for p in saved["probes"]] == [p["text"] for p in probes]
    for probe in saved["probes"]:
        for batch in probe["batches"]:
            assert all(symbol in VOCAB for symbol in batch["phonemes"])
            assert batch["ids"] == tokenize(batch["phonemes"])


@pytest.mark.skipif(not os.environ.get("AULA_CLI"), reason="AULA_CLI is not set: no local aula")
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_spanish_probes_match_the_local_aula():
    from aula_voice import aula_text

    saved = json.loads((ROOT / "listen" / "probe-tokens-es.json").read_text(encoding="utf-8"))
    probes = saved["probes"]
    assert len(probes) == 9
    got = aula_text.token_batches([p["text"] for p in probes], language="es-419")
    assert got == [p["batches"] for p in probes]


def test_the_spanish_normalizer_keeps_the_fixed_rules():
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    from aula_voice.data.screen import Normalizer, spell_es_numbers

    normalizer = Normalizer(BasicTextNormalizer(), version=NORMALIZATION_ES, spell=spell_es_numbers)
    assert normalizer.version == "fixed-es-1"
    assert Normalizer.version == "fixed-2"
    # Brackets, spelled letters and a file dot. The basic normalizer is the raw step.
    assert normalizer.compare("Abre el archivo (el pequeño) ahora.", "Abre el archivo, el pequeño, ahora.")["errors"] == 0
    assert normalizer.compare("Abre index.ts ahora.", "Abre index dot t s ahora.")["errors"] == 0
    assert normalizer.compare("Ejecuta aula check.", "Ejecuta Aller check.")["errors"] == 0


def test_spanish_numbers_are_words_on_both_sides():
    from aula_voice.data.screen import es_cardinal, spell_es_numbers

    assert [es_cardinal(n) for n in (0, 16, 21, 22, 26, 100, 101, 230, 1000, 1050, 2000, 2026, 1000000)] == [
        "cero", "dieciséis", "veintiuno", "veintidós", "veintiséis", "cien", "ciento uno",
        "doscientos treinta", "mil", "mil cincuenta", "dos mil", "dos mil veintiséis", "un millón",
    ]
    assert spell_es_numbers("US$ 200 mil") == "doscientos mil de dólares"
    assert spell_es_numbers("$ 200 mil") == "doscientos mil de pesos"
    assert spell_es_numbers("US$ 1") == "uno dólar"
    assert spell_es_numbers("$ 1") == "uno peso"
    assert spell_es_numbers("$ 3,5 millones") == "tres coma cinco millones de pesos"
    assert spell_es_numbers("60%") == "sesenta por ciento"
    assert spell_es_numbers("24 kHz y 60Hz") == "veinticuatro kilohercios y sesenta hercios"
    assert spell_es_numbers("1 kHz") == "uno kilohercio"
    assert spell_es_numbers("200 kcal") == "doscientos kilocalorías"
    assert spell_es_numbers("1,5") == "uno coma cinco"
    assert spell_es_numbers("12.500") == "doce mil quinientos"
    assert spell_es_numbers("1.102,50") == "mil ciento dos coma cincuenta"


def test_spanish_refusals_from_the_data_build_now_pass():
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    from aula_voice.data.screen import Normalizer, spell_es_numbers

    normalizer = Normalizer(BasicTextNormalizer(), version=NORMALIZATION_ES, spell=spell_es_numbers)
    pairs = [
        ("En 2026, 24 kHz y 60 Hz.", "En dos mil veintiséis, veinticuatro kilohercios y sesenta hercios."),
        ("Pon 1.102,50 euros al 5 por ciento.", "Pon mil ciento dos coma cincuenta euros al cinco por ciento."),
        ("El precio es US$ 200 mil.", "El precio es doscientos mil de dólares."),
        ("El precio es US$20.", "El precio es veinte dólares."),
        ("Cuesta $ 3,5 millones.", "Cuesta tres coma cinco millones de pesos."),
        ("¿Dónde está la estación?", "Dónde está la estación?"),
        ("¡Qué gran día, amigo!", "Qué gran día, amigo!"),
        ("Tiene 200 kcal y 1 kilohercio.", "Tiene doscientos kilocalorías y uno kilohercio."),
    ]
    for text, heard in pairs:
        assert normalizer.compare(text, heard)["errors"] == 0, text


def test_the_whisper_generate_options_name_spanish():
    from aula_voice.data.screen import Whisper

    whisper = Whisper.__new__(Whisper)
    whisper.portuguese, whisper.spanish = False, True
    assert whisper.generate_options() == {"language": "es", "task": "transcribe"}
    whisper.portuguese, whisper.spanish = True, False
    assert whisper.generate_options() == {"language": "pt", "task": "transcribe"}
    whisper.portuguese, whisper.spanish = False, False
    assert whisper.generate_options() == {}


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
    spanish = report({
        **base,
        "language": LANGUAGE_ES,
        "normalization": "fixed-es-1",
        "whisper": f"{WHISPER_ES_REPO}@{WHISPER_ES_REVISION}",
    })
    assert "basic normalizer" in spanish and "fixed-es-1" in spanish
    assert "Whisper's English normalizer" not in spanish
    assert "the 9 probes" in spanish


def test_the_spanish_test_set_is_validation_plus_the_probes(tmp_path):
    from test_train import fake_data

    from aula_voice.evaluate.cues import load_cues, spanish_cues, write_cues

    root = fake_data(tmp_path / "set", clips=4)
    cues = spanish_cues(root)
    assert len(cues) == 10
    assert cues[0]["text"] == "Fake clip 0."
    assert cues[0]["id"] == "validation/fake-0"
    assert {key for key in cues[0]} >= {"id", "project", "chapter", "cue", "text"}
    assert [c["id"] for c in cues[1:]] == [f"probe/p{n}" for n in range(9)]
    probes = json.loads((ROOT / "listen" / "probes-es.json").read_text(encoding="utf-8"))
    assert cues[1]["text"] == probes[0]["text"]
    path = tmp_path / "testset.jsonl"
    write_cues(cues, path)
    assert load_cues(path) == cues


def test_es_teacher_uses_only_es_419():
    text = (ROOT / "scripts" / "es_teacher.py").read_text(encoding="utf-8")
    assert '"es-419"' in text
    assert '"es"' not in text and "'es'" not in text
    assert "es-ES" not in text
