"""Spanish is a list setting (issue #173): the Spanish shares, phonemes and templates. English stays."""

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import short_texts  # noqa: E402
import training_texts  # noqa: E402
from text_templates import templates, templates_es  # noqa: E402
from training_texts import frozen_phonemes  # noqa: E402


def test_spanish_list_shares_and_sources():
    assert training_texts.ES_SHARES == {
        "aula-style": 0.50,
        "common-voice": 0.30,
        "aula-examples-style": 0.19,
        "template": 0.01,
    }
    assert round(sum(training_texts.ES_SHARES.values()), 10) == 1
    for path in (training_texts.ES_PROSE, training_texts.ES_HEADINGS, training_texts.ES_EXAMPLES):
        assert path.is_file()
        assert path.parent.name == "es-419"
    assert short_texts.ES_TECH.is_file()
    assert short_texts.ES_TECH.parent.name == "es-419"
    assert short_texts.ES_PROSE.parent.name == "es-419"


def test_common_voice_spanish_pin():
    assert re.fullmatch(r"[0-9a-f]{40}", training_texts.CV_ES_COMMIT)
    assert re.fullmatch(r"[0-9a-f]{64}", training_texts.CV_ES_SHA256)
    assert training_texts.CV_ES_COMMIT in training_texts.CV_ES_URL
    assert training_texts.CV_ES_URL.endswith("/server/data/es/sentence-collector.txt")
    assert training_texts.CV_ES_GOOD.match("¿Dónde está la estación?")
    assert training_texts.CV_ES_GOOD.match("¡Qué gran día hoy, amigo!")


def test_common_voice_17_spanish_pin():
    assert training_texts.CV17_ES_REPO == "fsicoli/common_voice_17_0"
    assert re.fullmatch(r"[0-9a-f]{40}", training_texts.CV17_ES_REVISION)
    assert re.fullmatch(r"[0-9a-f]{64}", training_texts.CV17_ES_SHA256)
    assert training_texts.CV17_ES_REVISION in training_texts.CV17_ES_URL
    assert training_texts.CV17_ES_URL.endswith("/transcript/es/validated_sentences.tsv")


def test_clean_cv17_joins_spaced_punctuation():
    assert training_texts.clean_cv17("Hola , ¿ cómo estás ? .") == "Hola, ¿cómo estás?."
    assert training_texts.clean_cv17('"Hola , amigo ."') == "Hola, amigo."
    assert training_texts.clean_cv17("  Uno   dos , tres . ") == "Uno dos, tres."


def test_english_phonemes_stay_and_spanish_phonemes_differ():
    from aula_voice.text import VOCAB

    assert frozen_phonemes("Hello.") == "həlˈəʊ."
    assert frozen_phonemes("cielo", "es-419") == "sjˈelo"
    assert frozen_phonemes("zapato", "es-419") == "sapˈato"
    assert frozen_phonemes("lluvia", "es-419") == "ʝˈuβja"
    for word in ("cielo", "zapato", "lluvia"):
        phonemes = frozen_phonemes(word, "es-419")
        assert phonemes != frozen_phonemes(word)
        assert all(symbol in VOCAB for symbol in phonemes)


def test_spanish_voice_names():
    assert training_texts.espeak_voice("es-419") == "es-419"
    with pytest.raises(ValueError, match="unknown language"):
        training_texts.espeak_voice("es")
    assert training_texts.espeak_voice(None) == "en-gb"
    assert training_texts.espeak_voice("en") == "en-gb"
    assert training_texts.espeak_voice("pt-BR") == "pt-br"


def test_extra_selection_excludes_main_texts_and_stops_at_budget():
    clips = [
        "El río baja tranquilo entre las piedras del valle verde.",
        "La casa grande tiene una puerta azul y dos ventanas.",
        "El tren llega temprano a la estación central de la ciudad.",
        "Los pájaros cantan sobre los tejados al amanecer claro.",
    ]
    # The first clip is in the main list, in lower case and without the final period.
    main = ["el río baja tranquilo entre las piedras del valle verde"]
    budget = training_texts.seconds(clips[1], "es-419") + training_texts.seconds(clips[2], "es-419")
    texts, total = training_texts.take_extra(clips, main, budget)
    assert texts == clips[1:3]
    assert abs(total - budget) < 1e-9


def test_english_templates_stay_the_same():
    assert templates(random.Random(5), count=3)[0] == "Run Ubuntu in the folder models, then open render dot onnx."


def test_spanish_templates_are_the_same_for_a_seed():
    first = templates_es(random.Random(5), count=50)
    assert first == templates_es(random.Random(5), count=50)
    assert len(set(first)) == 50
    assert all(text.strip() for text in first)
    assert first != templates(random.Random(5), count=50)
    joined = " ".join(first)
    assert any(marker in joined for marker in ("US$", " por ciento", "¿"))
    # Spanish number and date formats in the templates.
    assert re.search(r"\d,\d", joined) or re.search(r"\d\.\d{3}", joined)


def test_spanish_short_text_words():
    assert short_texts.ES_WORD.match("árbol")
    assert short_texts.ES_WORD.match("Árbol")
    assert short_texts.ES_WORD.match("niño")
    assert short_texts.ES_WORD.match("pingüino")
    assert "de" in short_texts.ES_SMALL
    assert "la" in short_texts.ES_SMALL
    assert "cada" in short_texts.ES_SMALL
    assert "todo" in short_texts.ES_SMALL
    assert "otro" in short_texts.ES_SMALL
    assert "árbol" not in short_texts.ES_SMALL
