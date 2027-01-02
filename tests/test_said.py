"""What the teacher reads (aula_voice.data.said), and the Spanish labels of the aligner."""

import sys
from pathlib import Path

import numpy as np
import pytest

from aula_voice.data import sound_times
from aula_voice.data.said import clean, with_s
from aula_voice.text import tokenize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from text_patterns_es import patterns, tag  # noqa: E402


@pytest.mark.parametrize("text, spelled", [
    ("La cerveza de Cecilia.", "La servesa de Sesilia."),
    ("Una escena, una acción.", "Una esena, una acsión."),
    ("Feliz, capaz, diez y lápiz.", "Felís, capás, dies y lápis."),  # the stress stays
    ("La pizza y el CI.", "La pizza y el CI."),
])
def test_the_teacher_reads_the_sounds_of_latin_america(text, spelled):
    assert with_s(text) == spelled


def test_an_opening_mark_has_no_space():
    assert clean("¿ no? ¡ ya!") == "¿no? ¡ya!"


def test_the_labels_of_one_spanish_sound_are_one_label():
    vocab = {s: n for n, s in enumerate(["<pad>", *{x for a, b in sound_times.ONE_SOUND["es"].items() for x in (a, *b)}])}
    log_probs = np.full((8, len(vocab)), -9.0)
    for frame, label in enumerate(["ð", "<pad>", "æ", "<pad>", "θ", "<pad>", "ɔ", "<pad>"]):
        log_probs[frame, vocab[label]] = -0.1
    ids = [0, *tokenize("daso"), 0]
    _, labels = sound_times.sounds(ids, vocab, "es")
    assert sound_times.greedy_distance(sound_times.one_sound(log_probs, vocab, "es"), labels) == 0
    assert sound_times.greedy_distance(log_probs, labels) == 1


@pytest.mark.parametrize("text, pattern", [
    ("El puente nunca se terminó, claro.", "tag at the end"),
    ("El puente nunca se terminó, ¿sabes?", "tag question"),
    ("Cierra la ventana, por favor.", "name, title or please at the end"),
    ("La respuesta, por supuesto, depende del clima.", "aside"),
    ('"Vete a casa", dijo ella, "antes de que llueva".', "quote, speaker in the middle"),
    ('"Vete a casa", dijo ella.', "quote, speaker at the end"),
    ("¿Está abierto el puente grande?", "yes/no question"),
    ("¿Dónde termina el camino?", "wh- question"),
    ("Trae agua, pan, una manta y la linterna.", "list of 3 to 5"),
    ("No es el precio, sino el tiempo.", "contrast"),
])
def test_spanish_patterns(text, pattern):
    assert pattern in patterns(text)


def test_a_plain_sentence_has_no_pattern():
    assert patterns("El camino sigue el río hasta el molino viejo.") == set() and tag("Creo que sí.") is None


def test_the_labels_of_a_set_say_if_they_end_a_hiss_where_it_is_heard():
    assert [sound_times.has_hiss_end({"settings": {"durations": sound_times.settings("en", hiss_end)}}) for hiss_end in (True, False)] == [True, False]


def test_a_sound_starts_where_the_hiss_before_it_ends():
    """The aligner puts the vowel 60 ms late (rule 7 of sound_times.py)."""
    rate, rng = 24000, np.random.default_rng(1)
    at = np.arange(rate) / rate
    wave = np.where((at > 0.2) & (at < 0.8), 0.3 * np.sin(2 * np.pi * 200 * at), 0)
    hiss = (at > 0.4) & (at < 0.5)
    noise = np.diff(rng.normal(size=rate + 1)) * 0.1   # most of it is high
    wave = np.where(hiss, noise, wave).astype(np.float32)
    ids = [0, *tokenize("asa"), 0]
    log_rms = np.log(np.sqrt(np.square(wave.reshape(80, 300)).mean(1)) + 1e-5)
    spans = [(10, 19), (20, 24), (28, 39)]   # of 20 ms: "a" from 0.56 s
    late = sound_times.durations(ids, spans, [1, 2, 3], log_rms, sound_times.hiss_db(wave, 80))
    right = sound_times.durations(ids, spans, [1, 2, 3], log_rms, sound_times.hiss_db(wave, 80), sound_times.envelopes(wave, rate, sound_times.HISS_MS, sound_times.HISS_HZ))
    assert late[:3].sum() == 45 and right[:3].sum() == 40 and right[:2].sum() == 32
