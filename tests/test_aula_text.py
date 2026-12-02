"""aula's own text code (`aula tokens`) gives the token ids of the data pipeline."""

import pytest

from aula_voice import aula_text
from aula_voice.text import VOCAB, phonemize, tokenize


@pytest.mark.network
def test_aula_tokens_at_the_pin(tmp_path):
    aula = aula_text.checkout(tmp_path)
    texts = ["In 2023, it covered $250,000 per depositor!", "It stops, and, sir, it waits.", ""]
    batches = aula_text.token_batches(texts, aula)
    assert [len(b) for b in batches] == [1, 1, 0]
    first, second = batches[0][0], batches[1][0]
    assert first["phonemes"] == phonemize(texts[0])
    assert first["ids"] == tokenize(first["phonemes"])
    # aula's eSpeak NG (WebAssembly) stresses a short word before a mark; the Python port does not.
    assert second["phonemes"] == "ɪt stˈɒps, ˈand, sˈɜː, ɪt wˈeɪts."
    assert phonemize(texts[1]) == "ɪt stˈɒps, and, sˌɜː, ɪt wˈeɪts."
    assert all(i in VOCAB.values() for i in second["ids"])
    # A long text is more than one Kokoro run.
    assert len(aula_text.token_batches(["One more sentence here. " * 60], aula)[0]) > 1
