"""aula's own text code (`aula tokens`) gives the token ids of the data pipeline."""

import pytest

from aula_voice import aula_text
from aula_voice.text import VOCAB, tokenize


@pytest.mark.network
def test_aula_tokens_at_the_pin(tmp_path):
    aula = aula_text.checkout(tmp_path)
    texts = ["In 2023, it covered $250,000 per depositor!", "It stops, and, sir, it waits.", ""]
    batches = aula_text.token_batches(texts, aula)
    assert [len(b) for b in batches] == [1, 1, 0]
    first, second = batches[0][0], batches[1][0]
    # misaki's British G2P (Python misaki 0.9.4 gives the same phonemes).
    assert first["phonemes"] == "ɪn twˈɛnti twˈɛnti θɹˈiː, ɪt kˈʌvəd tˈuː hˈʌndɹəd fˈɪfti θˈWzᵊnd dˈɒləz pɜː dɪpˈɒzɪtə!"
    assert first["ids"] == tokenize(first["phonemes"])
    assert all(i in VOCAB.values() for i in second["ids"])
    # A long text is more than one Kokoro run.
    assert len(aula_text.token_batches(["One more sentence here. " * 60], aula)[0]) > 1
