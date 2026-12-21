"""aula's own text code (`aula tokens`) gives the token ids of the data pipeline."""

import json
import os
import shutil
from pathlib import Path

import pytest

from aula_voice import aula_text
from aula_voice.text import VOCAB, tokenize


def test_aula_tokens_at_the_pin():
    """Needs `pnpm install --frozen-lockfile` at the root (CI does it)."""
    assert aula_text.PIN.startswith("@beff/aula-cli@")
    texts = ["In 2023, it covered $250,000 per depositor!", "It stops, and, sir, it waits.", ""]
    batches = aula_text.token_batches(texts)
    assert [len(b) for b in batches] == [1, 1, 0]
    first, second = batches[0][0], batches[1][0]
    # misaki's British G2P (Python misaki 0.9.4 gives the same phonemes).
    assert first["phonemes"] == "ɪn twˈɛnti twˈɛnti θɹˈiː, ɪt kˈʌvəd tˈuː hˈʌndɹəd fˈɪfti θˈWzᵊnd dˈɒləz pɜː dɪpˈɒzɪtə!"
    assert first["ids"] == tokenize(first["phonemes"])
    assert all(i in VOCAB.values() for i in second["ids"])
    # A long text is more than one Kokoro run.
    assert len(aula_text.token_batches(["One more sentence here. " * 60])[0]) > 1


class _Commands(list):
    kwargs: list


def _capture_tokens(monkeypatch):
    commands = _Commands()
    kwargs_seen = []
    real_run = aula_text.subprocess.run

    def fake_run(command, **kwargs):
        if "tokens" not in command:
            return real_run(command, **kwargs)
        commands.append(list(command))
        kwargs_seen.append(kwargs)

        class Done:
            returncode = 0
            stdout = '{"id":"0","batches":[{"phonemes":"a","ids":[1]}]}\n'
            stderr = ""

        return Done()

    monkeypatch.setattr(aula_text.subprocess, "run", fake_run)
    monkeypatch.setattr(aula_text, "cli", lambda: Path("aula"))
    commands.kwargs = kwargs_seen
    return commands


def test_english_token_batches_use_the_pinned_cli(monkeypatch):
    """English is `aula tokens --language en` of the pinned CLI."""
    commands = _capture_tokens(monkeypatch)
    assert aula_text.token_batches(["Hello."]) == [[{"phonemes": "a", "ids": [1]}]]
    assert aula_text.token_batches(["Hello."], language="en-GB") == [[{"phonemes": "a", "ids": [1]}]]
    assert commands == [["aula", "tokens", "--language", "en"]] * 2


def test_portuguese_token_batches_use_the_local_cli(monkeypatch, tmp_path):
    """Portuguese calls the checkout in AULA_CLI. English keeps the pinned binary."""
    script = tmp_path / "cli.ts"
    script.write_text("// local\n")
    monkeypatch.setenv("AULA_CLI", str(script))
    commands = _capture_tokens(monkeypatch)
    aula_text.token_batches(["Hello."])
    aula_text.token_batches(["olá"], language="pt-BR")
    assert commands == [
        ["aula", "tokens", "--language", "en"],
        ["node", str(script), "tokens", "--language", "pt-BR"],
    ]
    # The local aula runs fully in its engine: the command gets no special environment.
    assert all("env" not in kwargs for kwargs in commands.kwargs)


def test_portuguese_token_batches_need_a_local_cli(monkeypatch):
    monkeypatch.delenv("AULA_CLI", raising=False)
    with pytest.raises(RuntimeError, match="AULA_CLI"):
        aula_text.token_batches(["olá"], language="pt-BR")


PROBES = Path(__file__).resolve().parents[1] / "listen" / "probe-tokens-pt-br.json"


@pytest.mark.skipif(not os.environ.get("AULA_CLI"), reason="AULA_CLI is not set: no local aula")
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_portuguese_probes_match_the_local_aula():
    """The nine fixed probes: the local aula gives the phonemes and ids that are on file."""
    probes = json.loads(PROBES.read_text(encoding="utf-8"))["probes"]
    assert len(probes) == 9
    got = aula_text.token_batches([p["text"] for p in probes], language="pt-BR")
    assert got == [p["batches"] for p in probes]
