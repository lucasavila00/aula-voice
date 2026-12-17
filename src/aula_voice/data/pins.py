"""The pinned files of the data pipeline: Kokoro v1.0 (the pin in aula) and the Whisper screen.

The pipeline downloads a missing file and checks its SHA-256, so a fresh machine makes the same data.
"""

import hashlib
import os
import urllib.request
from pathlib import Path

# aula's `packages/aula-narration/src/model.ts`.
KOKORO_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX-timestamped"
KOKORO_REVISION = "dd4401a9add81ac692d20e240d22ec9dda82cc29"
KOKORO_VOICE = "bf_emma"
# Local name: (path in the repository, SHA-256). English shards hash this dict.
# The Portuguese and Spanish voices are beside it, in KOKORO_PT_FILE and KOKORO_ES_FILE.
# Neither is an entry here, so an English shard keeps its hash.
KOKORO_FILES = {
    "model.onnx": ("onnx/model.onnx", "651ea8291843a92276a4a003581a215cb07d15e47dde6fcfb1b768f9a1682054"),
    "tokenizer.json": ("tokenizer.json", "77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34"),
    f"{KOKORO_VOICE}.bin": (
        f"voices/{KOKORO_VOICE}.bin",
        "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73",
    ),
}

# The language of a set and of config.json. English is the default. A missing language is English,
# so an old set and an old checkpoint stay valid. The value is omitted when it is English.
LANGUAGE_EN = "en-GB"
LANGUAGE_PT = "pt-BR"
LANGUAGE_ES = "es-419"
# eSpeak NG voice names. The set and aula's CLI use LANGUAGE_PT and LANGUAGE_ES. The estimate uses
# ESPEAK_PT and ESPEAK_ES.
ESPEAK_EN = "en-gb"
ESPEAK_PT = "pt-br"
ESPEAK_ES = "es-419"
# The Portuguese teacher (issue #165). Kokoro loads this file in place of bf_emma.bin.
VOICE_PT = "pf_dora"
KOKORO_PT_FILE = ("voices/pf_dora.bin", "3da7b5b2d91847ebf5646f57631af6ececae3c29a89cd300f06edf9aa6cfe9ee")
# The Spanish teacher: Kokoro's Latin American voice (issue #172). Kokoro loads this file in
# place of bf_emma.bin.
VOICE_ES = "ef_dora"
KOKORO_ES_FILE = ("voices/ef_dora.bin", "f66ec66bd295acb18372e37008533a9a3228483ccd294e7538d5d9294ac9a532")

# The Whisper model that screens the clips (Hugging Face transformers).
WHISPER_REPO = "openai/whisper-small.en"
WHISPER_REVISION = "e8727524f962ee844a7319d92be39ac1bd25655a"
# The multilingual model for Portuguese. A commit, not the name main. Whisper's language code is "pt".
WHISPER_PT_REPO = "openai/whisper-small"
WHISPER_PT_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
WHISPER_LANGUAGE_PT = "pt"
# The same multilingual model for Spanish, at the Portuguese pinned revision. Whisper's language
# code is "es" (the student language is "es-419"). The revision is the Portuguese constant, so the
# two can never drift apart.
WHISPER_ES_REPO = "openai/whisper-small"
WHISPER_ES_REVISION = WHISPER_PT_REVISION
WHISPER_LANGUAGE_ES = "es"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, path: Path, sha256: str) -> Path:
    """`path`, downloaded from `url` if it is missing; its SHA-256 must be `sha256`."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        print(f"downloading {url}", flush=True)
        with urllib.request.urlopen(url) as response, temporary.open("wb") as stream:
            while block := response.read(1 << 20):
                stream.write(block)
        os.replace(temporary, path)
    found = file_sha256(path)
    if found != sha256:
        raise ValueError(f"{path} has SHA-256 {found}, expected {sha256}; delete it to download it again")
    return path


def default_voice(language: str | None) -> str:
    """The Kokoro voice of a language: the teacher of Portuguese and of Spanish, else `bf_emma`."""
    if language == LANGUAGE_PT:
        return VOICE_PT
    if language == LANGUAGE_ES:
        return VOICE_ES
    return KOKORO_VOICE


def kokoro_file_table(voice: str = KOKORO_VOICE) -> dict[str, tuple[str, str]]:
    """The pinned files Kokoro loads for `voice`. English is `KOKORO_FILES`, the hash of an English shard."""
    if voice == KOKORO_VOICE:
        return KOKORO_FILES
    extra = {VOICE_PT: KOKORO_PT_FILE, VOICE_ES: KOKORO_ES_FILE}.get(voice)
    if extra is not None:
        return {
            "model.onnx": KOKORO_FILES["model.onnx"],
            "tokenizer.json": KOKORO_FILES["tokenizer.json"],
            f"{voice}.bin": extra,
        }
    raise ValueError(f"unknown Kokoro voice {voice}")


def kokoro_files(directory: Path, voice: str = KOKORO_VOICE) -> dict[str, Path]:
    """The pinned Kokoro files of `voice` in `directory`, downloaded and checked."""
    base = f"https://huggingface.co/{KOKORO_REPO}/resolve/{KOKORO_REVISION}/"
    table = kokoro_file_table(voice)
    return {name: fetch(base + remote, directory / name, sha) for name, (remote, sha) in table.items()}


# The RMVPE pitch tracker (rmvpe.py, issue #33): RVC's weights (MIT), on Hugging Face.
RMVPE_REPO = "lj1995/VoiceConversionWebUI"
RMVPE_REVISION = "e6d0c1a17da07c33557852f9dfa2bd44cc75737d"
RMVPE_FILE = ("rmvpe.pt", "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193")


def rmvpe_weights(directory: Path) -> Path:
    """The pinned RMVPE weights in `directory`, downloaded and checked."""
    name, sha = RMVPE_FILE
    return fetch(f"https://huggingface.co/{RMVPE_REPO}/resolve/{RMVPE_REVISION}/{name}", directory / name, sha)
