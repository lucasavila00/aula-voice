"""Kokoro token ids from aula's own text code: the command `aula tokens` (issue #15).

The data pipeline must give Kokoro and the labels the same token ids that aula's narrator makes at
run time. So it does not phonemize in Python. It runs aula's text path in Node, one process for
many texts: misaki's British G2P with eSpeak NG (Kokoro's own front end, ported to Rust in aula's
engine, byte-equal to Python misaki 0.9.4), batches of at most 510, and Kokoro's token table.

The pin of an English set: aula's CLI is the npm package `@beff/aula-cli`, at one version in the
root `package.json` and in `pnpm-lock.yaml` (issue #56). Install it once, at the root of this
repository, with `pnpm install --frozen-lockfile` (Node 24 or newer). `PIN` names it. A change of
the pin changes the shard settings, so the shards are made again.

Portuguese and Spanish tokens are not that package. `@beff/aula-cli` has no `--language`. They come
from the local aula build named by `AULA_CLI`: the path of `packages/aula-cli-src/src/cli.ts` of a
checkout that has the flag (aula#1423, and the Spanish build of aula#1418). It runs fully in aula's
engine under `node`. aula runs no Python for this. The English command never reads `AULA_CLI`, so
an English set keeps its hash.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

PACKAGE = "@beff/aula-cli"
ROOT = Path(__file__).resolve().parents[2]  # the repository: package.json and node_modules/
NODE_MAJOR = 24


def _pin() -> str:
    version = json.loads((ROOT / "package.json").read_text())["dependencies"][PACKAGE]
    return f"{PACKAGE}@{version}"


PIN = _pin()


def node_major() -> int:
    """The major version of `node` on the PATH; 0 when there is none."""
    if shutil.which("node") is None:
        return 0
    out = subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout
    return int(out.strip().lstrip("v").split(".")[0])


def cli() -> Path:
    """The installed `aula` command of the pinned package."""
    path = ROOT / "node_modules" / ".bin" / "aula"
    if not path.is_file():
        raise RuntimeError(f"{PACKAGE} is not installed: run `pnpm install --frozen-lockfile` in {ROOT}")
    if node_major() < NODE_MAJOR:
        raise RuntimeError(f"aula's text code needs Node {NODE_MAJOR} or newer on the PATH")
    return path


def _english(language: str | None) -> bool:
    return language in (None, "en", "en-GB", "en-gb")


def local_aula_revision() -> str | None:
    """The git revision of the checkout in `AULA_CLI`, or none when the variable is unset.

    A Portuguese or Spanish set records it. An English set does not call this."""
    raw = os.environ.get("AULA_CLI")
    if not raw:
        return None
    directory = Path(raw).resolve().parent
    for _ in range(8):
        if (directory / ".git").exists():
            done = subprocess.run(
                ["git", "-C", str(directory), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            )
            return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None
        if directory.parent == directory:
            return None
        directory = directory.parent
    return None


def _command(language: str | None) -> list[str]:
    """The `aula tokens` command.

    English is the pinned npm binary, with no `--language`. Another language (`pt-BR`, `es-419`)
    is the local build in `AULA_CLI` (a `cli.ts` runs under `node`), with `--language` and the
    language. Neither needs Python."""
    if _english(language):
        return [str(cli()), "tokens"]
    raw = os.environ.get("AULA_CLI")
    if not raw:
        raise RuntimeError(
            f"tokens for {language} need a local aula with --language {language}. "
            "Set AULA_CLI to packages/aula-cli-src/src/cli.ts of that checkout "
            "(https://github.com/lucasavila00/aula/pull/1423). "
            "The npm pin stays the English one."
        )
    path = Path(raw)
    if not path.is_file():
        raise RuntimeError(f"AULA_CLI is not a file: {path}")
    if node_major() < NODE_MAJOR:
        raise RuntimeError(f"aula's text code needs Node {NODE_MAJOR} or newer on the PATH")
    if path.suffix == ".ts":
        command = ["node", str(path), "tokens", "--language", str(language)]
    else:
        command = [str(path), "tokens", "--language", str(language)]
    return command


def token_batches(texts: list[str], language: str | None = None) -> list[list[dict]]:
    """For each text, its batches as aula makes them: one `{"phonemes", "ids"}` per Kokoro run,
    the ids without the pad tokens. One Node process for all.

    English sends `[cli, "tokens"]` with no language flag: the pinned CLI has no such flag, and
    the phonemes of the English tests stay the same. Portuguese sends `--language pt-BR` and
    Spanish `--language es-419` to the checkout in `AULA_CLI`."""
    if not texts:
        return []
    command = _command(language)
    lines = "".join(json.dumps({"id": str(i), "text": t}, ensure_ascii=False) + "\n" for i, t in enumerate(texts))
    done = subprocess.run(
        command,
        input=lines,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if done.returncode != 0:
        raise RuntimeError(f"aula tokens failed ({done.returncode}): {done.stderr.strip()}")
    out = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    if [row.get("id") for row in out] != [str(i) for i in range(len(texts))]:
        raise RuntimeError(f"aula tokens gave {len(out)} lines for {len(texts)} texts")
    return [row["batches"] for row in out]
