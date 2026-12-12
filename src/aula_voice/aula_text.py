"""Kokoro token ids from aula's own text code: the command `aula tokens` (issue #15).

The data pipeline must give Kokoro and the labels the same token ids that aula's narrator makes at
run time. So it does not phonemize in Python. It runs aula's text path in Node, one process for
many texts: misaki's British G2P with eSpeak NG (Kokoro's own front end, ported to Rust in aula's
engine, byte-equal to Python misaki 0.9.4), batches of at most 510, and Kokoro's token table.

The pin: aula's CLI is the npm package `@beff/aula-cli`, at one version in the root `package.json`
and in `pnpm-lock.yaml` (issue #56). Install it once, at the root of this repository, with
`pnpm install --frozen-lockfile` (Node 24 or newer). `PIN` names it. A change of the pin changes
the shard settings, so the shards are made again.
"""

import json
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


def token_batches(texts: list[str], language: str | None = None) -> list[list[dict]]:
    """For each text, its batches as aula makes them: one `{"phonemes", "ids"}` per Kokoro run,
    the ids without the pad tokens. One Node process for all.

    A language other than English adds `--language` (aula's code is `pt-BR`). English sends
    `[cli, "tokens"]` with no language flag: the pinned CLI has no such flag, and the phonemes
    of the English tests stay the same."""
    if not texts:
        return []
    command = [str(cli()), "tokens"]
    if language not in (None, "en", "en-GB", "en-gb"):
        command += ["--language", language]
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
