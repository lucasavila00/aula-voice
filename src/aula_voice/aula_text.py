"""Kokoro token ids from aula's own text code: the command `aula tokens` (issue #15).

The data pipeline must give Kokoro and the labels the same token ids that aula's narrator makes at
run time. So it does not phonemize in Python. It runs aula's text path in Node, one process for
many texts: misaki's British G2P with eSpeak NG (Kokoro's own front end, ported to Rust in aula's
engine, byte-equal to Python misaki 0.9.4), batches of at most 510, and Kokoro's token table.

The pin: aula's CLI is the npm package `@beff/aula-cli`. Its version lives in one place: the
pnpm catalog in `pnpm-workspace.yaml` (with the lock file). The root `package.json` and any
workspace package (for example `video/`) take that version with `catalog:`. Install once at the
root with `pnpm install --frozen-lockfile` (Node 24 or newer). `PIN` names the resolved version.
A change of the pin changes the shard settings, so the shards are made again.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

PACKAGE = "@beff/aula-cli"
ROOT = Path(__file__).resolve().parents[2]  # the repository: package.json and node_modules/
NODE_MAJOR = 24


def _catalog_version(name: str) -> str | None:
    """The version of `name` in the default pnpm catalog, or None."""
    text = (ROOT / "pnpm-workspace.yaml").read_text()
    # catalog: then indented "'@scope/pkg': x.y.z" or '"@scope/pkg": x.y.z'
    in_catalog = False
    for line in text.splitlines():
        if re.match(r"^catalog:\s*$", line):
            in_catalog = True
            continue
        if in_catalog:
            if line and not line[0].isspace():
                break
            m = re.match(
                r"^\s+['\"]?" + re.escape(name) + r"['\"]?\s*:\s*['\"]?([^'\"]+)['\"]?\s*$",
                line,
            )
            if m:
                return m.group(1).strip()
    return None


def _pin() -> str:
    version = json.loads((ROOT / "package.json").read_text())["dependencies"][PACKAGE]
    if version == "catalog:" or version.startswith("catalog:"):
        resolved = _catalog_version(PACKAGE)
        if resolved is None:
            raise RuntimeError(f"{PACKAGE} is not in the pnpm catalog of pnpm-workspace.yaml")
        version = resolved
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


def token_batches(texts: list[str]) -> list[list[dict]]:
    """For each text, its batches as aula makes them: one `{"phonemes", "ids"}` per Kokoro run,
    the ids without the pad tokens. One Node process for all."""
    if not texts:
        return []
    lines = "".join(json.dumps({"id": str(i), "text": t}, ensure_ascii=False) + "\n" for i, t in enumerate(texts))
    done = subprocess.run(
        [str(cli()), "tokens"],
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
