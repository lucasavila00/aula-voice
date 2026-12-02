"""Kokoro token ids from aula's own text code: the command `aula tokens` (issue #15).

The data pipeline must give Kokoro and the labels the same token ids that aula's narrator makes at
run time. So it does not phonemize in Python. It runs aula's text path in Node, one process for
many texts: misaki's British G2P with eSpeak NG (Kokoro's own front end, ported to Rust in aula's
engine, byte-equal to Python misaki 0.9.4), batches of at most 510, and Kokoro's token table.

The pin: `AULA_COMMIT` is a commit of aula. `checkout` gets aula at that commit into a folder
under `data/` and installs the packages of its CLI there (Node 24 or newer, and npm, which runs
pnpm). A change of the pin changes the shard settings, so the shards are made again.

When aula is on npm, the pin can be a version of `@beff/aula-cli` in place of a commit, and
`checkout` can install that package. The command and its JSON lines stay the same.
"""

import json
import shutil
import subprocess
from pathlib import Path

AULA_URL = "https://github.com/lucasavila00/aula.git"
# The head commit of aula#429 (misaki's British G2P in the engine). `checkout` fetches it by its
# SHA-256, so it works before the merge too. Keep it after the merge unless the tokens change.
AULA_COMMIT = "9b986113732c020f0a18dc5a342f1be732d8f0cf"
PNPM = "pnpm@10.34.9"  # aula's `packageManager`
NODE_MAJOR = 24
DEFAULT_ROOT = Path("data/aula-text")


def node_major() -> int:
    """The major version of `node` on the PATH; 0 when there is none."""
    if shutil.which("node") is None:
        return 0
    out = subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout
    return int(out.strip().lstrip("v").split(".")[0])


def checkout(root: Path = DEFAULT_ROOT, commit: str = AULA_COMMIT, log=print) -> Path:
    """aula at `commit` in `root/<commit>`, with the packages of its CLI installed. Safe to call
    again: a finished checkout has the file `.installed`."""
    folder = Path(root) / commit
    if (folder / ".installed").is_file():
        return folder
    if node_major() < NODE_MAJOR:
        raise RuntimeError(f"aula's text code needs Node {NODE_MAJOR} or newer on the PATH")
    if folder.exists():
        shutil.rmtree(folder)  # an incomplete checkout
    folder.mkdir(parents=True)
    log(f"aula {commit}: clone and install (about 1 minute)")

    def run(*command: str):
        subprocess.run(command, cwd=folder, check=True, stdout=subprocess.DEVNULL)

    run("git", "init", "-q")
    run("git", "fetch", "-q", "--depth", "1", AULA_URL, commit)
    run("git", "checkout", "-q", "--detach", "FETCH_HEAD")
    run("npx", "--yes", PNPM, "install", "--frozen-lockfile", "--filter", "aula-cli-src...")
    (folder / ".installed").write_text(commit + "\n")
    return folder


def token_batches(texts: list[str], aula: Path) -> list[list[dict]]:
    """For each text, its batches as aula makes them: one `{"phonemes", "ids"}` per Kokoro run,
    the ids without the pad tokens. `aula` is a checkout (`checkout`). One Node process for all."""
    if not texts:
        return []
    lines = "".join(json.dumps({"id": str(i), "text": t}, ensure_ascii=False) + "\n" for i, t in enumerate(texts))
    done = subprocess.run(
        ["node", str(Path(aula) / "packages/aula-cli-src/src/cli.ts"), "tokens"],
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
