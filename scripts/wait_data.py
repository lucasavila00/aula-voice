"""Wait until a data set on Google Drive is ready, for a job that reads the data but does not make it.

Only one job may run `ensure` (python -m aula_voice.data build) on a data folder at a time: Drive has
no file locks. When two jobs run side by side (for example run 0 and run 1), one job makes the data
and the other job calls this script first:

    uv run --frozen python scripts/wait_data.py --out $AULA_ROOT/data/sets/full --hours 25

It waits until `manifest.json` is complete with at least `--hours` of clips, and each shard of the
manifest has its `done.json` and files with the SHA-256 that `done.json` gives. Two sessions see Drive
with a delay, and the files of a shard can arrive in any order, so the hashes are the check.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def problem(out: Path, hours: float, checked: set) -> str | None:
    """Why the data is not ready yet, or None. `checked` keeps the shard files already verified."""
    try:
        manifest = json.loads((out / "manifest.json").read_text())
    except (OSError, ValueError):
        return "no manifest.json yet"
    if not manifest.get("complete") or manifest.get("hours", 0) < hours:
        return f"manifest: complete={manifest.get('complete')}, {manifest.get('hours')} h of {hours} h"
    for name in manifest["shard_dirs"]:
        try:
            done = json.loads((out / name / "done.json").read_text())
        except (OSError, ValueError):
            return f"{name}: no done.json yet"
        for file, expected in done["files"].items():
            key = (name, file, expected)
            if key in checked:
                continue
            path = out / name / file
            if not path.exists() or sha256(path) != expected:
                return f"{name}/{file}: missing or not complete yet"
            checked.add(key)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the data folder (the --out of `build`)")
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--every", type=float, default=60, help="seconds between checks")
    parser.add_argument("--limit", type=float, default=6 * 3600, help="give up after this many seconds")
    args = parser.parse_args(argv)
    checked: set = set()
    started = time.time()
    while True:
        reason = problem(args.out, args.hours, checked)
        if reason is None:
            print(json.dumps({"ready": str(args.out), "waited_s": round(time.time() - started)}), flush=True)
            return
        if time.time() - started > args.limit:
            sys.exit(f"the data is not ready after {args.limit:.0f} s: {reason}")
        print(f"waiting for the data: {reason}", flush=True)
        time.sleep(args.every)


if __name__ == "__main__":
    main()
