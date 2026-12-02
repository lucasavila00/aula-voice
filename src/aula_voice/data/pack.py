"""One plain tar of a finished data set, and its SHA-256 (issue #39).

Drive is slow with many small files, so a finished set moves as one file. The tar holds the paths
relative to the set folder: unpack it with `tar -xf <set>.tar -C <set>`. No compression: the `.npy`
audio does not compress well, and a plain tar unpacks faster.
"""

import hashlib
import json
import os
import tarfile
from pathlib import Path


def tar_path(set_dir: Path) -> Path:
    """The tar of a set lives next to the set folder: data/full -> data/full.tar."""
    return set_dir.with_name(set_dir.name + ".tar")


def pack(set_dir: Path, out: Path) -> str:
    """Write `out` (the tar) and `out.sha256` (in `sha256sum` format). Return the SHA-256."""
    set_dir = Path(set_dir)
    manifest = set_dir / "manifest.json"
    if not manifest.is_file() or not json.loads(manifest.read_text()).get("complete"):
        raise SystemExit(f"{set_dir} is not finished: its manifest.json is missing or not complete")
    files = sorted(p.relative_to(set_dir).as_posix() for p in set_dir.rglob("*") if p.is_file())
    files = [f for f in files if not f.endswith(".tmp")]
    partial = out.with_name(out.name + ".tmp")
    with tarfile.open(partial, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in files:
            info = tar.gettarinfo(set_dir / name, arcname=name)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with open(set_dir / name, "rb") as f:
                tar.addfile(info, f)
    with open(partial, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    os.replace(partial, out)
    Path(f"{out}.sha256").write_text(f"{digest}  {out.name}\n")
    return digest
