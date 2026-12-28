"""Join finished sets into one set (issue #111): a base set and the parts that it gets.

The short clips of issue #111 (single words, headings, phrases of 2 to 4 words) are made as their own
set, with their own rules (no minimum length, an exact match for 1 or 2 words), and then joined to the
base set. The base shards are not made again: their files are hard links (or copies across file
systems), so their bytes do not change.

The new set holds the shards of the base, then the shards of each part, numbered on: a part's shard k
becomes shard (shards before it) + k. Its `done.json` gets the new number; its arrays and rows stay the
same bytes. The manifest is the base's, with:

- `shard_dirs`, `shard_sha256`, `shards`, `clips`, `hours`, `hours_by_split`, `refused`, `excluded_ids`
  over all the shards;
- `parts`: for the base and each part, its folder name, its settings, its first shard, its shard count,
  its clips, hours and refusals, and its own `shard_sha256` (as in its own manifest).

The parts must have the same labels as the base: every setting must be the same, except the rules
that choose which clips to keep (`ALLOWED`). A clip id must not be in two parts.
"""

import json
import shutil
from collections import Counter
from pathlib import Path

from .build import atomic_write
from .phonevoice import _link

# The settings that may differ between the parts: the rules that choose the clips, not the labels.
ALLOWED = ("min_seconds", "max_seconds", "exact_words", "shard_size")
COPIED = ("audio.npy", "ids.npy", "durations.npy", "prosody.npy", "rows.jsonl")


def _rows(directory: Path) -> list[dict]:
    return [json.loads(line) for line in (directory / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line]


def _check(base: dict, part: dict, name: str, allowed=ALLOWED):
    keys = (set(base["settings"]) | set(part["settings"])) - set(allowed)
    differ = sorted(k for k in keys if base["settings"].get(k) != part["settings"].get(k))
    if differ:
        raise ValueError(f"{name} has other settings than the base: {differ}")
    if base["testset"]["sha256"] != part["testset"]["sha256"]:  # the sentences: another commit of aula can have the same
        raise ValueError(f"{name} was made with another test set")
    if not part.get("complete"):
        raise ValueError(f"{name} is not finished")


def merge(base: Path, parts: list[Path], out: Path, log=print, allowed=ALLOWED) -> dict:
    """Write the set `out`: the shards of `base`, then the shards of each set of `parts`. `allowed`: the settings that may differ."""
    base, out = Path(base), Path(out)
    parts = [Path(p) for p in parts]
    if out.resolve() in {p.resolve() for p in [base, *parts]}:
        raise ValueError("write the new set to another folder: the sets must not change")
    if out.exists():
        shutil.rmtree(out)
    manifests = [json.loads((s / "manifest.json").read_text()) for s in [base, *parts]]
    first = manifests[0]
    if not first.get("complete"):
        raise ValueError(f"{base} is not finished")
    for path, manifest in zip(parts, manifests[1:]):
        _check(first, manifest, path.name, allowed)

    shard_dirs, shard_sha, described = [], {}, []
    clips, hours, refused = Counter(), Counter(), Counter()
    excluded, ids, slow, by_source = [], set(), 0, {}
    for source, manifest in zip([base, *parts], manifests):
        start = len(shard_dirs)
        own = set()
        for k, name in enumerate(manifest["shard_dirs"]):
            number = start + k
            old, new = source / name, out / "shards" / f"{number:05d}"
            new.mkdir(parents=True)
            for file in COPIED:
                _link(old / file, new / file)
            done = json.loads((old / "done.json").read_text())
            original = done["shard"]
            done["merged"] = {"from": source.name, "shard": original}
            done["shard"] = number
            atomic_write(new / "done.json", json.dumps(done, indent=1, ensure_ascii=False).encode())
            shard_dirs.append(str(new.relative_to(out)))
            shard_sha[str(number)] = manifest["shard_sha256"][str(original)]
            own.update(r["id"] for r in _rows(old) if r["kept"])
        twice = own & ids
        if twice:
            raise ValueError(f"{source.name}: {len(twice)} clip ids are in an earlier set, for example {min(twice)}")
        ids |= own
        clips.update(manifest["clips"])
        hours.update(manifest["hours_by_split"])
        refused.update(manifest["refused"])
        excluded.extend(manifest["excluded_ids"])
        slow += manifest.get("slow_clips", 0)
        for name, row in manifest.get("by_source", {}).items():
            if name in by_source:
                raise ValueError(f"{source.name}: the source {name!r} is in an earlier set")
            by_source[name] = row
        described.append({
            "set": source.name,
            "settings": manifest["settings"],
            "first_shard": start,
            "shards": len(manifest["shard_dirs"]),
            "clips": manifest["clips"],
            "hours": manifest["hours"],
            "hours_by_split": manifest["hours_by_split"],
            "refused": manifest["refused"],
            "by_source": manifest.get("by_source", {}),
            "shard_sha256": manifest["shard_sha256"],
        })
        log(json.dumps({"set": source.name, "shards": len(manifest["shard_dirs"]), "clips": manifest["clips"]}))
    result = {
        **{k: v for k, v in first.items() if k not in ("relabeled_from", "made_now")},
        "goal_hours": None,
        "hours": round(sum(hours.values()), 4),
        "complete": True,
        "shards": len(shard_dirs),
        "shard_dirs": shard_dirs,
        "made_now": 0,
        "clips": dict(clips),
        "hours_by_split": {k: round(v, 4) for k, v in hours.items()},
        "slow_clips": slow,
        "refused": dict(refused),
        "by_source": by_source,
        "excluded_ids": excluded,
        "shard_sha256": shard_sha,
        "parts": described,
    }
    atomic_write(out / "manifest.json", json.dumps(result, indent=1, ensure_ascii=False).encode())
    return result
