"""The test set of the gate: every cue of every chapter in aula's `projects/`, as JSONL.

    uv run --frozen python -m aula_voice.evaluate.cues --aula ../aula --out data/eval/testset.jsonl

One line for each cue: `id`, `project`, `chapter`, `cue` (its index in the chapter) and `text`. The
cues come from the same reading of the chapter modules as the training filter
(`aula_voice.data.testset.chapter_cues`), so the test set is exactly the text kept out of training.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from ..data.testset import chapter_cues


def _set_cues(data_set: Path, probes: Path | None, probes_name: str, language_name: str) -> list[dict]:
    from ..data.build import read_rows

    data_set = Path(data_set)
    manifest = json.loads((data_set / "manifest.json").read_text(encoding="utf-8"))
    excluded = set(manifest.get("excluded_ids") or [])
    cues = []
    for name in manifest["shard_dirs"]:
        for row in read_rows(data_set / name):
            if not row.get("kept") or row["id"] in excluded or row.get("split") != "validation":
                continue
            cues.append({
                "id": f"validation/{row['id']}",
                "project": "validation",
                "chapter": str(row.get("source") or "set"),
                "cue": len(cues),
                "text": row["text"],
            })
    path = probes or Path(__file__).resolve().parents[3] / "listen" / probes_name
    found = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(found) != 9:
        raise ValueError(f"the {language_name} probes are 9 texts, and the file has {len(found)}")
    for probe in found:
        cues.append({
            "id": f"probe/{probe['id']}",
            "project": "probe",
            "chapter": probe["id"],
            "cue": 0,
            "text": probe["text"],
        })
    return cues


def portuguese_cues(data_set: Path, probes: Path | None = None) -> list[dict]:
    """The Portuguese gate: the validation rows of a finished set, then the 9 probes.

    Each cue has `id`, `project`, `chapter`, `cue` and `text`, the fields `load_cues` reads.
    """
    return _set_cues(data_set, probes, "probes-pt-br.json", "Portuguese")


def spanish_cues(data_set: Path, probes: Path | None = None) -> list[dict]:
    """The Spanish gate: the validation rows of a finished set, then the 9 Spanish probes."""
    return _set_cues(data_set, probes, "probes-es.json", "Spanish")


def read_cues(aula: Path) -> list[dict]:
    files = sorted((aula / "projects").glob("*/*.ts"))
    if not files:
        raise ValueError(f"no chapter modules in {aula / 'projects'}")
    out = []
    for path in files:
        for index, text in enumerate(chapter_cues(path.read_text(encoding="utf-8"))):
            project, chapter = path.parent.name, path.stem
            out.append(
                {"id": f"{project}/{chapter}/{index:02d}", "project": project, "chapter": chapter, "cue": index,
                 "text": text}
            )
    return out


def aula_commit(aula: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(aula), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_atomic(path: Path, text: str) -> Path:
    """Write `text` to a temporary file, then rename it: a stop at any moment leaves the old file or
    the new one, never half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return path


def write_cues(cues: list[dict], path: Path) -> Path:
    return write_atomic(path, "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cues))


def load_cues(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def spread(cues: list[dict], count: int | None) -> list[dict]:
    """`count` cues spread evenly over the list (all of them if `count` is None or too large)."""
    if not count or count >= len(cues):
        return list(cues)
    return [cues[(i * len(cues)) // count] for i in range(count)]


def file_name(cue_id: str) -> str:
    """A flat file name for a cue id: `project/chapter/03` is `project--chapter--03`."""
    return cue_id.replace("/", "--")


def main():
    parser = argparse.ArgumentParser(prog="python -m aula_voice.evaluate.cues", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--aula", type=Path, help="a clone of aula")
    source.add_argument("--set", type=Path,
                        help="a finished Portuguese or Spanish set: its validation clips, plus the 9 probes")
    parser.add_argument("--out", type=Path, required=True, help="the JSONL file to write")
    args = parser.parse_args()
    if args.set:
        settings = json.loads((args.set / "manifest.json").read_text(encoding="utf-8")).get("settings") or {}
        cues = spanish_cues(args.set) if settings.get("language") == "es-419" else portuguese_cues(args.set)
        write_cues(cues, args.out)
        print(f"wrote {args.out}: {len(cues)} cues ({len(cues) - 9} validation clips and 9 probes)")
        return
    cues = read_cues(args.aula)
    write_cues(cues, args.out)
    chapters = len({(c["project"], c["chapter"]) for c in cues})
    print(f"wrote {args.out}: {len(cues)} cues of {chapters} modules (aula {aula_commit(args.aula)})")


if __name__ == "__main__":
    main()
