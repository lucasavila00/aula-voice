"""Run 0's inputs: our kept clips, in the layout that tiny-voca's `prepare` reads.

Run 0 trains tiny-voca unchanged (see issue #1, step 3). It uses its own hop (256), its own front end
(dizione, `TINY_VOCA_FRONTEND=own`) and its own durations (`annotate`, wav2vec2 CTC alignment). So
from our data it takes only the audio and the text of each kept clip. Kokoro's token ids and
durations, and our prosody at hop 300, are not used.

    uv run python scripts/run0_inputs.py --set $AULA_ROOT/data/full --out $AULA_ROOT/run0/inputs

writes in `--out`:
    <split>-NNNNN.parquet  train, validation and test: `id`, `text`, `voice_id` (bf_emma),
                           `audio` ({bytes: 16-bit WAV at 24 kHz, path: null}), `split`, and the
                           provenance fields that `prepare` keeps (`text_id`, `origin`, `teacher_model`)
    config.json            tiny-voca's Config with one speaker: {"speakers": ["bf_emma"]}
    inputs.json            the counts, the hours, the source set and the dataset revision
    run0.sh                the commands: install tiny-voca, prepare, annotate, train
    merge_features.py      joins the outputs of the parallel `prepare` processes (see run0.sh)

The splits: train and validation are our splits (by a seeded hash of the text). tiny-voca's
`annotate` needs a test split too, and training needs a complete annotation run. Without
`--test-set`, the test split is a seeded half of our validation clips (by text, so no text is in two
splits). With `--test-set`, all kept clips of that other data set are the test split (for example
Kokoro speaking the cues of aula's `projects/`).

`--borrow N` is for a tiny set only (a smoke test): it fills an empty validation or test split with
N train clips.

The audio in our shards is 16-bit PCM, and the WAV files keep these samples. soundfile reads them
divided by 32768 (our `from_pcm` divides by 32767): a gain change of 0.003%.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from aula_voice.data.build import SAMPLE_RATE, iter_clips, seeded_fraction  # noqa: E402
from aula_voice.data.testset import normalize  # noqa: E402

SPEAKER = "bf_emma"
TEACHER = "Kokoro-82M v1.0 (onnx-community/Kokoro-82M-v1.0-ONNX-timestamped), voice bf_emma"
SPLITS = ("train", "validation", "test")
# tiny-voca at the commit that run 0 trains, its phonemizer data, and dizione (the front end).
TINY_VOCA_URL = "https://github.com/n4ze3m/tiny-voca.git"
TINY_VOCA_COMMIT = "789f433e70ec782006f86a43f4b91a4a986dde3b"
TINY_VOCA_HF = "n4ze3m/tiny-voca"
TINY_VOCA_HF_REVISION = "5fe06641d0afecb3c04bc9faca2cf64d9b2b1600"
# The aligner of tiny-voca's `annotate` (its annotations v3 name this revision). `annotate` loads it
# from the Hugging Face cache only, so `install` downloads it and points the cache's `main` at it.
ALIGNER = "facebook/wav2vec2-lv-60-espeak-cv-ft"
ALIGNER_REVISION = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
DIZIONE = "git+https://github.com/n4ze3m/dizione@8cd889e4de7be6bd1dd2e6891344a0729fa14dd4"
# The settings of tiny-voca's README ("Training").
TRAIN = {"steps": 104000, "gan-start": 8000, "gan-ratio": 0.7, "teacher-final": 0}

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("text", pa.string()),
        ("voice_id", pa.string()),
        ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("split", pa.string()),
        ("text_id", pa.string()),
        ("origin", pa.string()),
        ("teacher_model", pa.string()),
    ]
)


def wav_bytes(pcm: np.ndarray) -> bytes:
    """16-bit WAV of our PCM samples, unchanged."""
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(pcm, dtype=np.int16), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_of(text: str) -> bool:
    """Half of our validation texts go to tiny-voca's test split (seeded, by the text)."""
    return seeded_fraction("run0-test", normalize(text)) < 0.5


def plan_splits(rows: list[dict], test_rows: list[dict] | None, borrow: int) -> dict[str, list[dict]]:
    """Each split's rows (our rows: id, text, split, ...)."""
    out = {s: [] for s in SPLITS}
    for row in rows:
        if row["split"] == "validation" and test_rows is None and test_of(row["text"]):
            out["test"].append(row)
        else:
            out[row["split"]].append(row)
    if test_rows is not None:
        known = {normalize(r["text"]) for split in ("train", "validation") for r in out[split]}
        out["test"] = [r for r in test_rows if normalize(r["text"]) not in known]
    for split in ("validation", "test"):
        if not out[split] and borrow:
            ranked = sorted(out["train"], key=lambda r: seeded_fraction("run0-borrow", normalize(r["text"])))
            taken = ranked[:borrow]
            if len(taken) == len(out["train"]):
                raise SystemExit("--borrow would take every train clip")
            ids = {r["id"] for r in taken}
            out[split] = taken
            out["train"] = [r for r in out["train"] if r["id"] not in ids]
    return out


def dataset_revision(manifest: dict) -> str:
    """A name for the data that `annotate` records: the hash of the shards and the left-out ids."""
    value = json.dumps({"shards": manifest["shard_sha256"], "excluded": manifest["excluded_ids"]}, sort_keys=True)
    return "aula-voice:" + hashlib.sha256(value.encode()).hexdigest()[:16]


def load(set_dir: Path) -> tuple[dict, list[dict], dict[str, np.ndarray]]:
    manifest = json.loads((set_dir / "manifest.json").read_text())
    if manifest["settings"].get("format", 1) < 2:
        raise SystemExit(f"{set_dir}: shard format 1 (float32 audio); make the set again (format 2, 16-bit PCM)")
    rows, audio = [], {}
    for row, arrays in iter_clips(set_dir):
        rows.append(row)
        audio[row["id"]] = arrays["audio"]
    return manifest, rows, audio


def write_split(out: Path, split: str, rows: list[dict], audio: dict, per_file: int) -> list[str]:
    names = []
    for start in range(0, len(rows), per_file):
        part = rows[start : start + per_file]
        name = f"{split}-{start // per_file:05d}.parquet"
        table = pa.Table.from_pylist(
            [
                {
                    "id": r["id"],
                    "text": r["text"],
                    "voice_id": SPEAKER,
                    "audio": {"bytes": wav_bytes(audio[r["id"]]), "path": None},
                    "split": split,
                    "text_id": r["id"],
                    "origin": r.get("source"),
                    "teacher_model": TEACHER,
                }
                for r in part
            ],
            schema=SCHEMA,
        )
        tmp = out / (name + ".tmp")
        pq.write_table(table, tmp, row_group_size=64)
        tmp.replace(out / name)
        names.append(name)
    return names


def run0_script(revision: str) -> str:
    """The commands. Each stage skips work that is done, so the script can run again after a stop."""
    train = " ".join(f"--{k} {v}" for k, v in TRAIN.items() if k != "steps")
    return f"""#!/bin/bash
# Run 0: tiny-voca unchanged, on our clips. Made by scripts/run0_inputs.py.
#   STAGES="install prepare annotate train" bash run0.sh
# Variables (with their defaults):
#   INPUTS  the folder of this script (the parquet files and config.json)
#   WORK    $INPUTS/..          features/, annotations/, runs/, tiny-voca-weights/
#   TINY_VOCA_DIR /content/tiny-voca   PY python3 (Colab's own Python: its torch fits the driver)
#   DEVICE cuda   STEPS {TRAIN["steps"]}   RUN run0   MAX_SECONDS 360000   JOBS $(nproc)
# `prepare` runs one process per parquet file, JOBS at a time, and needs no GPU. `annotate` and `train` need a GPU.
# `annotate` and `train` keep the absolute path of features/: do not move it after `prepare`.
set -euo pipefail
INPUTS=${{INPUTS:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${{WORK:-$(dirname "$INPUTS")}}
TINY_VOCA_DIR=${{TINY_VOCA_DIR:-/content/tiny-voca}}
PY=${{PY:-python3}}
DEVICE=${{DEVICE:-cuda}}
STEPS=${{STEPS:-{TRAIN["steps"]}}}
RUN=${{RUN:-run0}}
MAX_SECONDS=${{MAX_SECONDS:-360000}}
JOBS=${{JOBS:-$(nproc)}}
export PY
STAGES=${{STAGES:-install prepare annotate train}}
export TINY_VOCA_FRONTEND=own DIZIONE_DATA="$WORK/tiny-voca-weights/phonemizer" PYTHONUNBUFFERED=1
CONFIG="$INPUTS/config.json"
complete() {{ [ -f "$1" ] && "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("complete") else 1)' "$1"; }}

for STAGE in $STAGES; do
  echo "== run0: $STAGE $(date -u +%FT%TZ)"
  case $STAGE in
  install)
    [ -d "$TINY_VOCA_DIR/.git" ] || git clone -q {TINY_VOCA_URL} "$TINY_VOCA_DIR"
    git -C "$TINY_VOCA_DIR" checkout -q {TINY_VOCA_COMMIT}
    "$PY" -m pip install -q "dizione @ {DIZIONE}"
    "$PY" -m pip install -q -e "$TINY_VOCA_DIR[own,prepare,annotate]"
    "$PY" -c 'import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2], allow_patterns=["phonemizer/*"], local_dir=sys.argv[3])' \\
      {TINY_VOCA_HF} {TINY_VOCA_HF_REVISION} "$WORK/tiny-voca-weights"
    "$PY" -c 'import sys, pathlib; from huggingface_hub import snapshot_download as d
path = pathlib.Path(d(sys.argv[1], revision=sys.argv[2], allow_patterns=["*.json", "pytorch_model.bin"]))
ref = path.parent.parent / "refs" / "main"; ref.parent.mkdir(exist_ok=True); ref.write_text(sys.argv[2])
print("aligner", path)' {ALIGNER} {ALIGNER_REVISION}
    ;;
  prepare)
    # One `prepare` per parquet file, JOBS at a time (pYIN uses one core), then one features folder.
    for SPLIT in train validation test; do
      if complete "$WORK/features/$SPLIT.preparation.json"; then echo "$SPLIT: prepared"; continue; fi
      ls "$INPUTS"/$SPLIT-*.parquet | xargs -P "$JOBS" -I{{}} sh -c \
        'part=$(basename "$1" .parquet); "$PY" -m tiny_voca.prepare --inputs "$1" --split "$2" --output "$3/features-parts/$part" --config "$4" --resume' \
        _ {{}} $SPLIT "$WORK" "$CONFIG"
      "$PY" "$INPUTS/merge_features.py" "$WORK/features-parts" "$WORK/features" $SPLIT
    done
    ;;
  annotate)
    if complete "$WORK/annotations/annotations.json"; then echo "annotated"; continue; fi
    "$PY" -m tiny_voca.annotate --features "$WORK/features" --output "$WORK/annotations" --config "$CONFIG" \\
      --dataset-revision {shlex.quote(revision)} --device "$DEVICE" --resume
    ;;
  train)
    OUT="$WORK/runs/$RUN"
    RESUME=()
    [ -f "$OUT/last.pt" ] && RESUME=(--resume "$OUT/last.pt")
    "$PY" -m tiny_voca.train --train "$WORK/annotations/train.jsonl" --validation "$WORK/annotations/validation.jsonl" \\
      --output "$OUT" --config "$CONFIG" --device "$DEVICE" --steps "$STEPS" {train} \\
      --max-seconds "$MAX_SECONDS" --stop-file "$OUT/STOP" "${{RESUME[@]}}"
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
  esac
done
"""


# Written next to run0.sh. It runs in tiny-voca's Python, so it uses the standard library only.
MERGE = """\"\"\"Merge the feature folders of tiny-voca's `prepare` (one per parquet file) into one folder.

    python merge_features.py <parts folder> <features folder> <split>

Each part is a complete `prepare` output of one file. The feature files move to <features>/<split>/
(their names are the SHA-256 of the clip id), and <split>.jsonl, <split>.rejected.jsonl and
<split>.preparation.json are written last. Safe to run again after a stop.
\"\"\"

import json
import os
import shutil
import sys
from pathlib import Path

parts, out, split = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
(out / split).mkdir(parents=True, exist_ok=True)
accepted, rejected, identities, seen = [], [], [], set()
for part in sorted(p for p in parts.iterdir() if (p / (split + ".preparation.json")).exists()):
    meta = json.loads((part / (split + ".preparation.json")).read_text())
    if not meta.get("complete"):
        raise SystemExit(f"{part}: prepare did not finish")
    features = json.loads((part / "features.json").read_text())
    if (out / "features.json").exists():
        if json.loads((out / "features.json").read_text())["fingerprint"] != features["fingerprint"]:
            raise SystemExit("the parts have different feature settings")
    else:
        shutil.copy(part / "features.json", out / "features.json")
    identities.append(meta["identity"])
    for line in (part / (split + ".jsonl")).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in seen:
            raise SystemExit(f"duplicate id {row['id']}")
        seen.add(row["id"])
        source, target = part / row["path"], out / row["path"]
        if source.exists():
            shutil.move(source, target)
        elif not target.exists():
            raise SystemExit(f"missing feature file {row['path']}")
        row["record_key"] = f"{part.name}:{row['record_key']}"
        accepted.append(row)
    rejected += [line for line in (part / (split + ".rejected.jsonl")).read_text(encoding="utf-8").splitlines() if line]
if not accepted:
    raise SystemExit(f"no accepted clips for {split}")
for name, text in ((split + ".jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in accepted)),
                   (split + ".rejected.jsonl", "".join(line + "\\n" for line in rejected))):
    (out / (name + ".tmp")).write_text(text, encoding="utf-8")
    os.replace(out / (name + ".tmp"), out / name)
meta = {"identity": {"parts": identities}, "complete": True, "accepted": len(accepted), "rejected": len(rejected)}
(out / (split + ".preparation.json")).write_text(json.dumps(meta) + "\\n")
print(json.dumps({"split": split, "parts": len(identities), "accepted": len(accepted), "rejected": len(rejected)}))
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True, help="our data set (with manifest.json)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-set", type=Path, help="another data set: all its kept clips are the test split")
    parser.add_argument("--borrow", type=int, default=0, help="tiny sets only: fill an empty split with N train clips")
    parser.add_argument("--per-file", type=int, default=500, help="clips per parquet file (one prepare process each)")
    args = parser.parse_args(argv)

    manifest, rows, audio = load(args.set)
    test_rows = None
    if args.test_set:
        _, test_rows, test_audio = load(args.test_set)
        audio.update(test_audio)
    splits = plan_splits(rows, test_rows, args.borrow)
    empty = [s for s in SPLITS if not splits[s]]
    if empty:
        raise SystemExit(f"no clips for {empty}: tiny-voca needs all three splits (use --borrow for a tiny set)")

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.parquet"):
        old.unlink()
    files = {s: write_split(args.out, s, splits[s], audio, args.per_file) for s in SPLITS}
    revision = dataset_revision(manifest)
    (args.out / "config.json").write_text(json.dumps({"speakers": [SPEAKER]}) + "\n")
    script = args.out / "run0.sh"
    script.write_text(run0_script(revision))
    script.chmod(0o755)
    (args.out / "merge_features.py").write_text(MERGE)
    info = {
        "set": str(args.set.resolve()),
        "test_set": str(args.test_set.resolve()) if args.test_set else None,
        "dataset_revision": revision,
        "borrow": args.borrow,
        "speaker": SPEAKER,
        "sample_rate": SAMPLE_RATE,
        "tiny_voca": {"commit": TINY_VOCA_COMMIT, "hf_revision": TINY_VOCA_HF_REVISION, "dizione": DIZIONE},
        "train": TRAIN,
        "files": files,
        "clips": {s: len(splits[s]) for s in SPLITS},
        "hours": {s: round(sum(len(audio[r["id"]]) for r in splits[s]) / SAMPLE_RATE / 3600, 4) for s in SPLITS},
    }
    (args.out / "inputs.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({k: info[k] for k in ("dataset_revision", "clips", "hours")}))


if __name__ == "__main__":
    main()
