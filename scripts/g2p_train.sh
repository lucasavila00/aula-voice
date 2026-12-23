#!/bin/bash
# The full training of a G2P (docs/g2p.md) on the local RTX 2070. DATA and OUT choose the language.
#   bash scripts/g2p_train.sh
# It does not start while another training uses the GPU. The run resumes from its own checkpoints: run the same
# command again after a stop. To stop it: kill -TERM <pid> (it saves first).
# It calls .venv/bin/python, never `uv run`: `uv run` and `uv sync` put the CPU build of torch back. This makes the
# environment again, from the local cache when it has the files:
#   uv sync --locked --no-default-groups --group gpu --group dev --group label
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
ROOT=${ROOT:-$HOME/fluff/aula-voice}
DATA=${DATA:-$ROOT/data/g2p-45/en-GB}
OUT=${OUT:-$ROOT/runs/45-g2p-en}
LOG=${LOG:-$OUT.log}
PY=$HERE/.venv/bin/python
cd "$HERE"

busy=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader)
if [ -n "$busy" ]; then
  echo "g2p_train: the GPU is in use. Start this again when that process has ended:" >&2
  echo "$busy" >&2
  exit 1
fi
if [ ! -f "$DATA/manifest.json" ]; then
  echo "g2p_train: no data in $DATA. Make it with: $PY -m aula_voice.g2p.data (docs/g2p.md)" >&2
  exit 1
fi
if ! $PY -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
  echo "g2p_train: torch in .venv does not see the GPU. Is it the CPU build? See the top of this script." >&2
  exit 1
fi
mkdir -p "$OUT"
echo "g2p_train: the log is $LOG, the errors are in $OUT/metrics.jsonl"
# expandable_segments: less memory lost to fragments (8 GB card, shared with the desktop).
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 exec "$PY" -m aula_voice.g2p.train \
  --data "$DATA" --out "$OUT" --steps "${STEPS:-40000}" --precision fp16 --device cuda "$@" >> "$LOG" 2>&1
