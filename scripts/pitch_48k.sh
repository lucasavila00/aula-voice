#!/bin/bash
# George's network of the pitch learns the levels of the highs of a voice at 48 kHz (docs/model.md, "The training at 48 kHz").
#   bash scripts/pitch_48k.sh <run folder> <24 kHz checkpoint of learn_reading> <its --text-states folder> <48 kHz set> [steps]
# The text part and the lengths stay as they are. The same command resumes, with the same set.
set -euo pipefail
OUT=$(realpath -m "${1:?usage: bash scripts/pitch_48k.sh <run folder> <24 kHz checkpoint> <text states> <48 kHz set> [steps]}")
VOICE=$(realpath "$2"); STATES=$(realpath "$3"); SET=$(realpath "$4"); STEPS=${5:-10000}
HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE"
PY=${PY:-.venv/bin/python}
export PYTHONPATH="$HERE/src" PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$OUT"
[ -f "$OUT/start.pt" ] || "$PY" -m aula_voice.to_48k voice --init-from "$VOICE" --out "$OUT/start.pt"
"$PY" -m aula_voice.learn_reading --only-pitch --data "$SET" --init-from "$OUT/start.pt" --text-states "$STATES" --out "$OUT/train" \
  --steps "$STEPS" --learning-rate 5e-4 ${MORE:-}
echo "PITCH DONE $(date '+%F %T')"
