#!/bin/bash
# Arm 40 (issue #143): does text context fix the build-up at a phrase end? A fine-tune of arm 39 at step
# 15,000 (the George base) on full-015-george with arm 39's recipe, plus Kokoro's frozen PL-BERT as a context
# encoder (--context). Only the text side and the prosody train (--freeze-acoustic).
#   bash scripts/arm40.sh <set folder> <arm 39 milestone> <run folder> <log>
# The log ends with "ARM40 DONE" or "ARM40 FAILED". The run resumes from its own checkpoints.
set -uo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm40.sh <set folder> <arm 39 milestone> <run folder> <log>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
LOG=$(realpath -m "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"
cd "$HERE"
PYTHONUNBUFFERED=1 $PY -m aula_voice.train --data "$SET" --out "$OUT" --steps "${STEPS:-10000}" \
  --precision "${PRECISION:-fp16}" --device cuda --latest-every 1000 --milestone-every "${MILESTONE_EVERY:-1000}" \
  --sample-every 100000 --no-export-check --save-minutes 10 --init-from "$INIT" ${KOKORO:+--kokoro "$KOKORO"} \
  --pitch-labels exact --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2 \
  --teacher-hold 0 --teacher-ramp 1 --gan-start 0 --short-windows --prosody-critic 1 \
  --context --freeze-acoustic >> "$LOG" 2>&1
status=$?
if [ $status -eq 0 ]; then echo "ARM40 DONE" >> "$LOG"; else echo "ARM40 FAILED" >> "$LOG"; fi
