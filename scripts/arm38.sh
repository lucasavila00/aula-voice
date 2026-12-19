#!/bin/bash
# Arm 38 (issue #143): a fine-tune of arm 37 at step 70,000 (George, full-014-george) with --short-windows:
# STFT terms at 128/32 and 256/64, a phase term at 256/64 and a critic at 256/64, so the loss sees the
# edges of a few ms that arm 37 blurs (voiced offsets, 3-8 kHz: 23.5 ms against the teacher's 15.2 ms).
# The recipe of arm 37 (#167), with the fine-tune settings of arm 34 (teacher forcing off from the start)
# and the adversarial phase from step 0 (the critics start new; the ramp is 3,000 steps).
#   bash scripts/arm38.sh <set folder> <arm 37 milestone> <run folder> <log>
# The log ends with "ARM38 DONE" or "ARM38 FAILED". The run resumes from its own checkpoints: run the same
# command again after a stop.
set -uo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm38.sh <set folder> <arm 37 milestone> <run folder> <log>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
LOG=$(realpath -m "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
cd "$HERE"
PYTHONUNBUFFERED=1 ${PY:-.venv/bin/python} -m aula_voice.train --data "$SET" --out "$OUT" --steps "${STEPS:-40000}" \
  --precision "${PRECISION:-fp16}" --device cuda --latest-every 1000 --milestone-every 10000 --sample-every 10000 \
  --save-minutes 10 --init-from "$INIT" \
  --pitch-labels exact --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2 \
  --teacher-hold 0 --teacher-ramp 1 --gan-start 0 --short-windows >> "$LOG" 2>&1
if [ $? -eq 0 ]; then echo "ARM38 DONE" >> "$LOG"; else echo "ARM38 FAILED" >> "$LOG"; fi
