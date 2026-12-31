#!/bin/bash
# Arm 37 (issue #143): a new run from step 0 on the George set (full-014-george), with the recipe of the
# base of v0.2.10 (arm 34: head window 600, source limit 2.5 kHz), not its fine-tunes (no
# --stored-condition, no --freeze-predictors, no --source-fade).
#   bash scripts/arm37.sh <set folder> <run folder>
# PRECISION: fp16 (the default; the RTX 2070 and the 4090) or bf16. STEPS: 300000 (the default).
# The teacher forcing keeps its defaults (hold 3,000, ramp 7,000), as in runs 5 and 6, which started from
# step 0: arm 34's "--teacher-hold 0 --teacher-ramp 1" were for fine-tunes of a trained model.
# The run resumes from its own checkpoints: run the same command again after a stop.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm37.sh <set folder> <run folder>}")
OUT=$(realpath -m "${2:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
cd "$HERE"
PYTHONUNBUFFERED=1 ${PY:-.venv/bin/python} -m aula_voice.pretrain --data "$SET" --out "$OUT" --steps "${STEPS:-300000}" \
  --precision "${PRECISION:-fp16}" --device cuda --latest-every 1000 --milestone-every 5000 --save-minutes 10 \
  --pitch-labels exact --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --head-fft 600 --pitch-edge-frames 2 >> "$OUT/train.log" 2>&1
