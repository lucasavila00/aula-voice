#!/bin/bash
# Arm 41: a fine-tune of arm 39 at step 200,000 (the release v0.0.1-george) with real noise above 4 kHz in the
# unvoiced frames (--unvoiced-noise 4000).
#   bash scripts/arm41.sh <set folder> <arm 39 milestone> <run folder> <log>
# The critics and the mel head go on from arm 39 (--init-critics, --gan-ramp 1): a fresh critic would disturb a
# trained sound. The optimizers start fresh, at a lower learning rate than the end of arm 39 (7.5e-5), which halves
# every 10,000 steps: the later milestones of arm 39 sound worse, so the sound must move only a little.
# STEPS: 50000 (the default). This is the step of the release v0.0.2-george.
# The run resumes from its own checkpoints: run the same command again after a stop.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm41.sh <set folder> <arm 39 milestone> <run folder> <log>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
LOG=$(realpath -m "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
cd "$HERE"
# expandable_segments: less memory lost to fragments (8 GB card, shared with the desktop).
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 exec ${PY:-.venv/bin/python} -m aula_voice.pretrain --data "$SET" --out "$OUT" --steps "${STEPS:-50000}" \
  --precision "${PRECISION:-fp16}" --device cuda --latest-every 1000 --milestone-every 5000 --sample-every 5000 \
  --save-minutes 10 --init-from "$INIT" --init-critics --no-export-check \
  --pitch-labels exact --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2 \
  --teacher-hold 0 --teacher-ramp 1 --gan-start 0 --gan-ramp 1 --short-windows --prosody-critic 1 \
  --unvoiced-noise 4000 --learning-rate 5e-5 --warmup 500 --lr-half-life 10000 >> "$LOG" 2>&1
