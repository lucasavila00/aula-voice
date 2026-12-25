#!/bin/bash
# Arm 76: a fine-tune of arm 44 at step 5,000 (the weights of the releases v0.0.3-george to v0.0.5-george) that learns
# what two rules of the release do after training, so that the model that trains is the model that ships:
#   --breath-noise     a breath is noise only, in training too (v0.0.4-george has it without training)
#   --movement-loss 3  the fast movement of the envelope is as large as the teacher's (the rule envelope_movement of
#                      v0.0.5-george makes it larger after the head; training has that rule off)
#   bash scripts/arm76.sh <set folder> <arm 44 milestone> <run folder> <log>
# The data and all other flags are those of arm 44 (scripts/arm44.sh). The critics and the mel head go on.
# MORE: 0 (the default) is the teacher's movement as the goal (--movement-more). scripts/arm77.sh has a larger goal.
# STEPS: 20000 (the default). To stop earlier: kill -TERM <pid> (it saves first).
# The run resumes from its own checkpoints: run the same command again after a stop.
# It does not start while another process uses the GPU. The environment must have the CUDA build of torch: see
# scripts/g2p_train.sh for the command.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm76.sh <set folder> <arm 44 milestone> <run folder> <log>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
LOG=$(realpath -m "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HERE/.venv/bin/python}
cd "$HERE"

busy=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader)
if [ -n "$busy" ]; then
  echo "arm76: the GPU is in use. Start this again when that process has ended:" >&2
  echo "$busy" >&2
  exit 1
fi
mkdir -p "$OUT"
echo "arm76: the log is $LOG"
# expandable_segments: less memory lost to fragments (8 GB card, shared with the desktop).
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 exec "$PY" -m aula_voice.train --data "$SET" --out "$OUT" --steps "${STEPS:-20000}" \
  --precision fp16 --device cuda --latest-every 1000 --milestone-every 5000 --sample-every 5000 --save-minutes 10 \
  --init-from "$INIT" --init-critics --no-export-check \
  --pitch-labels exact --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2 \
  --teacher-hold 0 --teacher-ramp 1 --gan-start 0 --gan-ramp 1 --short-windows --prosody-critic 1 \
  --unvoiced-noise 4000 --breath-noise --movement-loss "${MOVEMENT:-3}" --movement-more "${MORE:-0}" \
  --learning-rate 1.5e-4 --warmup "${WARMUP:-1000}" --lr-half-life 50000 --eval-every "${EVAL:-2000}" >> "$LOG" 2>&1
