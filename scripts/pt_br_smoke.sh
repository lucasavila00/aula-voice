#!/usr/bin/env bash
# Step 5 of issue #167 for Portuguese: a smoke run on the RTX 2070, fp16, up to 200,000 steps (stop it by hand).
# Milestones every 10,000 steps (disk). Running it again resumes from the last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
SET=data/sets/pt-br-001-kokoro-f0-phonevoice-durfix
MAIN="--pitch-labels kokoro --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 \
  --source-aperiodic --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2"
PYTHONUNBUFFERED=1 uv run --frozen --no-default-groups --group gpu python -m aula_voice.train \
  --data "$SET" --out runs/pt-br-smoke --steps 200000 --precision fp16 \
  --latest-every 1000 --milestone-every 10000 --save-minutes 10 $MAIN >> runs/pt-br-smoke/train.log 2>&1
