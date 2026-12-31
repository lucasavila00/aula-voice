#!/bin/bash
# Arm 44: a fine-tune of arm 41 at step 50,000 (the release v0.0.2-george) that reads the phonemes of the neural G2P
# (docs/g2p.md, "A voice that reads it").
#   bash scripts/arm44.sh <set folder> <arm 41 milestone> <run folder> <log>
# The set is the one of `python -m aula_voice.data g2p`. The first start writes <run folder>/start.pt: arm 41 with a
# token table for the new symbols (aula_voice.g2p.start). The critics and the mel head go on from arm 41.
# The learning rate starts at 1.5e-4 and halves every 50,000 steps: the text encoder must learn new symbols, which the
# rate of arm 41 (5e-5, halved every 10,000 steps) is too small for, and at step 50,000 it is at 7.5e-5, the rate at
# which arm 39 ended.
# STEPS: 5000 (the default). This is the step of the release v0.0.3-george. To stop earlier: kill -TERM <pid> (it saves first).
# The run resumes from its own checkpoints: run the same command again after a stop.
# It does not start while another process uses the GPU. The environment must have the CUDA build of torch: see
# scripts/g2p_train.sh for the command.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm44.sh <set folder> <arm 41 milestone> <run folder> <log>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
LOG=$(realpath -m "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HERE/.venv/bin/python}
DEVICE=${DEVICE:-cuda}
cd "$HERE"

if [ "$DEVICE" = cuda ]; then
  busy=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader)
  if [ -n "$busy" ]; then
    echo "arm44: the GPU is in use. Start this again when that process has ended:" >&2
    echo "$busy" >&2
    exit 1
  fi
  if ! "$PY" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
    echo "arm44: torch in .venv does not see the GPU. Is it the CPU build? See scripts/g2p_train.sh." >&2
    exit 1
  fi
fi
if ! "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(not (m["complete"] and "g2p" in m["settings"]["text"]))' \
    "$SET/manifest.json"; then
  echo "arm44: $SET is not a complete set with the phonemes of the G2P (python -m aula_voice.data g2p)" >&2
  exit 1
fi
mkdir -p "$OUT"
[ -f "$OUT/start.pt" ] || "$PY" -m aula_voice.g2p.start "$INIT" "$OUT/start.pt"
echo "arm44: the log is $LOG"
# expandable_segments: less memory lost to fragments (8 GB card, shared with the desktop).
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 exec "$PY" -m aula_voice.pretrain --data "$SET" --out "$OUT" --steps "${STEPS:-5000}" \
  --precision "${PRECISION:-fp16}" --device "$DEVICE" --latest-every 1000 --milestone-every 5000 --sample-every 5000 \
  --save-minutes 10 --init-from "$OUT/start.pt" --init-critics --no-export-check \
  --pitch-labels exact --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2 \
  --teacher-hold 0 --teacher-ramp 1 --gan-start 0 --gan-ramp 1 --short-windows --prosody-critic 1 \
  --unvoiced-noise 4000 --learning-rate 1.5e-4 --warmup 1000 --lr-half-life 50000 >> "$LOG" 2>&1
