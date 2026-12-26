#!/bin/bash
# The training of issue #230: George's sound part (acoustic stack and head of v0.0.9-george) and Vocos as one model, with the critics,
# on the teacher's recordings. train.sh [steps, default 20000]. Start it again with the same command to go on from the last checkpoint
# (latest.pt, each 1,000 steps). A larger number of steps goes on too: no schedule depends on it. SIGTERM saves, then stops.
# The recipe is George's own (runs 44 and 81: rate, weights, critics); the start is his weights, and the public ones of Vocos.
# milestone-*.pt (each 5,000 steps) are never deleted. The run stops by itself only for a loss that is not a number.
set -eu
R=/home/lucas/fluff/aula-voice/runs; O=$R/120-one-sound-part; cd /home/lucas/fluff/aula-voice-pool/1
exec 9>$O/lock; flock -n 9 || { echo "it runs already"; exit 1; }
OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 exec .venv/bin/python -m aula_voice.train \
  --data /home/lucas/fluff/aula-voice/data/george/full-016-george-g2p --out ${OUT:-$O/train} --steps ${1:-20000} --precision fp16 --device cuda \
  --init-from $R/89-george-durations/best.pt --critics-from $R/95-trials/arm44.pt --head-only --sound-part --head convnext-vocos \
  --pitch-labels exact --source-phase seeded --source-aperiodic --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --unvoiced-noise 4000 --breath-noise \
  --learning-rate 1.5e-4 --warmup 1000 --lr-half-life 50000 --batch-frames 12800 --max-batch 16 --crop-samples 8192 --crops 2 \
  --gan-start 0 --gan-ramp 1 --gan-ratio 0.7 --phase-loss 2.0 --short-windows \
  --log-every 50 --eval-every 1000 --sample-every 0 --no-export-check --latest-every 1000 --save-minutes 60 --keep 1 --milestone-every 5000 >> ${LOG:-$O/train.log} 2>&1
