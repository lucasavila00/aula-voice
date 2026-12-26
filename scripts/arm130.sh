#!/bin/bash
# The sound part of v0.0.9-george (acoustic stack and head, no Vocos in the voice) with the training recipe of Vocos (issue #230):
# its mel loss, its critics (public weights, aula_voice.critics) and its optimizer. arm130.sh <steps> <milestone every>
# Start it again with the same command to go on from latest.pt (each 1,000 steps). SIGTERM saves, then stops.
# The critics train alone for the first 500 steps. The rate is constant: that of Vocos falls over a million steps.
set -eu
R=/home/lucas/fluff/aula-voice/runs; O=$R/130-vocos-recipe; cd /home/lucas/fluff/aula-voice-pool/1
exec 9>$O/lock; flock -n 9 || { echo "it runs already"; exit 1; }
OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 exec .venv/bin/python -m aula_voice.train \
  --data /home/lucas/fluff/aula-voice/data/george/full-016-george-g2p --out ${OUT:-$O/train} --steps $1 --precision fp16 --device cuda \
  --init-from $R/89-george-durations/best.pt --head-only --sound-part --vocos-recipe --head convnext-src \
  --pitch-labels exact --source-phase seeded --source-aperiodic --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --unvoiced-noise 4000 --breath-noise \
  --learning-rate 2e-4 --warmup 1 --lr-half-life 1e12 --batch-frames 12800 --max-batch 16 --crop-samples 16384 --crops 1 --gan-start ${ALONE:-500} \
  --log-every ${LOG_EVERY:-50} --eval-every 1000 --sample-every 0 --no-export-check --latest-every 1000 --save-minutes 600 --keep 1 --milestone-every $2 >> ${LOG:-$O/train.log} 2>&1
