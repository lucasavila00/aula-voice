#!/bin/bash
# Arm 132 (George): the acoustic stack and the head train on with the mel loss of Vocos and the critics of Vocos and BigVGAN v2;
# all other weights stay those of the checkpoint (arm 89 at step 10,000).
#   bash scripts/arm132.sh <set folder> <checkpoint of the voice> <run folder> [more arguments of aula_voice.pretrain]
# It needs an 8 GB GPU and the CUDA build of torch. The first run downloads the critics (1.4 GB for those of BigVGAN).
# Run the same command again to resume. The critics train alone for the first 500 steps. The rate is constant.
# The critic weights are measured: with them, the push of both sets together on the voice is as strong as the push of Vocos's
# critics alone beside the same mel loss.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm132.sh <set folder> <checkpoint of the voice> <run folder>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
cd "$(dirname "$0")/.."
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec "${PY:-.venv/bin/python}" -m aula_voice.pretrain --data "$SET" --init-from "$INIT" --out "$OUT" --steps "${STEPS:-10000}" \
  --precision fp16 --sound-part --critic-weights 0.641 1.3051 --gan-start 500 \
  --head convnext-src --pitch-labels exact --source-phase seeded --source-aperiodic --harmonic-limit 0.1042 --source-fade 1 \
  --head-fft 600 --unvoiced-noise 4000 --breath-noise \
  --learning-rate 2e-4 --warmup 1 --lr-half-life 1e12 --batch-frames 12800 --max-batch 16 --crop-samples 16384 --crops 1 \
  --eval-every 1000 --sample-every 0 --no-export-check --latest-every 1000 --save-minutes 600 --keep 1 --milestone-every 5000 "${@:4}"
