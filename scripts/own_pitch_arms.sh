#!/bin/bash
# The arms of issues #117 and #120: fine-tunes of arm 23 at 250k (v0.2.4) that fix the clicks at voiced onsets.
# The exact commands of the runs, in order. Each arm writes to $RUNS/<arm>; the data sets are in $SETS.
#
# - Arm 29 (#117, v0.2.5 at 40k): the pitch error counts fully within 2 frames of each voicing change
#   (--pitch-edge-frames 2). The head still trains on the labels.
# - Data (#120): Kokoro makes each clip of full-013 again on the pitch and voicing that a student predicts
#   (aula_voice.data.ownpitch). condition.npy keeps that hard prosody.
# - Arm 30 (#120): from 23 @ 250k on the data made from 23 @ 250k. Only the acoustic stack and the head
#   train (--freeze-predictors), on the stored condition (--stored-condition).
# - Arm 31 (#120): the recipe of arm 30, from 29 @ 40k on the data made from 29 @ 40k.
#
# Usage: bash scripts/own_pitch_arms.sh {29|data23|30|data29|31}
# Settings (environment): SETS (data/sets), RUNS (runs), KOKORO (data/kokoro), PRECISION (fp16 on the 2070,
# bf16 on a 4090), GROUP (gpu), INIT23 (23 @ 250k milestone), INIT29 (29 @ 40k milestone).
set -euo pipefail
UV="uv run --frozen --no-default-groups --group ${GROUP:-gpu}"   # the CUDA build of torch (pyproject.toml); GROUP=gpu-cu12 for an older driver
SETS=${SETS:-data/sets}; RUNS=${RUNS:-runs}; KOKORO=${KOKORO:-data/kokoro}; PRECISION=${PRECISION:-fp16}
INIT23=${INIT23:-$RUNS/pods/23-src-aperiodic-limit5k/milestone-00250000.pt}
INIT29=${INIT29:-$RUNS/pods/29-pitch-edge/milestone-00040000.pt}
SET=$SETS/full-013-kokoro-f0-phonevoice-durfix-short
ARM23="--pitch-labels kokoro --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic --harmonic-limit 0.2083"
COMMON="--precision $PRECISION --latest-every 1000 --milestone-every 5000 --save-minutes 60"
train() { PYTHONUNBUFFERED=1 $UV python -m aula_voice.pretrain "$@" >> "${OUT}/train.log" 2>&1; }
case "${1:?usage: bash scripts/own_pitch_arms.sh {29|data23|30|data29|31}}" in
  29) OUT=$RUNS/29-pitch-edge; mkdir -p $OUT
      train --data $SET --out $OUT --init-from $INIT23 --steps 50000 $COMMON $ARM23 \
        --pitch-edge-frames 2 --teacher-hold 0 --teacher-ramp 1 ;;
  data23) $UV python -m aula_voice.data.ownpitch $SET $SETS/full-013-ownpitch-23 --checkpoint $INIT23 --kokoro-dir $KOKORO ;;
  30) OUT=$RUNS/30-own-pitch-teacher; mkdir -p $OUT
      train --data $SETS/full-013-ownpitch-23 --out $OUT --init-from $INIT23 --steps 50000 $COMMON $ARM23 \
        --stored-condition --freeze-predictors ;;
  data29) $UV python -m aula_voice.data.ownpitch $SET $SETS/full-013-ownpitch-29 --checkpoint $INIT29 --kokoro-dir $KOKORO ;;
  31) OUT=$RUNS/31-own-pitch-29-frozen; mkdir -p $OUT
      train --data $SETS/full-013-ownpitch-29 --out $OUT --init-from $INIT29 --steps 50000 $COMMON $ARM23 \
        --stored-condition --freeze-predictors ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
