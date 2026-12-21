#!/bin/bash
# Arm 39 (issues #143 and #183): a fine-tune of arm 37 at step 70,000 on full-015-george (full-014-george and the
# intonation texts of #183), with the recipe of arm 38 (--short-windows) and a critic of pitch contours
# (--prosody-critic 1). Arm 37's per-frame L1 pitch loss gives early, slow moves at phrase ends (a step of
# 1.7 semitones per frame against the teacher's 4.5, the peak 33 ms early at a statement end, 56 ms at a
# question end); the critic punishes that glide.
#   bash scripts/arm39.sh <set folder> <arm 37 milestone> <run folder> <log>
# After the run, scripts/pitch_kinds.py writes the pitch table of each milestone to <run folder>/kinds.txt.
# The log ends with "ARM39 DONE" or "ARM39 FAILED". The run resumes from its own checkpoints: run the same
# command again after a stop.
# STEPS: 200000 (the default). This is the step of the release v0.0.1-george: the later milestones sound worse.
set -uo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm39.sh <set folder> <arm 37 milestone> <run folder> <log>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
LOG=$(realpath -m "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT"
cd "$HERE"
PYTHONUNBUFFERED=1 $PY -m aula_voice.train --data "$SET" --out "$OUT" --steps "${STEPS:-200000}" \
  --precision "${PRECISION:-fp16}" --device cuda --latest-every 1000 --milestone-every 5000 --sample-every 10000 \
  --save-minutes 10 --init-from "$INIT" \
  --pitch-labels exact --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2 \
  --teacher-hold 0 --teacher-ramp 1 --gan-start 0 --short-windows --prosody-critic "${PROSODY_CRITIC:-1}" >> "$LOG" 2>&1
status=$?
for milestone in "$INIT" "$OUT"/milestone-*.pt; do
  PYTHONPATH=src $PY scripts/pitch_kinds.py "$milestone" "$SET" 2>/dev/null | grep -v '^{' >> "$OUT/kinds.txt"
done
if [ $status -eq 0 ]; then echo "ARM39 DONE" >> "$LOG"; else echo "ARM39 FAILED" >> "$LOG"; fi
