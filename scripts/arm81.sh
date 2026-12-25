#!/bin/bash
# Arm 81: the head of George (arm 44 at step 5,000, the weights of v0.0.5-george) learns the rule of
# v0.0.5-george, 3.5 dB, from the voice's own output (aula_voice.learn_rule). Its step 5,000 is v0.0.6-george.
#   bash scripts/arm81.sh <set folder> <milestone of the voice> <run folder>
# Arms 82 (Portuguese, from arm 48 at step 10,000) and 83 (Spanish, from arm 49 at step 10,000) are this script with their own files.
# It needs 5 to 7 GB on the GPU and the CUDA build of torch. Run the same command again to resume.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm81.sh <set folder> <milestone of the voice> <run folder>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
cd "$(dirname "$0")/.."
exec "${PY:-.venv/bin/python}" -m aula_voice.learn_rule --data "$SET" --init-from "$INIT" --rule 3.5 --out "$OUT" --steps "${STEPS:-5000}"
