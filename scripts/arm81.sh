#!/bin/bash
# Arm 81: the head of George (arm 44 at step 5,000, the weights of v0.0.4-george and v0.0.5-george) learns the rule
# envelope_movement 3.5 of v0.0.5-george from the voice's own output (aula_voice.learn_rule).
#   bash scripts/arm81.sh <set folder> <arm 44 milestone> <run folder>
# It needs about 5 GB on the GPU and the CUDA build of torch. Run the same command again to resume.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm81.sh <set folder> <arm 44 milestone> <run folder>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
cd "$(dirname "$0")/.."
exec "${PY:-.venv/bin/python}" -m aula_voice.learn_rule --data "$SET" --init-from "$INIT" --rule 3.5 --out "$OUT" --steps "${STEPS:-5000}"
