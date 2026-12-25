#!/bin/bash
# Arm 85: arm 84 trains on without the clips where a yes/no, a one-word or another question without a question word falls
# (aula_voice.questions, issue #184), so George raises these questions.
#   bash scripts/arm85.sh <set folder> <arm 84 milestone> <run folder>
# It needs about 6 GB on the GPU and the CUDA build of torch. Run the same command again to resume.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm85.sh <set folder> <arm 84 milestone> <run folder>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
cd "$(dirname "$0")/.."
exec "${PY:-.venv/bin/python}" -m aula_voice.learn_flow --data "$SET" --init-from "$INIT" --out "$OUT" \
  --steps "${STEPS:-20000}" --learning-rate 2.5e-4 --without-falling-questions
