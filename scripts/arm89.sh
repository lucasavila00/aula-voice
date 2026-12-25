#!/bin/bash
# Arms 89 (George), 90 (Portuguese) and 91 (Spanish): the voice samples the length of each token (issue #224). A new network takes
# the place of the duration predictor; all other weights stay those of the checkpoint (arm 84, 87 or 88 at step 60,000).
#   bash scripts/arm89.sh <set folder> <checkpoint of the voice> <run folder> [flags of learn_flow]
# It needs about 1.5 GB on the GPU and the CUDA build of torch. Run the same command again to resume. The voice is best.pt.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm89.sh <set folder> <checkpoint of the voice> <run folder> [flags of learn_flow]}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
cd "$(dirname "$0")/.."
exec "${PY:-.venv/bin/python}" -m aula_voice.learn_flow --what durations --data "$SET" --init-from "$INIT" --out "$OUT" \
  --steps "${STEPS:-20000}" --batch-clips 256 --eval-every 500 "${@:4}"
