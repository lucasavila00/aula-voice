#!/bin/bash
# Arms 84 (George), 87 (Portuguese) and 88 (Spanish): the voice samples its pitch, its voicing and its energy. A new network
# takes the place of prosody_head; all other weights stay those of the checkpoint (arm 81, 82 or 83 at step 5,000).
#   bash scripts/arm84.sh <set folder> <checkpoint of the voice> <run folder> [more arguments of learn_flow]
# It needs about 6 GB on the GPU and the CUDA build of torch. Run the same command again to resume.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm84.sh <set folder> <checkpoint of the voice> <run folder>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
cd "$(dirname "$0")/.."
exec "${PY:-.venv/bin/python}" -m aula_voice.learn_flow --data "$SET" --init-from "$INIT" --out "$OUT" --steps "${STEPS:-60000}" "${@:4}"
