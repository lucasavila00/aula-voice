#!/bin/bash
# Arm 84: George samples his pitch, his voicing and his energy (issue #184). A new network takes the place of prosody_head;
# all other weights stay those of v0.0.7-george (arm 81 at step 5,000). Its step 60,000 is v0.0.8-george.
#   bash scripts/arm84.sh <set folder> <arm 81 milestone> <run folder>
# It needs about 6 GB on the GPU and the CUDA build of torch. Run the same command again to resume.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm84.sh <set folder> <arm 81 milestone> <run folder>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
cd "$(dirname "$0")/.."
exec "${PY:-.venv/bin/python}" -m aula_voice.learn_flow --data "$SET" --init-from "$INIT" --out "$OUT" --steps "${STEPS:-60000}"
