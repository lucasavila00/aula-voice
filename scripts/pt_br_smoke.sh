#!/usr/bin/env bash
# Step 5 for Portuguese (issue #167): a smoke run on the RTX 2070, fp16, up to 200,000 steps (stop it by hand).
# Milestones every 10,000 steps (disk). Running it again resumes from the last checkpoint.
#
# Language choice: the VOICE_LANGUAGE environment variable, as in pt_br_step4.sh. Unset it is
# pt-BR. For Spanish: VOICE_LANGUAGE=es-419 scripts/pt_br_smoke.sh (set es-419-001...,
# runs/es-419-smoke).
set -euo pipefail
cd "$(dirname "$0")/.."

VOICE_LANGUAGE="${VOICE_LANGUAGE:-pt-BR}"
case "$VOICE_LANGUAGE" in
  pt-BR)
    SET=data/sets/pt-br-001-kokoro-f0-phonevoice-durfix
    OUT=runs/pt-br-smoke
    ;;
  es-419)
    SET=data/sets/es-419-001-kokoro-f0-phonevoice-durfix
    OUT=runs/es-419-smoke
    ;;
  *)
    echo "VOICE_LANGUAGE must be pt-BR or es-419, not $VOICE_LANGUAGE" >&2
    exit 2
    ;;
esac

MAIN="--pitch-labels kokoro --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 \
  --source-aperiodic --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2"
mkdir -p "$OUT"
PYTHONUNBUFFERED=1 uv run --frozen --no-default-groups --group gpu python -m aula_voice.train \
  --data "$SET" --out "$OUT" --steps 200000 --precision fp16 \
  --latest-every 1000 --milestone-every 10000 --save-minutes 10 $MAIN >> "$OUT/train.log" 2>&1
