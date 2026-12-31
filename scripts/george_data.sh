#!/bin/bash
# The data job of issue #143: the texts of full-013 spoken by Ming-3.0-tts UK_George, with the time of each sound and the labels.
#   bash scripts/george_data.sh <work folder> <Ming folder of setup_ming.sh> <aula clone at the test-set commit> <g2p.safetensors>
# The work folder must hold train.jsonl (the texts of full-012: the first 55 shards, 14,080 texts, of
# data/texts/train.jsonl) and short.jsonl (data/texts/short.jsonl). Every step resumes after a stop:
# run the same command again. MING_DTYPE: bf16 (the default, a GPU of compute capability 8 or more) or
# fp32 (the RTX 2070: fp16 gives NaN). DEVICE: cuda (the default) or cpu.
# Steps: render the two lists (ming.py), make the two sets (build), join them (merge).
# The result is <work folder>/full-014-george (and its tar).
set -euo pipefail
W=$(realpath "${1:?usage: bash scripts/george_data.sh <work folder> <ming folder> <aula clone> <g2p.safetensors>}")
M=$(realpath "${2:?}")
AULA=$(realpath "${3:?}")
G2P=$(realpath "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
export MING_DTYPE=${MING_DTYPE:-bf16} PYTHONUNBUFFERED=1 PYTHONPATH="$HERE/src"
DEVICE=${DEVICE:-cuda}
PY=${PY:-$HERE/.venv/bin/python}; RMVPE=${RMVPE:-$HERE/data/rmvpe}
CODE=${MING_CODE:-$M/code}; WEIGHTS=${MING_WEIGHTS:-$M/weights}; MPY=${MING_PY:-$M/venv/bin/python}
log() { echo "$1 $(date +%T)"; }
for part in train short; do
  log "RENDER $part"
  "$MPY" "$HERE/src/aula_voice/data/ming.py" --texts "$W/$part.jsonl" --out "$W/render-$part" \
    --ming-code "$CODE" --ming-weights "$WEIGHTS" 2>&1 | { grep --line-buffered -v "INFO\|it/s\]\|it\]$" || true; }
done
log "RENDER_DONE"
cd "$HERE"
"$PY" -m aula_voice.data build --g2p "$G2P" --render "$W/render-train" --texts "$W/train.jsonl" --aula "$AULA" \
  --out "$W/full-014-george-base" --max-seconds 20 --device "$DEVICE" --rmvpe "$RMVPE"
"$PY" -m aula_voice.data build --g2p "$G2P" --render "$W/render-short" --texts "$W/short.jsonl" --aula "$AULA" \
  --out "$W/short-014-george" --min-seconds 0 --max-seconds 20 --exact-words 2 --device "$DEVICE" \
  --rmvpe "$RMVPE"
"$PY" -m aula_voice.data merge --set "$W/full-014-george-base" --part "$W/short-014-george" --out "$W/full-014-george"
log "GEORGE_DATA_DONE"
