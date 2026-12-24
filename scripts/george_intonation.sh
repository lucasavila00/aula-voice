#!/bin/bash
# The intonation texts of issue #183 spoken by Ming-3.0-tts UK_George, joined to full-014-george: full-015-george.
#   bash scripts/george_intonation.sh <work folder> <Ming folder of setup_ming.sh> <aula clone at the test-set commit> <g2p.safetensors>
# The work folder holds train.jsonl, short.jsonl (the texts of full-014-george) and full-014-george. The step
# writes intonation.jsonl (scripts/intonation_texts.py), renders it (ming.py), makes its set (build,
# with the rules of the short set: no length floor, a text of 2 words or fewer heard exactly), joins it to
# full-014-george (merge), packs full-015-george.tar and uploads it and the render to new R2 paths
# (rclone copy --ignore-existing: never overwrite). Every step resumes after a stop: run the same command again.
# MING_DTYPE: fp32 on the RTX 2070 (fp16 gives NaN), the default here. The log ends with GEORGE015 DONE.
set -euo pipefail
W=$(realpath "${1:?usage: bash scripts/george_intonation.sh <work folder> <ming folder> <aula clone> <g2p.safetensors>}")
M=$(realpath "${2:?}")
AULA=$(realpath "${3:?}")
G2P=$(realpath "${4:?}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
export MING_DTYPE=${MING_DTYPE:-fp32} PYTHONUNBUFFERED=1 PYTHONPATH="$HERE/src"
PY=${PY:-$HERE/.venv/bin/python}; RMVPE=${RMVPE:-$HERE/data/rmvpe}
R2=${R2:-r2:aula-voice/sets}
log() { echo "$1 $(date '+%F %T')"; }
trap 'echo "GEORGE015 FAILED (exit $?) $(date "+%F %T")"' ERR
cd "$HERE"
[ -f "$W/intonation.jsonl" ] || "$PY" scripts/intonation_texts.py --aula "$AULA" --base "$W/train.jsonl" "$W/short.jsonl" \
  --out "$W/intonation.jsonl"
log "RENDER intonation"
"$M/venv/bin/python" "$HERE/src/aula_voice/data/ming.py" --texts "$W/intonation.jsonl" --out "$W/render-intonation" \
  --ming-code "$M/code" --ming-weights "$M/weights" 2>&1 | { grep --line-buffered -v "INFO\|it/s\]\|it\]$" || true; }
log "RENDER_DONE"
"$PY" -m aula_voice.data build --g2p "$G2P" --render "$W/render-intonation" --texts "$W/intonation.jsonl" --aula "$AULA" \
  --out "$W/intonation-015-george" --min-seconds 0 --max-seconds 20 --exact-words 2 --device cuda --rmvpe "$RMVPE"
"$PY" -m aula_voice.data merge --set "$W/full-014-george" --part "$W/intonation-015-george" --out "$W/full-015-george"
log "PACK"
cd "$W"
for name in full-015-george render-intonation; do
  if [ ! -f "$name.tar.sha256" ]; then
    tar -cf "$name.tar" --dereference "$name"
    sha256sum "$name.tar" > "$name.tar.sha256"
  fi
done
log "UPLOAD"
rclone copy --ignore-existing "$W/" "$R2/" --include "full-015-george.tar" --include "full-015-george.tar.sha256"
rclone copy --ignore-existing "$W/" "$R2/george-render/" --include "render-intonation.tar" --include "render-intonation.tar.sha256"
echo "GEORGE015 DONE $R2/full-015-george.tar $(date '+%F %T')"
