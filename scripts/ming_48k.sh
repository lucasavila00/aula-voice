#!/bin/bash
# The teacher Ming speaks the texts of a 24 kHz set, stored at 48 kHz (scripts/set_48k.py says how the new set is made). George is "en", and Jorge "es".
#   bash scripts/ming_48k.sh check  <en or es> <work folder> <Ming folder of setup_ming.sh> <24 kHz set>
#   bash scripts/ming_48k.sh render <en or es> <work folder> <Ming folder> <24 kHz set>
#   bash scripts/ming_48k.sh set    <en or es> <work folder> <Ming folder> <24 kHz set> <48 kHz set> [cuda or cpu]
# `check` speaks 25 texts and compares them with the stored clips, for a set that Ming spoke. `render` speaks them all: each finished shard of 256
# clips is a line of the log, with the clips, the seconds of speech for each second of work (`audio_per_work`) and the hours left (`eta_h`). `set`
# makes the set from the shards that are finished, also while `render` runs. Each step resumes after a stop: run the same command again. A stop of
# the render loses one batch.
# DATA is the data folder with RMVPE, BATCH the texts of the teacher at one time, G2P the g2p.safetensors when the base has none, and MORE the
# folder with the list of `set_48k.py add`: `render` speaks it after the first list, and `set` joins it.
set -euo pipefail
STEP=${1:?usage: bash scripts/ming_48k.sh check|render|set <en|es> <work> <ming> <24 kHz set> [<48 kHz set>] [cuda|cpu]}; LANGUAGE_ID=$2
W=$(realpath -m "$3"); M=$(realpath "$4"); BASE=$(realpath "$5")
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HERE/.venv/bin/python}
export MING_DTYPE=fp32 PYTHONUNBUFFERED=1 PYTHONPATH="$HERE/src" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$W"
[ -f "$W/texts.jsonl" ] || "$PY" "$HERE/scripts/set_48k.py" texts --base "$BASE" --work "$W"
speak() {
  "$M/venv/bin/python" "$HERE/src/aula_voice/data/ming.py" --language "$LANGUAGE_ID" --texts "$1" --out "$2" --ming-code "$M/code" \
    --ming-weights "$M/weights" --batch "${BATCH:-25}" 2>&1 | { grep --line-buffered -v "INFO\|it/s\]\|it\]$" || true; }
}
case $STEP in
  check) speak "$W/check.jsonl" "$W/render-check"; "$PY" "$HERE/scripts/set_48k.py" check --base "$BASE" --work "$W" ;;
  render)
    speak "$W/texts.jsonl" "$W/render"
    [ -z "${MORE:-}" ] || speak "$MORE/texts.jsonl" "$MORE/render"
    echo "RENDER DONE $(date '+%F %T')" ;;
  set) "$PY" "$HERE/scripts/set_48k.py" make --base "$BASE" --work "$W" ${MORE:+--work "$MORE"} --out "$(realpath -m "$6")" --device "${7:-cuda}" \
    --rmvpe "${DATA:-$HERE/data}/rmvpe" ${G2P:+--g2p "$G2P"} ;;
esac
