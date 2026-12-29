#!/bin/bash
# George's teacher speaks the texts of a 24 kHz set again, stored at 48 kHz (scripts/set_48k.py says how the new set is made).
#   bash scripts/george_48k.sh check  <work folder> <Ming folder of setup_ming.sh> <24 kHz set>
#   bash scripts/george_48k.sh render <work folder> <Ming folder> <24 kHz set>
#   bash scripts/george_48k.sh set    <work folder> <Ming folder> <24 kHz set> <48 kHz set> [cuda or cpu]
# `check` speaks 25 texts and compares them with the stored clips. `render` speaks them all: each finished shard of 256 clips is a line of the log, with
# the clips, the seconds of speech for each second of work (`audio_per_work`) and the hours left (`eta_h`). `set` makes the set from the shards
# that are finished, also while `render` runs. Each step resumes after a stop: run the same command again. A stop of the render loses one batch.
# DATA is the data folder with RMVPE, and BATCH the texts of the teacher at one time.
set -euo pipefail
STEP=${1:?usage: bash scripts/george_48k.sh check|render|set <work> <ming> <24 kHz set> [<48 kHz set>] [cuda|cpu]}
W=$(realpath -m "$2"); M=$(realpath "$3"); BASE=$(realpath "$4")
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HERE/.venv/bin/python}
export MING_DTYPE=fp32 PYTHONUNBUFFERED=1 PYTHONPATH="$HERE/src" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$W"
[ -f "$W/check.jsonl" ] || "$PY" "$HERE/scripts/set_48k.py" texts --base "$BASE" --work "$W"
speak() {
  "$M/venv/bin/python" "$HERE/src/aula_voice/data/ming.py" --texts "$W/$1.jsonl" --out "$W/$2" --ming-code "$M/code" --ming-weights "$M/weights" \
    --batch "${BATCH:-25}" 2>&1 | { grep --line-buffered -v "INFO\|it/s\]\|it\]$" || true; }
}
case $STEP in
  check) speak check render-check; "$PY" "$HERE/scripts/set_48k.py" check --base "$BASE" --work "$W" ;;
  render) speak texts render; echo "RENDER DONE $(date '+%F %T')" ;;
  set) "$PY" "$HERE/scripts/set_48k.py" make --base "$BASE" --work "$W" --out "$(realpath -m "$5")" --device "${6:-cuda}" --rmvpe "${DATA:-$HERE/data}/rmvpe" ;;
esac
