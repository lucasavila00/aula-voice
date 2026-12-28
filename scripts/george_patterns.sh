#!/bin/bash
# The sentence patterns that George's set almost never has, spoken by the teacher, checked and joined to the set of today: full-148-patterns.
#   bash scripts/george_patterns.sh <work folder> <Ming folder of setup_ming.sh> <aula clone at the test-set commit> <the set of today> <new set> [parts]
# The texts are texts/patterns.jsonl (scripts/pattern_texts.py). Part 1 is its first 1,792 texts, the largest gaps, and part 2 is the rest.
# [parts] is "1", or "1 2" (the default). Each step resumes after a stop: run the same command again. A stop of the render loses one batch.
# The data folder (RMVPE, the dictionary of the G2P) is DATA, data by default. The log ends with PATTERNS DONE.
set -euo pipefail
W=$(realpath -m "${1:?usage: bash scripts/george_patterns.sh <work> <ming> <aula> <base set> <new set> [parts]}")
M=$(realpath "$2"); AULA=$(realpath "$3"); BASE=$(realpath "$4"); OUT=$(realpath -m "$5"); PARTS=${6:-1 2}
HERE=$(cd "$(dirname "$0")/.." && pwd)
DATA=$(realpath "${DATA:-$HERE/data}"); PY=${PY:-$HERE/.venv/bin/python}; BATCH=${BATCH:-25}; FIRST=1792
export MING_DTYPE=fp32 PYTHONUNBUFFERED=1 PYTHONPATH="$HERE/src" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$W"
head -n $FIRST "$HERE/texts/patterns.jsonl" > "$W/texts-1.jsonl"
tail -n +$((FIRST + 1)) "$HERE/texts/patterns.jsonl" > "$W/texts-2.jsonl"
built=()
for part in $PARTS; do
  echo "RENDER $part $(date '+%F %T')"
  "$M/venv/bin/python" "$HERE/src/aula_voice/data/ming.py" --texts "$W/texts-$part.jsonl" --out "$W/render-$part" --ming-code "$M/code" \
    --ming-weights "$M/weights" --batch "$BATCH" 2>&1 | { grep --line-buffered -v "INFO\|it/s\]\|it\]$" || true; }
  echo "BUILD $part $(date '+%F %T')"
  (cd "$HERE" && "$PY" -m aula_voice.data build --render "$W/render-$part" --g2p "$BASE/g2p.safetensors" --texts "$W/texts-$part.jsonl" \
    --aula "$AULA" --out "$W/built-$part" --min-seconds 0 --max-seconds 20 --exact-words 2 --rmvpe "$DATA/rmvpe")
  rm -f "$W/built-$part.tar"  # the build also packs a tar: the joined set does not need it
  built+=(--part "$W/built-$part")
done
"$PY" "$HERE/scripts/patterns_set.py" --base "$BASE" "${built[@]}" --dictionary "$DATA/g2p-fixes" --checked "$W/checked" --out "$OUT"
echo "PATTERNS DONE $(date '+%F %T')"
