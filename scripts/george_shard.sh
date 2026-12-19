#!/bin/bash
# One shard of the George render (issue #143), on any machine with a GPU and the rclone remote r2:
#   bash scripts/george_shard.sh <shard 0-9>
# scripts/george_shards.json fixes the 10 shards: groups of the 256-text render shards of ming.py.
# R2 (r2:aula-voice/sets/george-render) holds shard-NN.tar (and .sha256) of each finished shard.
# - The shard is on R2: download it and unpack it into the work folder.
# - Else: render its texts (the clips stay files; a stop resumes from the first missing clip),
#   then pack the shard and upload it once (rclone copy --ignore-existing: never overwrite).
# The work folder (GEORGE_WORK, default data/george) gets train.jsonl, short.jsonl and render-*/,
# the input of scripts/george_data.sh. Ming is set up in MING (default data/ming) on the first run.
# The dtype is fp32 for every shard (fp16 gives NaN), so all shards are made the same way.
# The last line of the output is `SHARD NN DONE uploaded <R2 path>`, `SHARD NN DONE downloaded <R2 path>`
# or `SHARD NN FAILED <reason>`.
set -euo pipefail
K=${1:?usage: bash scripts/george_shard.sh <shard 0-9>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
W=$(realpath -m "${GEORGE_WORK:-$HERE/data/george}"); M=$(realpath -m "${MING:-$HERE/data/ming}")
MAN="$HERE/scripts/george_shards.json"
R2=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["r2"])' "$MAN")
NAME=$(printf "shard-%02d" "$K")
N2=$(printf "%02d" "$K")
log() { echo "$NAME $1 $(date '+%F %T')"; }
STEP="start"
trap 'echo "SHARD $N2 FAILED at step: $STEP (exit $?) $(date "+%F %T")"' ERR
trap 'echo "SHARD $N2 FAILED killed $(date "+%F %T")"; exit 1' INT TERM HUP
mkdir -p "$W/shards"
cd "$W"

# shard-NN.tar.sha256 is uploaded last: when it is on R2, the shard is complete.
if rclone lsf "$R2/$NAME.tar.sha256" | grep -q .; then
  STEP="download"; log "ON_R2: download"
  rclone copy --ignore-existing "$R2/" "$W/shards/" --include "$NAME.tar" --include "$NAME.tar.sha256"
  (cd "$W/shards" && sha256sum -c --quiet "$NAME.tar.sha256")
  tar -xf "$W/shards/$NAME.tar" -C "$W"
  rm "$W/shards/$NAME.tar"
  echo "SHARD $N2 DONE downloaded $R2/$NAME.tar $(date '+%F %T')"
  exit 0
fi

STEP="texts"
# The text lists: from R2 when missing, checked against the manifest.
for part in train short; do
  [ -f "$W/$part.jsonl" ] || rclone copy --ignore-existing "$R2/texts/$part.jsonl" "$W/"
  want=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["lists"][sys.argv[2]]["sha256"])' "$MAN" "$part")
  echo "$want  $W/$part.jsonl" | sha256sum -c --quiet
done

STEP="setup Ming"
[ -x "$M/venv/bin/python" ] && [ -f "$M/weights/model.safetensors" ] || bash "$HERE/scripts/setup_ming.sh" "$M"

STEP="shard plan"
# part<TAB>comma-separated blocks, for each part of the shard
PARTS=$(python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))["shards"][int(sys.argv[2])]
for part, blocks in s["blocks"].items():
    print(part + "\t" + ",".join(map(str, blocks)))' "$MAN" "$K")
DIRS=()
while IFS=$'\t' read -r part blocks; do
  STEP="render $part $blocks"; log "RENDER $part $blocks"
  MING_DTYPE=fp32 PYTHONUNBUFFERED=1 "$M/venv/bin/python" "$HERE/src/aula_voice/data/ming.py" \
    --texts "$W/$part.jsonl" --out "$W/render-$part" --ming-code "$M/code" --ming-weights "$M/weights" \
    --blocks "$blocks" 2>&1 | { grep --line-buffered -v "INFO\|it/s\]\|it\]$" || true; }
  for b in ${blocks//,/ }; do
    d=$(printf "render-%s/%05d" "$part" "$b")
    [ -f "$W/$d/done.json" ] || { echo "SHARD $N2 FAILED not done: $d"; exit 1; }
    DIRS+=("$d")
  done
done <<< "$PARTS"

STEP="pack"; log "PACK"
tar --exclude='*.tmp' -cf "$W/shards/$NAME.tar.tmp" -C "$W" "${DIRS[@]}"
mv "$W/shards/$NAME.tar.tmp" "$W/shards/$NAME.tar"
(cd "$W/shards" && sha256sum "$NAME.tar" > "$NAME.tar.sha256")
STEP="upload"; log "UPLOAD $(du -h "$W/shards/$NAME.tar" | cut -f1)"
rclone copy --ignore-existing "$W/shards/$NAME.tar" "$R2/"
rclone copy --ignore-existing "$W/shards/$NAME.tar.sha256" "$R2/"
rclone lsf "$R2/$NAME.tar.sha256" | grep -q .
rm "$W/shards/$NAME.tar"
trap - ERR
echo "SHARD $N2 DONE uploaded $R2/$NAME.tar $(date '+%F %T')"
