#!/bin/bash
# save.sh set <name> <tar arguments>... | save.sh run <name> <files>...
# Copies a data set or the files of a run to a new path on R2. The SHA-256 is compared after the upload and goes to runs/60-r2.txt.
# Nothing on R2 is overwritten.
set -euo pipefail
ROOT=${ROOT:-$HOME/fluff/aula-voice}; kind=$1; name=$2; shift 2
put() { # file, path on R2
  local own there
  own=$(sha256sum "$1" | cut -d' ' -f1)
  rclone copyto "$1" "r2:aula-voice/$2" --ignore-existing --s3-no-check-bucket
  there=$(rclone cat "r2:aula-voice/$2" --s3-no-check-bucket | sha256sum | cut -d' ' -f1)
  [ "$own" = "$there" ] || { echo "$2 is different: $own $there" >&2; exit 1; }
  printf '%s  %s\n' "$own" "$(basename "$2")" | rclone rcat "r2:aula-voice/$2.sha256" --ignore-existing --s3-no-check-bucket
  echo "$2 $own $(stat -c %s "$1")" | tee -a "$ROOT/runs/60-r2.txt"
}
if [ "$kind" = set ]; then
  file=$ROOT/data/$name.tar.zst
  tar -C "$ROOT" -ch "$@" | zstd -q -10 -T6 -f -o "$file"
  put "$file" "sets/$name.tar.zst"
  rm "$file"
else
  for file in "$@"; do put "$file" "runs/$name/$(basename "$file")"; done
fi
