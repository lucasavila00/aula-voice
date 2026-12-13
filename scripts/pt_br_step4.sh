#!/usr/bin/env bash
# Step 4 of issue #165: the pt-BR data set, on the owner's RTX 2070.
# Each step is skipped when its output exists, so a stop resumes here.
set -euo pipefail
cd "$(dirname "$0")/.."

export AULA_CLI="${AULA_CLI:-/home/lucas/fluff/aula-pr-1423/packages/aula-cli-src/src/cli.ts}"
AULA="${AULA:-/home/lucas/fluff/aula-pr-1423}"
D=data/sets
PY="uv run --frozen --no-default-groups --group gpu python -m aula_voice.data"
LANG_ARGS=(--language pt-BR)

step() {
  local out="$1"; shift
  if [ -f "$out/manifest.json" ]; then echo "skip $out"; return; fi
  echo "run $out: $*"
  "$@"
}

step $D/pt-br-001-kokoro-f0-base/manifest.json $PY build --pitch-tracker kokoro \
  --texts data/texts/train-pt-br.jsonl --aula "$AULA" --out $D/pt-br-001-kokoro-f0-base "${LANG_ARGS[@]}"

step $D/pt-br-short-001-kokoro-f0/manifest.json $PY build --pitch-tracker kokoro \
  --texts data/texts/short-pt-br.jsonl --aula "$AULA" --out $D/pt-br-short-001-kokoro-f0 \
  --min-seconds 0 --exact-words 2 "${LANG_ARGS[@]}"

step $D/pt-br-extra-001-kokoro-f0/manifest.json $PY build --pitch-tracker kokoro \
  --texts data/texts/extra-pt-br.jsonl --aula "$AULA" --out $D/pt-br-extra-001-kokoro-f0 --hours 5 "${LANG_ARGS[@]}"

step $D/pt-br-001-kokoro-f0/manifest.json $PY merge \
  --set $D/pt-br-001-kokoro-f0-base --part $D/pt-br-short-001-kokoro-f0 --part $D/pt-br-extra-001-kokoro-f0 --out $D/pt-br-001-kokoro-f0

step $D/pt-br-001-kokoro-f0-phonevoice/manifest.json $PY phonevoice \
  --set $D/pt-br-001-kokoro-f0 --out $D/pt-br-001-kokoro-f0-phonevoice

step $D/pt-br-001-kokoro-f0-phonevoice-durfix/manifest.json $PY durfix \
  --set $D/pt-br-001-kokoro-f0-phonevoice --out $D/pt-br-001-kokoro-f0-phonevoice-durfix

echo "done: $D/pt-br-001-kokoro-f0-phonevoice-durfix"
