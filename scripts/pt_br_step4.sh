#!/usr/bin/env bash
# Step 4: the data set, on the owner's RTX 2070. Each step is skipped when its output exists, so a
# stop resumes here.
#
# Language choice: the VOICE_LANGUAGE environment variable (no flag). Unset it is pt-BR, so the
# Portuguese commands of issue #165 are unchanged. For Spanish (issue #172):
#   VOICE_LANGUAGE=es-419 scripts/pt_br_step4.sh
# pt-BR uses the aula checkout of aula-pr-1423 by default; es-419 uses aula-pr-1453 (the checkout
# whose CLI takes --language es-419, revision c06f3b64dc28bc3fe0a09c4210f3403d771fd557). AULA_CLI
# and AULA override both defaults.
set -euo pipefail
cd "$(dirname "$0")/.."

VOICE_LANGUAGE="${VOICE_LANGUAGE:-pt-BR}"
case "$VOICE_LANGUAGE" in
  pt-BR)
    export AULA_CLI="${AULA_CLI:-/home/lucas/fluff/aula-pr-1423/packages/aula-cli-src/src/cli.ts}"
    AULA="${AULA:-/home/lucas/fluff/aula-pr-1423}"
    TAG=pt-br
    TRAIN=data/texts/train-pt-br.jsonl
    SHORT=data/texts/short-pt-br.jsonl
    EXTRA=data/texts/extra-pt-br.jsonl
    ;;
  es-419)
    export AULA_CLI="${AULA_CLI:-/home/lucas/fluff/aula-pr-1453/packages/aula-cli-src/src/cli.ts}"
    AULA="${AULA:-/home/lucas/fluff/aula-pr-1453}"
    TAG=es-419
    TRAIN=data/texts/train-es-419.jsonl
    SHORT=data/texts/short-es-419.jsonl
    EXTRA=data/texts/extra-es-419.jsonl
    ;;
  *)
    echo "VOICE_LANGUAGE must be pt-BR or es-419, not $VOICE_LANGUAGE" >&2
    exit 2
    ;;
esac

D=data/sets
PY="uv run --frozen --no-default-groups --group gpu python -m aula_voice.data"
LANG_ARGS=(--language "$VOICE_LANGUAGE")

step() {
  local out="$1"; shift
  if [ -f "$out/manifest.json" ]; then echo "skip $out"; return; fi
  echo "run $out: $*"
  "$@"
}

step $D/$TAG-001-kokoro-f0-base/manifest.json $PY build --pitch-tracker kokoro \
  --texts "$TRAIN" --aula "$AULA" --out $D/$TAG-001-kokoro-f0-base "${LANG_ARGS[@]}"

step $D/$TAG-short-001-kokoro-f0/manifest.json $PY build --pitch-tracker kokoro \
  --texts "$SHORT" --aula "$AULA" --out $D/$TAG-short-001-kokoro-f0 \
  --min-seconds 0 --exact-words 2 "${LANG_ARGS[@]}"

step $D/$TAG-extra-001-kokoro-f0/manifest.json $PY build --pitch-tracker kokoro \
  --texts "$EXTRA" --aula "$AULA" --out $D/$TAG-extra-001-kokoro-f0 --hours 5 "${LANG_ARGS[@]}"

step $D/$TAG-001-kokoro-f0/manifest.json $PY merge \
  --set $D/$TAG-001-kokoro-f0-base --part $D/$TAG-short-001-kokoro-f0 --part $D/$TAG-extra-001-kokoro-f0 --out $D/$TAG-001-kokoro-f0

step $D/$TAG-001-kokoro-f0-phonevoice/manifest.json $PY phonevoice \
  --set $D/$TAG-001-kokoro-f0 --out $D/$TAG-001-kokoro-f0-phonevoice

step $D/$TAG-001-kokoro-f0-phonevoice-durfix/manifest.json $PY durfix \
  --set $D/$TAG-001-kokoro-f0-phonevoice --out $D/$TAG-001-kokoro-f0-phonevoice-durfix

echo "done: $D/$TAG-001-kokoro-f0-phonevoice-durfix"
