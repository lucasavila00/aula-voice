#!/bin/bash
# Run 6 (issue #81) on an RTX 4090 pod: run 5's recipe (run 1's ConvNeXt head, the same losses and settings,
# bf16, --pitch-labels kokoro), 100,000 steps, on the set full-012-kokoro-f0-phonevoice-durfix: run 5's set with
# the durations on their own sound (src/aula_voice/data/durfix.py). The audio, the pitch and the voicing are the
# bytes of run 5's set; only the durations change. The model's config.json says duration_labels "own-sound".
#
# Copy the set's tar and its .sha256 to the pod first, then:
#     bash run6.sh /workspace/full-012-kokoro-f0-phonevoice-durfix.tar
# Run it again after a stop: it skips what is done, and training resumes from the last checkpoint in out/.
#
# Settings (environment): B the work folder (/workspace/run6), REF the aula-voice branch or commit
# (dur-labels), STEPS (100000), ARGS more arguments for aula_voice.train (none; for example
# "--head harmonic" on a branch that has the harmonic head of issue #78).
set -euo pipefail
TAR=${1:?usage: bash run6.sh <path of full-012-kokoro-f0-phonevoice-durfix.tar>}
B=${B:-/workspace/run6}
REF=${REF:-dur-labels}
STEPS=${STEPS:-100000}
ARGS=${ARGS:-}
SET=$B/data/full-012-kokoro-f0-phonevoice-durfix
mkdir -p "$B"
echo "START $(date -u +%T)"

if [ ! -f "$SET/manifest.json" ]; then
  [ "$(cut -d' ' -f1 "$TAR.sha256")" = "$(sha256sum "$TAR" | cut -d' ' -f1)" ] || { echo "SHA_BAD"; exit 12; }
  mkdir -p "$SET.part" && tar -xf "$TAR" -C "$SET.part" && mv "$SET.part" "$SET"
  echo "UNPACKED $(date -u +%T)"
fi
# The set must have the corrected durations and the voicing from the phonemes.
grep -q '"durations": {' "$SET/manifest.json" || { echo "NOT_DURFIX"; exit 13; }
grep -q '"source": "phonemes"' "$SET/manifest.json" || { echo "NOT_PHONEVOICE"; exit 13; }

if [ ! -d "$B/code" ]; then
  git clone -q https://github.com/lucasavila00/aula-voice.git "$B/code"
  git -C "$B/code" fetch -q origin "$REF" && git -C "$B/code" checkout -q --detach FETCH_HEAD
fi
git -C "$B/code" log --oneline -1
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
# torch for CUDA 13 needs driver 580 or newer; else the CUDA 12 group (README.md).
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
GROUP=gpu; [ "$DRIVER" -ge 580 ] || GROUP=gpu-cu12
(cd "$B/code" && uv sync --locked --no-default-groups --group "$GROUP" --group dev -q)
"$B/code/.venv/bin/python" -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

cd "$B/code"
set +e
# shellcheck disable=SC2086  # ARGS is a list of arguments
PYTHONUNBUFFERED=1 .venv/bin/python -m aula_voice.train --data "$SET" --out "$B/out" --pitch-labels kokoro \
  --steps "$STEPS" --precision bf16 --latest-every 1000 --save-minutes 60 $ARGS >> "$B/train.log" 2>&1
CODE=$?
echo "RUN6_EXIT=$CODE $(date -u +%T)"
exit $CODE
