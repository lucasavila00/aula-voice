#!/bin/bash
# Run 6 on an RTX 4090 pod: the next model of issue #84, with every approved part and nothing else.
# - Run 5's recipe: pitch labels from Kokoro's F0 curve, voicing from the phonemes (--pitch-labels kokoro).
# - The set full-012-kokoro-f0-phonevoice-durfix: run 5's set with the durations on their own sound. The
#   model's config.json says duration_labels "own-sound".
# - The ConvNeXt head with a seeded harmonic source as input (convnext-src), the phase loss, an aperiodic part
#   and the source only up to 5 kHz, with GAN ratio 0.7 (APPROVED below): the flags of arm 23
#   (23-src-aperiodic-limit5k), the owner's pick on issue #101.
# The approved arguments are fixed here. EXTRA adds arguments on top (for example a fix from issue #101), and
# changes the model: use it only with the owner's go.
#
# Copy the set's tar and its .sha256 to the pod first, then:
#     bash run6.sh /workspace/full-012-kokoro-f0-phonevoice-durfix.tar
# Run it again after a stop: it skips what is done, and training resumes from the last checkpoint in out/.
#
# The set is named by its tar: <name>.tar unpacks to $B/data/<name>. To go on with the same run on a new set
# with the same labels (issue #111: full-013, full-012 and short clips), give the new tar and SWITCH_DATA=1:
#     SWITCH_DATA=1 bash run6.sh /workspace/full-013-kokoro-f0-phonevoice-durfix-short.tar
# The step, the optimizers, the schedules and the critics go on; only the sampler starts again on the new
# data (pretrain.py --switch-data). Keep SWITCH_DATA=1 on later restarts of that run: it changes nothing then.
#
# Settings (environment): B the work folder (/workspace/run6), REF the aula-voice branch or commit (main),
# STEPS (100000), EXTRA more arguments for aula_voice.pretrain (none), SWITCH_DATA (0; 1: --switch-data).
set -euo pipefail
TAR=${1:?usage: bash run6.sh <path of the set tar, for example full-012-kokoro-f0-phonevoice-durfix.tar>}
B=${B:-/workspace/run6}
REF=${REF:-main}
STEPS=${STEPS:-100000}
APPROVED="--head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic --harmonic-limit 0.2083"
EXTRA=${EXTRA:-}
SWITCH=""; [ "${SWITCH_DATA:-0}" = 1 ] && SWITCH="--switch-data"
SET=$B/data/$(basename "$TAR" .tar)
mkdir -p "$B"
echo "START $(date -u +%T) SET=$SET APPROVED=[$APPROVED] EXTRA=[$EXTRA] SWITCH=[$SWITCH]"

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
# shellcheck disable=SC2086  # APPROVED, EXTRA and SWITCH are lists of arguments
PYTHONUNBUFFERED=1 .venv/bin/python -m aula_voice.pretrain --data "$SET" --out "$B/out" --pitch-labels kokoro \
  --steps "$STEPS" --precision bf16 --latest-every 1000 --save-minutes 60 $APPROVED $EXTRA $SWITCH >> "$B/train.log" 2>&1
CODE=$?
echo "RUN6_EXIT=$CODE $(date -u +%T)"
exit $CODE
