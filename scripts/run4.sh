#!/bin/bash
# Run 4 (issue #63) on an RTX 4090 pod: run 1's recipe (the ConvNeXt head, the same losses and settings,
# bf16), 100,000 steps, on the set full-011-kokoro-f0: aula 0.1.1's tokens (#57) and the pitch and voicing
# of Kokoro's own F0 curve (#63), trained with --pitch-labels kokoro.
#
# Copy the set's tar and its .sha256 to the pod first, then:
#     bash run4.sh /workspace/full-011-kokoro-f0.tar
# Run it again after a stop: it skips what is done, and training resumes from the last checkpoint in out/.
#
# Settings (environment): B the work folder (/workspace/run4), REF the aula-voice branch or commit
# (run-4-set), STEPS (100000).
set -euo pipefail
TAR=${1:?usage: bash run4.sh <path of full-011-kokoro-f0.tar>}
B=${B:-/workspace/run4}
REF=${REF:-run-4-set}
STEPS=${STEPS:-100000}
SET=$B/data/full-011-kokoro-f0
mkdir -p "$B"
echo "START $(date -u +%T)"

if [ ! -f "$SET/manifest.json" ]; then
  [ "$(cut -d' ' -f1 "$TAR.sha256")" = "$(sha256sum "$TAR" | cut -d' ' -f1)" ] || { echo "SHA_BAD"; exit 12; }
  mkdir -p "$SET.part" && tar -xf "$TAR" -C "$SET.part" && mv "$SET.part" "$SET"
  echo "UNPACKED $(date -u +%T)"
fi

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
PYTHONUNBUFFERED=1 .venv/bin/python -m aula_voice.train --data "$SET" --out "$B/out" --pitch-labels kokoro \
  --steps "$STEPS" --precision bf16 --latest-every 1000 --save-minutes 60 >> "$B/train.log" 2>&1
CODE=$?
echo "RUN4_EXIT=$CODE $(date -u +%T)"
exit $CODE
