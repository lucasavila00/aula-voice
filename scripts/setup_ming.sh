#!/bin/bash
# Make Ming-3.0-tts ready for the render of issue #143 (src/aula_voice/data/ming.py):
#   bash scripts/setup_ming.sh <folder>
# It makes <folder>/code (Ming's code at the pinned commit, with ming_dtype.patch), <folder>/venv (Ming's
# requirements, Python 3.10) and <folder>/weights (the pinned weights, SHA-256 checked). Safe to run again.
set -euo pipefail
D=$(realpath -m "${1:?usage: bash scripts/setup_ming.sh <folder>}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
pin() { grep -m1 "^$1 = " "$HERE/src/aula_voice/data/ming.py" | cut -d'"' -f2; }
GIT=$(pin MING_GIT); COMMIT=$(pin MING_COMMIT); REPO=$(pin MING_REPO); REV=$(pin MING_REVISION); SHA=$(pin MING_WEIGHTS_SHA256)
mkdir -p "$D"
if [ ! -d "$D/code/.git" ]; then git clone -q "$GIT" "$D/code"; fi
git -C "$D/code" checkout -q -f "$COMMIT"
git -C "$D/code" apply "$HERE/src/aula_voice/data/ming_dtype.patch"
[ -x "$D/venv/bin/python" ] || uv venv -q --python 3.10 "$D/venv"
# Ming's requirements.txt pins torch 2.6.0 (CUDA 12.4 wheels from PyPI).
VIRTUAL_ENV="$D/venv" uv pip install -q -r "$D/code/requirements.txt"
VIRTUAL_ENV="$D/venv" uv pip install -q "huggingface_hub[cli]"
"$D/venv/bin/python" - "$REPO" "$REV" "$D/weights" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])
EOF
echo "$SHA  $D/weights/model.safetensors" | sha256sum -c --quiet
echo "MING_READY $D"
