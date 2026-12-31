#!/bin/bash
# Arms 48 (Portuguese) and 49 (Spanish): fine-tunes of the Dora voices that read the phonemes of our neural G2P
# (docs/g2p.md, "The Portuguese and Spanish voices that read it").
#   SHORT_CRITIC=<arm 41 milestone> bash scripts/arm48.sh <set folder> <milestone of the voice> <run folder> <log>
# The set is one of `python -m aula_voice.data symbols`, joined with the new texts. The recipe is that of arm 44, with these changes:
# - The first start writes <run folder>/start.pt (aula_voice.g2p.start). The critics and the mel head go on from the voice. The
#   voice never had `--short-windows`: its critic at the FFT 256 starts from arm 41. The critic of pitch contours starts new.
# - `--breath-noise` (issue #201), and `--pitch-labels kokoro`, because the teacher is Kokoro.
# - 20,000 steps. The learning rate starts at 1.5e-4 and halves every 10,000 steps: it ends at 3.75e-5.
# To stop earlier: kill -TERM <pid> (it saves first). The run resumes from its own checkpoints: run the same command again.
# It does not start while another process uses the GPU. The environment must have the CUDA build of torch: see
# scripts/g2p_train.sh for the command. A test on the CPU: DEVICE=cpu PRECISION=fp32 STEPS=2.
set -euo pipefail
SET=$(realpath "${1:?usage: bash scripts/arm48.sh <set folder> <milestone of the voice> <run folder> <log>}")
INIT=$(realpath "${2:?}")
OUT=$(realpath -m "${3:?}")
LOG=$(realpath -m "${4:?}")
SHORT_CRITIC=$(realpath "${SHORT_CRITIC:?give the arm 41 milestone}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HERE/.venv/bin/python}
DEVICE=${DEVICE:-cuda}
cd "$HERE"

if [ "$DEVICE" = cuda ]; then
  busy=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader)
  if [ -n "$busy" ]; then
    echo "arm48: the GPU is in use. Start this again when that process has ended:" >&2
    echo "$busy" >&2
    exit 1
  fi
  if ! "$PY" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
    echo "arm48: torch in .venv does not see the GPU. Is it the CPU build? See scripts/g2p_train.sh." >&2
    exit 1
  fi
fi
if ! "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(not (m["complete"] and "g2p" in m["settings"]["text"]))' \
    "$SET/manifest.json"; then
  echo "arm48: $SET is not a complete set with the symbols of the G2P (python -m aula_voice.data symbols)" >&2
  exit 1
fi
mkdir -p "$OUT"
[ -f "$OUT/start.pt" ] || "$PY" -m aula_voice.g2p.start "$INIT" "$OUT/start.pt" --short-critic "$SHORT_CRITIC"
echo "arm48: the log is $LOG"
# expandable_segments: less memory lost to fragments (8 GB card, shared with the desktop).
PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 exec "$PY" -m aula_voice.pretrain --data "$SET" --out "$OUT" --steps "${STEPS:-20000}" \
  --precision "${PRECISION:-fp16}" --device "$DEVICE" --latest-every 1000 --milestone-every 5000 --sample-every 5000 \
  --save-minutes 10 --init-from "$OUT/start.pt" --init-critics --no-export-check \
  --pitch-labels kokoro --head convnext-src --source-phase seeded --gan-ratio 0.7 --phase-loss 2.0 --source-aperiodic \
  --harmonic-limit 0.1042 --source-fade 1 --head-fft 600 --pitch-edge-frames 2 \
  --teacher-hold 0 --teacher-ramp 1 --gan-start 0 --gan-ramp 1 --short-windows --prosody-critic 1 \
  --unvoiced-noise 4000 --breath-noise --learning-rate 1.5e-4 --warmup 1000 --lr-half-life 10000 >> "$LOG" 2>&1
