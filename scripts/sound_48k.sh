#!/bin/bash
# George's sound part at 48 kHz: a voice at 24 kHz goes on at 48 kHz (aula_voice.to_48k; docs/model.md, "The training at 48 kHz").
#   bash scripts/sound_48k.sh <run folder> <24 kHz checkpoint with critics> <48 kHz set> <mel steps> <steps>
# 1. `start.pt`: the voice at 48 kHz. A file that is there already stays: the start of another language (aula_voice.g2p.start --language).
# 2. `mel`: <mel steps> with the mel loss alone, so the sound above 12 kHz has its level before a critic hears it.
# 3. `train`: with the critics up to step <steps>. For the first CRITICS_FIRST steps only the critics train: those of BigVGAN do not know George.
# `train/milestone-<step>.pt` is the voice at each 1,000 steps, to listen to. MAX_BATCH is the clips of a step.
# MORE has more arguments of aula_voice.pretrain, for example --text-part.
# Each step resumes after a stop: run the same command again. The set may have more shards then, and a larger <steps> goes on.
set -euo pipefail
OUT=$(realpath -m "${1:?usage: bash scripts/sound_48k.sh <run folder> <24 kHz checkpoint> <48 kHz set> <mel steps> <steps>}")
VOICE=$(realpath "$2"); SET=$(realpath "$3"); MEL=$4; STEPS=$5
HERE=$(cd "$(dirname "$0")/.." && pwd); cd "$HERE"
PY=${PY:-.venv/bin/python}
export PYTHONPATH="$HERE/src" PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p "$OUT"
[ -f "$OUT/start.pt" ] || "$PY" -m aula_voice.to_48k voice --init-from "$VOICE" --out "$OUT/start.pt"
# 8 crops of 0.68 s are as many samples as the 16 crops of a training at 24 kHz, so the critics need the same memory.
sound() {
  "$PY" -m aula_voice.pretrain --data "$SET" --sound-part --high-levels --pops --switch-data --no-preload \
    --head convnext-src --pitch-labels exact --source-phase seeded --source-aperiodic --harmonic-limit 0.0521 --source-fade 1 --head-fft 1200 \
    --unvoiced-noise 4000 --breath-noise --learning-rate 2e-4 --warmup 1 --lr-half-life 1e12 --batch-frames 12800 --max-batch "${MAX_BATCH:-8}" \
    --crop-samples 32768 --crops 1 --sample-every 0 --no-export-check --save-minutes 600 --keep 1 "$@"
}
[ -f "$OUT/start-critics.pt" ] || {
  sound --out "$OUT/mel" --init-from "$OUT/start.pt" --no-critics --gan-start 0 --steps "$MEL" --eval-every 500 --latest-every 250 --milestone-every 0 ${MORE:-}
  "$PY" -m aula_voice.to_48k critics --voice "$OUT/mel/checkpoint-$(printf %08d "$MEL").pt" --init-from "$VOICE" --out "$OUT/start-critics.pt"
}
sound --out "$OUT/train" --init-from "$OUT/start-critics.pt" --init-critics --critic-weights 0.641 1.3051 --gan-start "${CRITICS_FIRST:-500}" --steps "$STEPS" \
  --eval-every 1000 --latest-every 250 --milestone-every 1000 ${MORE:-}
echo "SOUND DONE $(date '+%F %T')"
