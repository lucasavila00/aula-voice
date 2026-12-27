#!/bin/bash
# measure.sh <run> [<data folder of the tests and the list of pronunciations>] [<run to compare with>]: the model file with its lists, the int8
# weights, all the tests against the other run, and the speed on one CPU thread. About 4 minutes.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=${ROOT:-$HOME/fluff/aula-voice}; R=$ROOT/runs; D=$ROOT/data; E=scripts/g2p_experiments; PY=.venv/bin/python
r=$1; data=${2:-$D/g2p-en-78}; other=${3:-56-g2p-en}
export CUDA_VISIBLE_DEVICES= PYTHONPATH=src
cp "$R/$r/g2p.safetensors" "$R/$r/g2p-with-list.safetensors"
$PY -m aula_voice.g2p.choice "$R/$r/g2p-with-list.safetensors" --data "$data"
mkdir -p "$R/int8/$r-int8"
$PY -m aula_voice.g2p.int8 "$R/$r/g2p-with-list.safetensors" "$R/int8/$r-int8/g2p.safetensors"
$PY $E/compare.py "$data/en-GB" "$R/$other/g2p-with-list.safetensors" "$R/$r/g2p-with-list.safetensors" "$R/int8/$r-int8/g2p.safetensors"
$PY $E/speed.py "$R/$other/g2p-with-list.safetensors" "$R/$r/g2p-with-list.safetensors"
