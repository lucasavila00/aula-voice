#!/bin/bash
# Runs the lines of runs/70-queue.txt one after the other: "<name> <what follows python>". Lines can be added while it runs, and a
# line "stop" ends it. queue.txt here has the lines of the runs, with their options.
ROOT=${ROOT:-$HOME/fluff/aula-voice}; R=$ROOT/runs; D=$ROOT/data; P=$R/66-pretrain; Q=$R/70-queue.txt; n=1
cd "$(dirname "$0")/../.." || exit; export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
T="-m aula_voice.g2p.train --precision fp16 --device cuda --milestone-every 100000 --letter-repeats 5"
while true; do
  line=$(sed -n "${n}p" $Q)
  if [ -z "$line" ]; then sleep 5; continue; fi
  [ "$line" = stop ] && break
  read -r run command <<< "$line"
  mkdir -p $R/$run; echo "$(date '+%F %T') $run: start" >> $R/60-queue.out
  eval ".venv/bin/python $command" >> $R/$run/train.log 2>&1
  echo "$(date '+%F %T') $run: exit $?" >> $R/60-queue.out
  n=$((n+1))
done
