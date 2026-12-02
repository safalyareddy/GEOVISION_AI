#!/usr/bin/env bash
# Run experiments sequentially (one training at a time on the M4). Usage: research/run_queue.sh "<folds>" cfg1.json cfg2.json ...
set -u
FOLDS="$1"; shift
mkdir -p research/experiments/logs
for cfg in "$@"; do
  id=$(basename "$cfg" .json)
  for f in $FOLDS; do
    echo "=== $(date '+%H:%M:%S') $id fold $f"
    HF_HUB_OFFLINE=1 ./venv/bin/python research/train.py --config "$cfg" --fold "$f" > "research/experiments/logs/${id}_fold${f}.log" 2>&1 \
      && echo "    done: $(tail -1 research/experiments/logs/${id}_fold${f}.log | cut -c1-200)" || echo "    FAILED (see log)"
  done
done
echo "=== queue finished $(date '+%H:%M:%S')"
