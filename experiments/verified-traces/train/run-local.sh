#!/bin/sh
set -eu
if [ "$#" -ne 5 ]; then
  echo 'usage: run-local.sh PYTHON MODEL_DIR TRAIN_DEV_DIR OUTPUT_DIR ITERATIONS' >&2
  exit 2
fi
runner_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
test -d "$2"
test -d "$3"
case "$5" in *[!0-9]*|"") exit 2 ;; esac
test "$5" -gt 0
if [ -e "$4" ]; then
  echo 'Output already exists; select a fresh run directory.' >&2
  exit 2
fi
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$1" "$runner_dir/train_mlx.py" --model "$2" --data "$3" --train --mask-prompt \
  -c "$runner_dir/qlora.yaml" --iters "$5" --adapter-path "$4"
