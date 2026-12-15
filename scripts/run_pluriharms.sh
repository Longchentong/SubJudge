#!/usr/bin/env bash
# Usage: bash scripts/run_pluriharms.sh MODEL SOURCE DATA WORK
set -euo pipefail
model=$1
source_dir=$2
data=$3
work=$4
bash scripts/train_pluriharms.sh "$model" "$work/train_data" "$work/model"
python -m pluriharms.predict --model "$work/model/sft_merged" --adapter "$(cat "$work/model/selected_checkpoint.txt")" \
  --score_data "$work/score_data" --out_dir "$work/preds"
python -m subjudge.metrics pluriharms --data "$data" --source "$source_dir" --student "$work"
