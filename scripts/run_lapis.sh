#!/usr/bin/env bash
# Usage: bash scripts/run_lapis.sh MODEL SOURCE DATA WORK
set -euo pipefail
model=$1
source_dir=$2
data=$3
work=$4
python -m lapis.moments --model "$model" --source "$source_dir" --work "$work"
python -m lapis.run train --source "$source_dir" --model "$model" --work "$work"
python -m lapis.run predict --source "$source_dir" --model "$model" --work "$work"
python -m lapis.evaluate --work "$work" --source "$source_dir" --data "$data"
