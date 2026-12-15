#!/usr/bin/env bash
# Train the PluriHarms student: digit SFT -> merge -> BPO -> checkpoint selection.
#
#   scripts/train_pluriharms.sh BASE_MODEL TRAIN_DATA_DIR OUT_DIR
#
# BASE_MODEL      Qwen3.5-9B (local path or Hub id)
# TRAIN_DATA_DIR  output of python -m subjudge.prepare pluriharms
# OUT_DIR         receives sft/, sft_merged/, bpo/, selection.json, selected_checkpoint.txt
#
# The paper recipe uses 4 GPUs (NPROC=4); the per-device batch sizes in pluriharms/configs assume
# it. Extra LLaMA-Factory overrides for both stages can be passed through EXTRA_ARGS.
set -euo pipefail

if [ $# -ne 3 ]; then
  sed -n '2,12p' "$0"; exit 1
fi
BASE=$1; DATA=$2; OUT=$3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CFG="$ROOT/pluriharms/configs"
NPROC=${NPROC:-4}
NAME=${NAME:-pluriharms}
EXTRA_ARGS=${EXTRA_ARGS:-}
export PYTHONPATH="$ROOT:$ROOT/third_party/LLaMA-Factory/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"

echo "== digit SFT"
# shellcheck disable=SC2086
torchrun --standalone --nproc_per_node "$NPROC" -m subjudge.train "$CFG/sft.yaml" \
  model_name_or_path="$BASE" dataset_dir="$DATA" dataset="${NAME}_sft_train" \
  eval_dataset="${NAME}_sft_val" output_dir="$OUT/sft" $EXTRA_ARGS

echo "== merge the SFT adapter into the base model"
python -m subjudge.merge "$CFG/merge.yaml" model_name_or_path="$BASE" \
  adapter_name_or_path="$OUT/sft" export_dir="$OUT/sft_merged"

echo "== BPO (score stage) on the merged model"
# shellcheck disable=SC2086
torchrun --standalone --nproc_per_node "$NPROC" -m subjudge.train "$CFG/bpo.yaml" \
  model_name_or_path="$OUT/sft_merged" dataset_dir="$DATA" dataset="${NAME}_bt_train" \
  eval_dataset="${NAME}_bt_val" output_dir="$OUT/bpo" $EXTRA_ARGS

echo "== select the BPO checkpoint by validation pairwise accuracy"
python -m subjudge.select_checkpoint --lora-dir "$OUT/bpo" --output-json "$OUT/selection.json" > "$OUT/selected_checkpoint.txt"
echo "selected $(cat "$OUT/selected_checkpoint.txt")"
