#!/usr/bin/env bash
set -euo pipefail

# Train & evaluate all 8 ME-GNN models (4 SD1 + 4 SD2) on equal 400-iter PPO budget
# with strictly separate validation sets under data/FJSP/TNNLS/data_train_vali/.
#
# Usage:
#   bash baselines/mcga_megnn/run_megnn_8models.sh        # all 8 models (SD1 + SD2)
#   bash baselines/mcga_megnn/run_megnn_8models.sh sd1    # 4 SD1 models only
#   bash baselines/mcga_megnn/run_megnn_8models.sh sd2    # 4 SD2 models only

MODE="${1:-all}"
OUT_ROOT="baselines/mcga_megnn/checkpoints/megnn"
mkdir -p "$OUT_ROOT"
LOG_FILE="${OUT_ROOT}/train_megnn_${MODE}.log"
: > "$LOG_FILE"

echo "=== ME-GNN Equal-Budget Training & Greedy Eval (mode=${MODE}) ===" | tee -a "$LOG_FILE"

train_one() {
  local DS="$1"
  local NJ="$2"
  local NM="$3"
  local BS="$4"
  local VAL_PATH="$5"
  shift 5
  local EVAL_DS=("$@")
  local TAG="$(echo "$DS" | tr '[:upper:]' '[:lower:]')_${NJ}x${NM}"
  local SAVE_DIR="${OUT_ROOT}/${TAG}"

  if [ -f "${SAVE_DIR}/best.pt" ]; then
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [MEGNN ${DS} ${NJ}x${NM}] Found ${SAVE_DIR}/best.pt, running Greedy Eval..." | tee -a "$LOG_FILE"
    python -u baselines/mcga_megnn/train_eval.py \
      --mode eval --ckpt "${SAVE_DIR}/best.pt" --sample_times 1 \
      --eval_datasets "${EVAL_DS[@]}" 2>&1 | tee -a "$LOG_FILE"
  else
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [MEGNN ${DS} ${NJ}x${NM}] Training (val=${VAL_PATH}, bs=${BS})..." | tee -a "$LOG_FILE"
    python -u baselines/mcga_megnn/train_eval.py \
      --mode train --arch megnn --dataset "$DS" \
      --num_jobs "$NJ" --num_machines "$NM" \
      --iters 400 --episodes_per_iter 50 --batch_size "$BS" \
      --val_path "$VAL_PATH" --save_dir "$SAVE_DIR" \
      --eval_datasets "${EVAL_DS[@]}" 2>&1 | tee -a "$LOG_FILE"
  fi
}

if [ "$MODE" = "all" ] || [ "$MODE" = "sd1" ]; then
  train_one SD1 10 5 50 "data/FJSP/TNNLS/data_train_vali/SD1/10x5" \
    "data/FJSP/TNNLS/SD1/10x5" \
    "data/FJSP/TNNLS/SD1/30x10" \
    "data/FJSP/TNNLS/SD1/40x10" \
    "data/FJSP/TNNLS/BenchData/Brandimarte" \
    "data/FJSP/TNNLS/BenchData/Hurink_edata" \
    "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
    "data/FJSP/TNNLS/BenchData/Hurink_vdata"

  train_one SD1 20 5 50 "data/FJSP/TNNLS/data_train_vali/SD1/20x5" \
    "data/FJSP/TNNLS/SD1/20x5"

  train_one SD1 15 10 25 "data/FJSP/TNNLS/data_train_vali/SD1/15x10" \
    "data/FJSP/TNNLS/SD1/15x10" \
    "data/FJSP/TNNLS/BenchData/Brandimarte" \
    "data/FJSP/TNNLS/BenchData/Hurink_edata" \
    "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
    "data/FJSP/TNNLS/BenchData/Hurink_vdata"

  train_one SD1 20 10 25 "data/FJSP/TNNLS/data_train_vali/SD1/20x10" \
    "data/FJSP/TNNLS/SD1/20x10" \
    "data/FJSP/TNNLS/SD1/30x10" \
    "data/FJSP/TNNLS/SD1/40x10"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "sd2" ]; then
  train_one SD2 10 5 50 "data/FJSP/TNNLS/data_train_vali/SD2/10x5+mix" \
    "data/FJSP/TNNLS/SD2/10x5+mix" \
    "data/FJSP/TNNLS/SD2/30x10+mix" \
    "data/FJSP/TNNLS/SD2/40x10+mix"

  train_one SD2 20 5 50 "data/FJSP/TNNLS/data_train_vali/SD2/20x5+mix" \
    "data/FJSP/TNNLS/SD2/20x5+mix"

  train_one SD2 15 10 25 "data/FJSP/TNNLS/data_train_vali/SD2/15x10+mix" \
    "data/FJSP/TNNLS/SD2/15x10+mix"

  train_one SD2 20 10 25 "data/FJSP/TNNLS/data_train_vali/SD2/20x10+mix" \
    "data/FJSP/TNNLS/SD2/20x10+mix" \
    "data/FJSP/TNNLS/SD2/30x10+mix" \
    "data/FJSP/TNNLS/SD2/40x10+mix"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== ME-GNN (${MODE}) DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
