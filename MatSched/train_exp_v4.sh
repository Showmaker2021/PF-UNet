#!/usr/bin/env bash
set -euo pipefail

# Experiment v4: Core-only (--no_mid_out) with Method-A checkpoint selection:
# - smoothed 3-level mean val score (window=3) for multi-level KD runs
# - smoothed L3 val score (window=3) for pure/standalone runs
# - best.pt saved only from it >= max(iters//2, kd_start_iter+100), plus last.pt at final iter.
#
# Usage:
#   bash MatSched/train_exp_v4.sh         # train both SD1 main (4 sizes) + 10x5 ablations
#   bash MatSched/train_exp_v4.sh main    # train SD1 main (10x5, 20x5, 15x10, 20x10) only
#   bash MatSched/train_exp_v4.sh abl     # train SD1 10x5 ablations + standalone only

MODE="${1:-all}"
OUT_ROOT="MatSched/checkpoints/exp_v4"
mkdir -p "$OUT_ROOT"
LOG_FILE="${OUT_ROOT}/train_exp_v4_${MODE}.log"
: > "$LOG_FILE"

echo "=== Experiment v4 (mode=${MODE}, out=${OUT_ROOT}) ===" | tee -a "$LOG_FILE"

if [ "$MODE" = "all" ] || [ "$MODE" = "main" ]; then
  echo "" | tee -a "$LOG_FILE"
  echo "--- [Part 1] SD1 Core-Only (--no_mid_out) Main Models ---" | tee -a "$LOG_FILE"

  for spec in \
    "10 5 50" \
    "20 5 50" \
    "15 10 25" \
    "20 10 25"
  do
    set -- $spec
    NJ=$1
    NM=$2
    BS=$3
    SAVE_DIR="${OUT_ROOT}/sd1_${NJ}x${NM}"
    VAL_PATH="data/FJSP/TNNLS/data_train_vali/SD1/${NJ}x${NM}"

    echo "" | tee -a "$LOG_FILE"
    echo ">>> [sd1_${NJ}x${NM}] Training Core-Only (iters=400, ep=50, bs=${BS}, val=${VAL_PATH})..." | tee -a "$LOG_FILE"
    python -u MatSched/train_ppo.py \
      --problem fjsp --dataset SD1 --num_jobs "$NJ" --num_machines "$NM" \
      --num_layers 2 --no_mid_out --enable_kd \
      --iters 400 --episodes_per_iter 50 --batch_size "$BS" \
      --val_path "$VAL_PATH" \
      --save_dir "$SAVE_DIR" 2>&1 | tee -a "$LOG_FILE"
  done
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "abl" ]; then
  echo "" | tee -a "$LOG_FILE"
  echo "--- [Part 2] SD1 10x5 Core-Only Ablations & Standalone Baselines ---" | tee -a "$LOG_FILE"
  VAL_10X5="data/FJSP/TNNLS/data_train_vali/SD1/10x5"

  run_abl() {
    local NAME="$1"
    shift 1
    local SAVE_DIR="${OUT_ROOT}/${NAME}"

    echo "" | tee -a "$LOG_FILE"
    echo ">>> [${NAME}] Training (extra flags: $*)..." | tee -a "$LOG_FILE"
    python -u MatSched/train_ppo.py \
      --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
      --no_mid_out \
      --iters 400 --episodes_per_iter 50 --batch_size 50 \
      --val_path "$VAL_10X5" \
      --save_dir "$SAVE_DIR" \
      "$@" 2>&1 | tee -a "$LOG_FILE"
  }

  run_abl "abl_no_cc_10x5"         --num_layers 2 --no_cc --enable_kd
  run_abl "abl_no_m2o_10x5"        --num_layers 2 --no_m2o --enable_kd
  run_abl "abl_pure_l3_10x5"       --num_layers 2
  run_abl "abl_kd_start1_10x5"     --num_layers 2 --enable_kd --kd_start_iter 1
  run_abl "abl_layer1_10x5"        --num_layers 1 --enable_kd
  run_abl "abl_layer3_10x5"        --num_layers 3 --enable_kd
  run_abl "abl_standalone_d32_10x5" --num_layers 2 --fixed_width 32
  run_abl "abl_standalone_d64_10x5" --num_layers 2 --fixed_width 64
fi

echo "" | tee -a "$LOG_FILE"
echo "=== EXP v4 TRAINING DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
