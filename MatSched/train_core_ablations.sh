#!/usr/bin/env bash
set -euo pipefail

# Train all 6 Table-4 ablations + 2 standalone (d=32, 64) baselines on Core-only (--no_mid_out) SD1 10x5
# using separate validation set (data_train_vali/SD1/10x5), and evaluate Greedy on Table-4 benchmarks.

VAL_PATH="data/FJSP/TNNLS/data_train_vali/SD1/10x5"
OUT_ROOT="MatSched/checkpoints/ablation_result"
mkdir -p "$OUT_ROOT"
LOG_FILE="${OUT_ROOT}/abl_core_10x5.log"
EVAL_DATASETS=(
  "data/FJSP/TNNLS/SD1/10x5"
  "data/FJSP/TNNLS/SD1/30x10"
  "data/FJSP/TNNLS/SD1/40x10"
  "data/FJSP/TNNLS/BenchData/Brandimarte"
)

: > "$LOG_FILE"
echo "=== Core-Only (--no_mid_out) Ablations & Standalone Baselines (SD1 10x5, val=${VAL_PATH}) ===" | tee -a "$LOG_FILE"

run_abl() {
  local NAME="$1"
  local EVAL_LV="$2"
  shift 2
  local SAVE_DIR="${OUT_ROOT}/${NAME}"

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [${NAME}] Training (extra flags: $*)..." | tee -a "$LOG_FILE"
  python -u MatSched/train_ppo.py \
    --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
    --no_mid_out \
    --iters 400 --episodes_per_iter 50 --batch_size 50 \
    --val_path "$VAL_PATH" \
    --save_dir "$SAVE_DIR" \
    "$@" 2>&1 | tee -a "$LOG_FILE"

  echo ">>> [${NAME}] Greedy Eval (L${EVAL_LV})..." | tee -a "$LOG_FILE"
  python -u MatSched/evaluate.py \
    --mode matsched --problem fjsp --level "$EVAL_LV" \
    --sample_times 1 --batch_size 100 \
    --ckpt "${SAVE_DIR}/best.pt" \
    --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
}

# 1. Six Table-4 Ablations
run_abl "abl_core_no_cc_10x5"      3 --num_layers 2 --no_cc --enable_kd
run_abl "abl_core_no_m2o_10x5"     3 --num_layers 2 --no_m2o --enable_kd
run_abl "abl_core_pure_l3_10x5"    3 --num_layers 2
run_abl "abl_core_kd_start1_10x5"  3 --num_layers 2 --enable_kd --kd_start_iter 1
run_abl "abl_core_layer1_10x5"     3 --num_layers 1 --enable_kd
run_abl "abl_core_layer3_10x5"     3 --num_layers 3 --enable_kd

# 2. Standalone Matryoshka Baselines (d=32, d=64) -- always eval with --level 3 because fixed_width trains heads["3"]
run_abl "abl_core_standalone_d32_10x5" 3 --num_layers 2 --fixed_width 32
run_abl "abl_core_standalone_d64_10x5" 3 --num_layers 2 --fixed_width 64

# 3. Also evaluate Full Core (v2) at L1, L2, L3 if already trained
FULL_CKPT="MatSched/checkpoints/abl_no_midout_sd1_10x5_v2/best.pt"
if [ -f "$FULL_CKPT" ]; then
  for LV in 1 2 3; do
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [abl_no_midout_sd1_10x5_v2] Greedy Eval (L${LV})..." | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level "$LV" \
      --sample_times 1 --batch_size 100 \
      --ckpt "$FULL_CKPT" \
      --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
fi

echo "" | tee -a "$LOG_FILE"
echo "=== ALL CORE ABLATIONS DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
