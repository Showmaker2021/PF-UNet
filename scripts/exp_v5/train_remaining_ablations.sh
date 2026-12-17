#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # run from the repository root

# Run the remaining 5 exp_v5 (d=16/32/64, head_dim=8, --no_mid_out) ablations on SD1 10x5
# in priority order:
#   1. pure_l3        (does Matryoshka KD hurt L3?)
#   2. standalone_d16 (fair comparison for L1)
#   3. standalone_d32 (fair comparison for L2)
#   4. kd_start1      (why delayed KD warmup matters)
#   5. layer3         (L=2 vs L=3)
# Usage: bash scripts/exp_v5/train_remaining_ablations.sh

OUT_ROOT="MatSched/checkpoints/exp_v5"
mkdir -p "$OUT_ROOT"
LOG_FILE="${OUT_ROOT}/train_exp_v5_rest.log"
: > "$LOG_FILE"

VAL_10X5="data/FJSP/TNNLS/data_train_vali/SD1/10x5"
EVAL_DATASETS=(
  "data/FJSP/TNNLS/SD1/10x5"
  "data/FJSP/TNNLS/SD1/30x10"
  "data/FJSP/TNNLS/SD1/40x10"
  "data/FJSP/TNNLS/BenchData/Brandimarte"
)

run_abl() {
  local NAME="$1"
  shift 1
  local SAVE_DIR="${OUT_ROOT}/${NAME}"

  if [ -f "${SAVE_DIR}/best.pt" ]; then
    echo ">>> [${NAME}] Found existing best.pt, skipping..." | tee -a "$LOG_FILE"
    return
  fi

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [${NAME}] Training (extra flags: $*)..." | tee -a "$LOG_FILE"
  python -u MatSched/train_ppo.py \
    --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
    --dmax 64 --head_dim 8 --no_mid_out \
    --iters 400 --episodes_per_iter 50 --batch_size 50 \
    --val_path "$VAL_10X5" \
    --save_dir "$SAVE_DIR" \
    "$@" 2>&1 | tee -a "$LOG_FILE"

  echo ">>> [${NAME}] Greedy Eval (L3)..." | tee -a "$LOG_FILE"
  python -u MatSched/evaluate.py \
    --mode matsched --problem fjsp --level 3 \
    --sample_times 1 --batch_size 100 \
    --ckpt "${SAVE_DIR}/best.pt" \
    --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
}

echo "=== Running Remaining 5 exp_v5 Ablations (Priority Order) ===" | tee -a "$LOG_FILE"

run_abl "abl_pure_l3_10x5"        --num_layers 2
run_abl "abl_standalone_d16_10x5" --num_layers 2 --fixed_width 16
run_abl "abl_standalone_d32_10x5" --num_layers 2 --fixed_width 32
run_abl "abl_kd_start1_10x5"      --num_layers 2 --enable_kd --kd_start_iter 1
run_abl "abl_layer3_10x5"         --num_layers 3 --enable_kd

echo "" | tee -a "$LOG_FILE"
echo "=== REMAINING 5 EXP v5 ABLATIONS DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
