#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # run from the repository root

# Train & immediately evaluate exp_v5 (d=16/32/64, head_dim=8, --no_mid_out)
# on SD1: 20x5, 15x10, 20x10 (10x5 already trained in exp_v5/sd1_10x5).
# Usage: bash scripts/exp_v5/train_sd1_sizes.sh

OUT_ROOT="MatSched/checkpoints/exp_v5"
mkdir -p "$OUT_ROOT"
LOG_FILE="${OUT_ROOT}/train_exp_v5_sd1.log"
: > "$LOG_FILE"

echo "=== Training & Evaluating exp_v5 SD1 (20x5, 15x10, 20x10) ===" | tee -a "$LOG_FILE"

run_sd1() {
  local NJ="$1"
  local NM="$2"
  local BS="$3"
  shift 3
  local EVAL_DATASETS=("$@")
  local SAVE_DIR="${OUT_ROOT}/sd1_${NJ}x${NM}"
  local VAL_PATH="data/FJSP/TNNLS/data_train_vali/SD1/${NJ}x${NM}"

  if [ -f "${SAVE_DIR}/best.pt" ]; then
    echo ">>> [sd1_${NJ}x${NM}] Found existing best.pt, skipping training..." | tee -a "$LOG_FILE"
  else
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [sd1_${NJ}x${NM}] Training v5 (iters=400, ep=50, bs=${BS}, val=${VAL_PATH})..." | tee -a "$LOG_FILE"
    python -u MatSched/train_ppo.py \
      --problem fjsp --dataset SD1 --num_jobs "$NJ" --num_machines "$NM" \
      --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
      --iters 400 --episodes_per_iter 50 --batch_size "$BS" \
      --val_path "$VAL_PATH" \
      --save_dir "$SAVE_DIR" 2>&1 | tee -a "$LOG_FILE"
  fi

  for LV in 1 2 3; do
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [sd1_${NJ}x${NM} | best.pt | L${LV}] Greedy Eval..." | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level "$LV" \
      --sample_times 1 --batch_size 100 \
      --ckpt "${SAVE_DIR}/best.pt" \
      --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
}

run_sd1 20 5 50 \
  "data/FJSP/TNNLS/SD1/20x5"

run_sd1 15 10 25 \
  "data/FJSP/TNNLS/SD1/15x10" \
  "data/FJSP/TNNLS/BenchData/Brandimarte" \
  "data/FJSP/TNNLS/BenchData/Hurink_edata" \
  "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
  "data/FJSP/TNNLS/BenchData/Hurink_vdata"

run_sd1 20 10 25 \
  "data/FJSP/TNNLS/SD1/20x10" \
  "data/FJSP/TNNLS/SD1/30x10" \
  "data/FJSP/TNNLS/SD1/40x10"

echo "" | tee -a "$LOG_FILE"
echo "=== EXP v5 SD1 (20x5, 15x10, 20x10) DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
