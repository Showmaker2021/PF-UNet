#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # run from the repository root

# Experiment v5 (pilot on SD1 10x5): Core-only (--no_mid_out) with narrower nested widths
# d = (16, 32, 64) and head_dim = 8 (so L1/L2/L3 have 2/4/8 heads).
# Usage: bash scripts/exp_v5/train_sd1_10x5.sh

OUT_DIR="MatSched/checkpoints/exp_v5/sd1_10x5"
mkdir -p "$OUT_DIR"
LOG_FILE="${OUT_DIR}/train_eval.log"
: > "$LOG_FILE"

echo "=== Training exp_v5 SD1 10x5 (dmax=64 -> 16/32/64, head_dim=8, no_mid_out) ===" | tee -a "$LOG_FILE"

python -u MatSched/train_ppo.py \
  --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
  --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
  --iters 400 --episodes_per_iter 50 --batch_size 50 \
  --val_path data/FJSP/TNNLS/data_train_vali/SD1/10x5 \
  --save_dir "$OUT_DIR" 2>&1 | tee -a "$LOG_FILE"

for TAG in best last; do
  CKPT="${OUT_DIR}/${TAG}.pt"
  for LV in 1 2 3; do
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [exp_v5 sd1_10x5 | ${TAG}.pt | L${LV}]" | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level "$LV" \
      --sample_times 1 --batch_size 100 \
      --ckpt "$CKPT" \
      --datasets data/FJSP/TNNLS/SD1/10x5 \
                 data/FJSP/TNNLS/SD1/30x10 \
                 data/FJSP/TNNLS/SD1/40x10 \
                 data/FJSP/TNNLS/BenchData/Brandimarte 2>&1 | tee -a "$LOG_FILE"
  done
done

echo "" | tee -a "$LOG_FILE"
echo "=== EXP v5 10x5 DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
