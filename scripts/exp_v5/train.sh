#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # run from the repository root

# Experiment v5: Core-only (--no_mid_out) with d=(16, 32, 64) and head_dim=8.
# Usage:
#   bash scripts/exp_v5/train.sh abl     # run 6 ablations + 2 standalone (d=16, 32) on SD1 10x5
#   bash scripts/exp_v5/train.sh main    # run SD1 main sizes (skips sd1_10x5 if best.pt exists)
#   bash scripts/exp_v5/train.sh all     # run both main and abl

MODE="${1:-abl}"
OUT_ROOT="MatSched/checkpoints/exp_v5"
mkdir -p "$OUT_ROOT"
LOG_FILE="${OUT_ROOT}/train_exp_v5_${MODE}.log"
: > "$LOG_FILE"

EVAL_DATASETS=(
  "data/FJSP/TNNLS/SD1/10x5"
  "data/FJSP/TNNLS/SD1/30x10"
  "data/FJSP/TNNLS/SD1/40x10"
  "data/FJSP/TNNLS/BenchData/Brandimarte"
)

echo "=== Experiment v5 (d=16/32/64, head_dim=8, mode=${MODE}, out=${OUT_ROOT}) ===" | tee -a "$LOG_FILE"

if [ "$MODE" = "all" ] || [ "$MODE" = "main" ]; then
  echo "" | tee -a "$LOG_FILE"
  echo "--- [Part 1] SD1 Core-Only (--no_mid_out, dmax=64, head_dim=8) Main Models ---" | tee -a "$LOG_FILE"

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

    if [ -f "${SAVE_DIR}/best.pt" ]; then
      echo ">>> [sd1_${NJ}x${NM}] Found existing best.pt, skipping..." | tee -a "$LOG_FILE"
      continue
    fi

    echo "" | tee -a "$LOG_FILE"
    echo ">>> [sd1_${NJ}x${NM}] Training v5 (iters=400, ep=50, bs=${BS}, val=${VAL_PATH})..." | tee -a "$LOG_FILE"
    python -u MatSched/train_ppo.py \
      --problem fjsp --dataset SD1 --num_jobs "$NJ" --num_machines "$NM" \
      --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
      --iters 400 --episodes_per_iter 50 --batch_size "$BS" \
      --val_path "$VAL_PATH" \
      --save_dir "$SAVE_DIR" 2>&1 | tee -a "$LOG_FILE"
  done
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "abl" ]; then
  echo "" | tee -a "$LOG_FILE"
  echo "--- [Part 2] SD1 10x5 Core-Only v5 Ablations & Standalone (d=16, 32) ---" | tee -a "$LOG_FILE"
  VAL_10X5="data/FJSP/TNNLS/data_train_vali/SD1/10x5"

  run_abl() {
    local NAME="$1"
    shift 1
    local SAVE_DIR="${OUT_ROOT}/${NAME}"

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

  run_abl "abl_no_cc_10x5"          --num_layers 2 --no_cc --enable_kd
  run_abl "abl_no_m2o_10x5"         --num_layers 2 --no_m2o --enable_kd
  run_abl "abl_pure_l3_10x5"        --num_layers 2
  run_abl "abl_kd_start1_10x5"      --num_layers 2 --enable_kd --kd_start_iter 1
  run_abl "abl_layer1_10x5"         --num_layers 1 --enable_kd
  run_abl "abl_layer3_10x5"         --num_layers 3 --enable_kd
  run_abl "abl_standalone_d16_10x5" --num_layers 2 --fixed_width 16
  run_abl "abl_standalone_d32_10x5" --num_layers 2 --fixed_width 32
fi

echo "" | tee -a "$LOG_FILE"
echo "=== EXP v5 (${MODE}) DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
