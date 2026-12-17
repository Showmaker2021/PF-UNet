#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # run from the repository root

# Sampling evaluation (default: best-of-100) for all exp_v5 SD1 & SD2 models across L1, L2, L3.
# Usage:
#   bash scripts/exp_v5/eval_sampling.sh          # Sampling-100, all 8 models (SD1 + SD2), L1/L2/L3
#   bash scripts/exp_v5/eval_sampling.sh 100 sd1  # Sampling-100, SD1 only
#   bash scripts/exp_v5/eval_sampling.sh 100 sd2  # Sampling-100, SD2 only

SAMPLE_TIMES="${1:-100}"
MODE="${2:-all}"
BATCH_SIZE=100
OUT_ROOT="MatSched/checkpoints/exp_v5"
LOG_FILE="${OUT_ROOT}/eval_exp_v5_s${SAMPLE_TIMES}_${MODE}.log"

mkdir -p "$OUT_ROOT"
: > "$LOG_FILE"
echo "=== Sampling-${SAMPLE_TIMES} Eval for exp_v5 (mode=${MODE}, levels=1,2,3) ===" | tee -a "$LOG_FILE"

eval_ckpt() {
  local LABEL="$1"
  local CKPT="$2"
  shift 2
  local DATASETS=("$@")

  if [ ! -f "$CKPT" ]; then
    echo "[SKIP] Missing checkpoint: $CKPT" | tee -a "$LOG_FILE"
    return
  fi

  for LV in 1 2 3; do
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [${LABEL} | S${SAMPLE_TIMES} | L${LV}] (${CKPT})..." | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level "$LV" \
      --sample_times "$SAMPLE_TIMES" --batch_size "$BATCH_SIZE" \
      --ckpt "$CKPT" \
      --datasets "${DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
}

if [ "$MODE" = "all" ] || [ "$MODE" = "sd1" ]; then
  eval_ckpt "exp_v5 SD1 10x5" "${OUT_ROOT}/sd1_10x5/best.pt" \
    "data/FJSP/TNNLS/SD1/10x5" \
    "data/FJSP/TNNLS/SD1/30x10" \
    "data/FJSP/TNNLS/SD1/40x10" \
    "data/FJSP/TNNLS/BenchData/Brandimarte" \
    "data/FJSP/TNNLS/BenchData/Hurink_edata" \
    "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
    "data/FJSP/TNNLS/BenchData/Hurink_vdata"

  eval_ckpt "exp_v5 SD1 20x5" "${OUT_ROOT}/sd1_20x5/best.pt" \
    "data/FJSP/TNNLS/SD1/20x5"

  eval_ckpt "exp_v5 SD1 15x10" "${OUT_ROOT}/sd1_15x10/best.pt" \
    "data/FJSP/TNNLS/SD1/15x10" \
    "data/FJSP/TNNLS/BenchData/Brandimarte" \
    "data/FJSP/TNNLS/BenchData/Hurink_edata" \
    "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
    "data/FJSP/TNNLS/BenchData/Hurink_vdata"

  eval_ckpt "exp_v5 SD1 20x10" "${OUT_ROOT}/sd1_20x10/best.pt" \
    "data/FJSP/TNNLS/SD1/20x10" \
    "data/FJSP/TNNLS/SD1/30x10" \
    "data/FJSP/TNNLS/SD1/40x10"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "sd2" ]; then
  eval_ckpt "exp_v5 SD2 10x5" "${OUT_ROOT}/sd2_10x5/best.pt" \
    "data/FJSP/TNNLS/SD2/10x5+mix" \
    "data/FJSP/TNNLS/SD2/30x10+mix" \
    "data/FJSP/TNNLS/SD2/40x10+mix"

  eval_ckpt "exp_v5 SD2 20x5" "${OUT_ROOT}/sd2_20x5/best.pt" \
    "data/FJSP/TNNLS/SD2/20x5+mix"

  eval_ckpt "exp_v5 SD2 15x10" "${OUT_ROOT}/sd2_15x10/best.pt" \
    "data/FJSP/TNNLS/SD2/15x10+mix"

  eval_ckpt "exp_v5 SD2 20x10" "${OUT_ROOT}/sd2_20x10/best.pt" \
    "data/FJSP/TNNLS/SD2/20x10+mix" \
    "data/FJSP/TNNLS/SD2/30x10+mix" \
    "data/FJSP/TNNLS/SD2/40x10+mix"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== EXP v5 SAMPLING-${SAMPLE_TIMES} DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
