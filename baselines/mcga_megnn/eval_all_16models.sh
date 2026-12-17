#!/usr/bin/env bash
set -euo pipefail

# Evaluate all 16 checkpoints (8 MCGA-PPO + 8 ME-GNN) in Greedy (1) or Sampling-100 (100) mode.
# Usage:
#   bash baselines/mcga_megnn/eval_all_16models.sh        # Greedy (sample_times=1)
#   bash baselines/mcga_megnn/eval_all_16models.sh 100    # Sampling-100

SAMPLE_TIMES="${1:-1}"
TAG=$([ "$SAMPLE_TIMES" -gt 1 ] && echo "s${SAMPLE_TIMES}" || echo "greedy")
OUT_ROOT="baselines/mcga_megnn/checkpoints"
mkdir -p "$OUT_ROOT"
LOG_FILE="${OUT_ROOT}/eval_16models_${TAG}.log"
: > "$LOG_FILE"

eval_one() {
  local ARCH="$1"
  local NAME="$2"
  shift 2
  local CKPT="${OUT_ROOT}/${ARCH}/${NAME}/best.pt"
  if [ ! -f "$CKPT" ]; then
    echo "[SKIP] Missing $CKPT" | tee -a "$LOG_FILE"
    return
  fi
  echo "" | tee -a "$LOG_FILE"
  echo ">>> [${ARCH^^} ${NAME} | sample_times=${SAMPLE_TIMES}]" | tee -a "$LOG_FILE"
  python -u baselines/mcga_megnn/train_eval.py \
    --mode eval --ckpt "$CKPT" --sample_times "$SAMPLE_TIMES" \
    --eval_datasets "$@" 2>&1 | tee -a "$LOG_FILE"
}

for ARCH in mcga megnn; do
  eval_one "$ARCH" sd1_10x5 \
    "data/FJSP/TNNLS/SD1/10x5" "data/FJSP/TNNLS/SD1/30x10" "data/FJSP/TNNLS/SD1/40x10" \
    "data/FJSP/TNNLS/BenchData/Brandimarte" "data/FJSP/TNNLS/BenchData/Hurink_edata" \
    "data/FJSP/TNNLS/BenchData/Hurink_rdata" "data/FJSP/TNNLS/BenchData/Hurink_vdata"
  eval_one "$ARCH" sd1_20x5 "data/FJSP/TNNLS/SD1/20x5"
  eval_one "$ARCH" sd1_15x10 \
    "data/FJSP/TNNLS/SD1/15x10" "data/FJSP/TNNLS/BenchData/Brandimarte" \
    "data/FJSP/TNNLS/BenchData/Hurink_edata" "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
    "data/FJSP/TNNLS/BenchData/Hurink_vdata"
  eval_one "$ARCH" sd1_20x10 "data/FJSP/TNNLS/SD1/20x10" "data/FJSP/TNNLS/SD1/30x10" "data/FJSP/TNNLS/SD1/40x10"

  eval_one "$ARCH" sd2_10x5 "data/FJSP/TNNLS/SD2/10x5+mix" "data/FJSP/TNNLS/SD2/30x10+mix" "data/FJSP/TNNLS/SD2/40x10+mix"
  eval_one "$ARCH" sd2_20x5 "data/FJSP/TNNLS/SD2/20x5+mix"
  eval_one "$ARCH" sd2_15x10 "data/FJSP/TNNLS/SD2/15x10+mix"
  eval_one "$ARCH" sd2_20x10 "data/FJSP/TNNLS/SD2/20x10+mix" "data/FJSP/TNNLS/SD2/30x10+mix" "data/FJSP/TNNLS/SD2/40x10+mix"
done

echo "" | tee -a "$LOG_FILE"
echo "=== DONE! Results saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
