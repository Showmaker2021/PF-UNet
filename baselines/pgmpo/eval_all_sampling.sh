#!/usr/bin/env bash
set -euo pipefail

# Evaluate all trained PGMPO (1200u) checkpoints on SD1, SD2, and BenchData in Sampling-100 mode.

SUFFIX="${1:-1200u}"
BIT_DIM=7
SAMPLE_TIMES=100
LOG_FILE="baselines/pgmpo/pgmpo_all_sampling${SAMPLE_TIMES}.log"

: > "$LOG_FILE"
echo "=== PGMPO Sampling-${SAMPLE_TIMES} Evaluation (suffix=${SUFFIX}) ===" | tee -a "$LOG_FILE"

# -------------------------
# 1. SD1
# -------------------------
for sz in "10 5" "20 5" "15 10" "20 10"; do
  set -- $sz
  NJ=$1
  NM=$2
  TAG="${NJ}x${NM}"
  CKPT="baselines/pgmpo/trained_network/SD1/${TAG}+${SUFFIX}_best.pth"

  if [ ! -f "$CKPT" ]; then
    echo "[SKIP] Missing checkpoint: $CKPT" | tee -a "$LOG_FILE"
    continue
  fi

  if [ "$TAG" = "10x5" ]; then
    DATASETS=(
      "data/FJSP/TNNLS/SD1/10x5"
      "data/FJSP/TNNLS/SD1/30x10"
      "data/FJSP/TNNLS/SD1/40x10"
      "data/FJSP/TNNLS/BenchData/Brandimarte"
      "data/FJSP/TNNLS/BenchData/Hurink_edata"
      "data/FJSP/TNNLS/BenchData/Hurink_rdata"
      "data/FJSP/TNNLS/BenchData/Hurink_vdata"
    )
  elif [ "$TAG" = "15x10" ]; then
    DATASETS=(
      "data/FJSP/TNNLS/SD1/15x10"
      "data/FJSP/TNNLS/BenchData/Brandimarte"
      "data/FJSP/TNNLS/BenchData/Hurink_edata"
      "data/FJSP/TNNLS/BenchData/Hurink_rdata"
      "data/FJSP/TNNLS/BenchData/Hurink_vdata"
    )
  elif [ "$TAG" = "20x10" ]; then
    DATASETS=(
      "data/FJSP/TNNLS/SD1/20x10"
      "data/FJSP/TNNLS/SD1/30x10"
      "data/FJSP/TNNLS/SD1/40x10"
    )
  else
    DATASETS=("data/FJSP/TNNLS/SD1/${TAG}")
  fi

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [PGMPO SD1 ${TAG}] Sampling-${SAMPLE_TIMES} ($CKPT)..." | tee -a "$LOG_FILE"
  python -u baselines/pgmpo/eval_pgmpo.py \
    --ckpt "$CKPT" \
    --datasets "${DATASETS[@]}" \
    --eval_mode sampling \
    --sample_times "$SAMPLE_TIMES" \
    --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"
done

# -------------------------
# 2. SD2 (+mix)
# -------------------------
for sz in "10 5" "20 5" "15 10" "20 10"; do
  set -- $sz
  NJ=$1
  NM=$2
  TAG="${NJ}x${NM}+mix"
  CKPT="baselines/pgmpo/trained_network/SD2/${TAG}+${SUFFIX}_best.pth"

  if [ ! -f "$CKPT" ]; then
    echo "[SKIP] Missing checkpoint: $CKPT" | tee -a "$LOG_FILE"
    continue
  fi

  if [ "$NJ" = "10" ] || { [ "$NJ" = "20" ] && [ "$NM" = "10" ]; }; then
    DATASETS=(
      "data/FJSP/TNNLS/SD2/${TAG}"
      "data/FJSP/TNNLS/SD2/30x10+mix"
      "data/FJSP/TNNLS/SD2/40x10+mix"
    )
  else
    DATASETS=("data/FJSP/TNNLS/SD2/${TAG}")
  fi

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [PGMPO SD2 ${TAG}] Sampling-${SAMPLE_TIMES} ($CKPT)..." | tee -a "$LOG_FILE"
  python -u baselines/pgmpo/eval_pgmpo.py \
    --ckpt "$CKPT" \
    --datasets "${DATASETS[@]}" \
    --eval_mode sampling \
    --sample_times "$SAMPLE_TIMES" \
    --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "=== DONE! Results saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
