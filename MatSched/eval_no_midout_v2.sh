#!/usr/bin/env bash
set -euo pipefail

# Evaluate all abl_no_midout_*_v2 checkpoints (SD1 & SD2) across levels (default: L1, L2, L3).
# Usage:
#   bash MatSched/eval_no_midout_v2.sh          # Greedy (1-shot), all 3 levels
#   bash MatSched/eval_no_midout_v2.sh 1 3      # Greedy (1-shot), L3 only
#   bash MatSched/eval_no_midout_v2.sh 100      # Sampling-100, all 3 levels

SAMPLE_TIMES="${1:-1}"
LEVELS="${2:-1 2 3}"
BATCH_SIZE=100
TAG_MODE=$([ "$SAMPLE_TIMES" -gt 1 ] && echo "s${SAMPLE_TIMES}" || echo "greedy")
LOG_FILE="MatSched/abl_no_midout_v2_eval_${TAG_MODE}.log"

: > "$LOG_FILE"
echo "=== Evaluating no_midout_v2 (sample_times=${SAMPLE_TIMES}, levels=${LEVELS}) ===" | tee -a "$LOG_FILE"

eval_ckpt() {
  local LABEL="$1"
  local CKPT="$2"
  shift 2
  local DATASETS=("$@")

  if [ ! -f "$CKPT" ]; then
    echo "[SKIP] Missing checkpoint: $CKPT" | tee -a "$LOG_FILE"
    return
  fi

  for LV in $LEVELS; do
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [${LABEL} | L${LV}] (${CKPT})..." | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level "$LV" \
      --sample_times "$SAMPLE_TIMES" --batch_size "$BATCH_SIZE" \
      --ckpt "$CKPT" \
      --datasets "${DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
}

# SD1
eval_ckpt "no_midout SD1 10x5" \
  "MatSched/checkpoints/abl_no_midout_sd1_10x5_v2/best.pt" \
  "data/FJSP/TNNLS/SD1/10x5" \
  "data/FJSP/TNNLS/SD1/30x10" \
  "data/FJSP/TNNLS/SD1/40x10" \
  "data/FJSP/TNNLS/BenchData/Brandimarte" \
  "data/FJSP/TNNLS/BenchData/Hurink_edata" \
  "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
  "data/FJSP/TNNLS/BenchData/Hurink_vdata"

eval_ckpt "no_midout SD1 20x5" \
  "MatSched/checkpoints/abl_no_midout_sd1_20x5_v2/best.pt" \
  "data/FJSP/TNNLS/SD1/20x5"

eval_ckpt "no_midout SD1 15x10" \
  "MatSched/checkpoints/abl_no_midout_sd1_15x10_v2/best.pt" \
  "data/FJSP/TNNLS/SD1/15x10" \
  "data/FJSP/TNNLS/BenchData/Brandimarte" \
  "data/FJSP/TNNLS/BenchData/Hurink_edata" \
  "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
  "data/FJSP/TNNLS/BenchData/Hurink_vdata"

eval_ckpt "no_midout SD1 20x10" \
  "MatSched/checkpoints/abl_no_midout_sd1_20x10_v2/best.pt" \
  "data/FJSP/TNNLS/SD1/20x10" \
  "data/FJSP/TNNLS/SD1/30x10" \
  "data/FJSP/TNNLS/SD1/40x10"

# SD2 (+mix)
eval_ckpt "no_midout SD2 10x5+mix" \
  "MatSched/checkpoints/abl_no_midout_sd2_10x5_v2/best.pt" \
  "data/FJSP/TNNLS/SD2/10x5+mix" \
  "data/FJSP/TNNLS/SD2/30x10+mix" \
  "data/FJSP/TNNLS/SD2/40x10+mix"

eval_ckpt "no_midout SD2 20x5+mix" \
  "MatSched/checkpoints/abl_no_midout_sd2_20x5_v2/best.pt" \
  "data/FJSP/TNNLS/SD2/20x5+mix"

eval_ckpt "no_midout SD2 15x10+mix" \
  "MatSched/checkpoints/abl_no_midout_sd2_15x10_v2/best.pt" \
  "data/FJSP/TNNLS/SD2/15x10+mix"

eval_ckpt "no_midout SD2 20x10+mix" \
  "MatSched/checkpoints/abl_no_midout_sd2_20x10_v2/best.pt" \
  "data/FJSP/TNNLS/SD2/20x10+mix" \
  "data/FJSP/TNNLS/SD2/30x10+mix" \
  "data/FJSP/TNNLS/SD2/40x10+mix"

echo "" | tee -a "$LOG_FILE"
echo "=== DONE! Results saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
