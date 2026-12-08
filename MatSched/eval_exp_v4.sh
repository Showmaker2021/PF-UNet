#!/usr/bin/env bash
set -euo pipefail

# Evaluate all Experiment v4 checkpoints under MatSched/checkpoints/exp_v4.
# Usage:
#   bash MatSched/eval_exp_v4.sh               # eval best.pt, Greedy (sample_times=1), all
#   bash MatSched/eval_exp_v4.sh last          # eval last.pt, Greedy, all
#   bash MatSched/eval_exp_v4.sh best 100      # eval best.pt, Sampling-100, main models
#   bash MatSched/eval_exp_v4.sh best 1 main   # eval best.pt, Greedy, main models only
#   bash MatSched/eval_exp_v4.sh best 1 abl    # eval best.pt, Greedy, ablations only

CKPT_TAG="${1:-best}"
SAMPLE_TIMES="${2:-1}"
MODE="${3:-all}"
CKPT_FILE="${CKPT_TAG}.pt"
BATCH_SIZE=100
OUT_ROOT="MatSched/checkpoints/exp_v4"
TAG_MODE=$([ "$SAMPLE_TIMES" -gt 1 ] && echo "s${SAMPLE_TIMES}" || echo "greedy")
LOG_FILE="${OUT_ROOT}/eval_exp_v4_${CKPT_TAG}_${TAG_MODE}_${MODE}.log"

mkdir -p "$OUT_ROOT"
: > "$LOG_FILE"
echo "=== Evaluating exp_v4 (${CKPT_FILE}, sample_times=${SAMPLE_TIMES}, mode=${MODE}) ===" | tee -a "$LOG_FILE"

eval_ckpt() {
  local LABEL="$1"
  local CKPT="$2"
  local LEVELS="$3"
  shift 3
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

if [ "$MODE" = "all" ] || [ "$MODE" = "main" ]; then
  eval_ckpt "sd1_10x5" "${OUT_ROOT}/sd1_10x5/${CKPT_FILE}" "1 2 3" \
    "data/FJSP/TNNLS/SD1/10x5" \
    "data/FJSP/TNNLS/SD1/30x10" \
    "data/FJSP/TNNLS/SD1/40x10" \
    "data/FJSP/TNNLS/BenchData/Brandimarte" \
    "data/FJSP/TNNLS/BenchData/Hurink_edata" \
    "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
    "data/FJSP/TNNLS/BenchData/Hurink_vdata"

  eval_ckpt "sd1_20x5" "${OUT_ROOT}/sd1_20x5/${CKPT_FILE}" "1 2 3" \
    "data/FJSP/TNNLS/SD1/20x5"

  eval_ckpt "sd1_15x10" "${OUT_ROOT}/sd1_15x10/${CKPT_FILE}" "1 2 3" \
    "data/FJSP/TNNLS/SD1/15x10" \
    "data/FJSP/TNNLS/BenchData/Brandimarte" \
    "data/FJSP/TNNLS/BenchData/Hurink_edata" \
    "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
    "data/FJSP/TNNLS/BenchData/Hurink_vdata"

  eval_ckpt "sd1_20x10" "${OUT_ROOT}/sd1_20x10/${CKPT_FILE}" "1 2 3" \
    "data/FJSP/TNNLS/SD1/20x10" \
    "data/FJSP/TNNLS/SD1/30x10" \
    "data/FJSP/TNNLS/SD1/40x10"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "abl" ]; then
  ABL_DATASETS=(
    "data/FJSP/TNNLS/SD1/10x5"
    "data/FJSP/TNNLS/SD1/30x10"
    "data/FJSP/TNNLS/SD1/40x10"
    "data/FJSP/TNNLS/BenchData/Brandimarte"
  )
  for NAME in \
    "abl_no_cc_10x5" \
    "abl_no_m2o_10x5" \
    "abl_pure_l3_10x5" \
    "abl_kd_start1_10x5" \
    "abl_layer1_10x5" \
    "abl_layer3_10x5" \
    "abl_standalone_d32_10x5" \
    "abl_standalone_d64_10x5"
  do
    eval_ckpt "$NAME" "${OUT_ROOT}/${NAME}/${CKPT_FILE}" "3" "${ABL_DATASETS[@]}"
  done
fi

echo "" | tee -a "$LOG_FILE"
echo "=== EXP v4 EVAL DONE! Results saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
