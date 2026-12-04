#!/usr/bin/env bash
set -euo pipefail

# Evaluate all trained MatSched-Net FJSP checkpoints across all 3 levels (L=1, 2, 3)
# on SD1, SD2, and BenchData in Sampling-100 mode.

SAMPLE_TIMES="${1:-100}"
BATCH_SIZE=100
LOG_FILE="MatSched/matshed_all_sampling${SAMPLE_TIMES}.log"

: > "$LOG_FILE"
echo "=== MatSched-Net Sampling-${SAMPLE_TIMES} Evaluation (All 3 Levels) ===" | tee -a "$LOG_FILE"

resolve_ckpt() {
  local CANDIDATES="$1"
  IFS='|' read -ra NAMES <<< "$CANDIDATES"
  for NAME in "${NAMES[@]}"; do
    for ROOT in "MatSched/checkpoints" "MatSched/new_result/checkpoints"; do
      if [ -f "${ROOT}/${NAME}/best.pt" ]; then
        echo "${ROOT}/${NAME}/best.pt"
        return 0
      fi
    done
  done
  echo "MatSched/checkpoints/${NAMES[0]}/best.pt"
}

eval_ckpt_all_levels() {
  local LABEL="$1"
  local CKPT_CANDIDATES="$2"
  shift 2
  local DATASETS=("$@")
  local CKPT
  CKPT="$(resolve_ckpt "$CKPT_CANDIDATES")"

  if [ ! -f "$CKPT" ]; then
    echo "[SKIP] Missing checkpoint: $CKPT" | tee -a "$LOG_FILE"
    return
  fi

  for LV in 1 2 3; do
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [${LABEL} | L${LV}] Sampling-${SAMPLE_TIMES} ($CKPT)..." | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level "$LV" \
      --sample_times "$SAMPLE_TIMES" --batch_size "$BATCH_SIZE" \
      --ckpt "$CKPT" \
      --datasets "${DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
}

# -------------------------
# 1. SD1 Main Checkpoints
# -------------------------
eval_ckpt_all_levels "SD1 10x5" \
  "abl_full_10x5|sd1_10x5_kd_L2_400|sd1_10x5_kd_400" \
  "data/FJSP/TNNLS/SD1/10x5" \
  "data/FJSP/TNNLS/SD1/30x10" \
  "data/FJSP/TNNLS/SD1/40x10" \
  "data/FJSP/TNNLS/BenchData/Brandimarte" \
  "data/FJSP/TNNLS/BenchData/Hurink_edata" \
  "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
  "data/FJSP/TNNLS/BenchData/Hurink_vdata"

eval_ckpt_all_levels "SD1 20x5" \
  "sd1_20x5_ppo_kd_L2_400" \
  "data/FJSP/TNNLS/SD1/20x5"

eval_ckpt_all_levels "SD1 15x10" \
  "sd1_15x10_ppo_kd_L2_400_v2|sd1_15x10_ppo_kd_L2_400" \
  "data/FJSP/TNNLS/SD1/15x10" \
  "data/FJSP/TNNLS/BenchData/Brandimarte" \
  "data/FJSP/TNNLS/BenchData/Hurink_edata" \
  "data/FJSP/TNNLS/BenchData/Hurink_rdata" \
  "data/FJSP/TNNLS/BenchData/Hurink_vdata"

eval_ckpt_all_levels "SD1 20x10" \
  "sd1_20x10_ppo_kd_L2_400_v1" \
  "data/FJSP/TNNLS/SD1/20x10" \
  "data/FJSP/TNNLS/SD1/30x10" \
  "data/FJSP/TNNLS/SD1/40x10"

# -------------------------
# 2. SD2 Main Checkpoints
# -------------------------
eval_ckpt_all_levels "SD2 10x5+mix" \
  "sd2_10x5_ppo_kd_L2_400_v1" \
  "data/FJSP/TNNLS/SD2/10x5+mix" \
  "data/FJSP/TNNLS/SD2/30x10+mix" \
  "data/FJSP/TNNLS/SD2/40x10+mix"

eval_ckpt_all_levels "SD2 20x5+mix" \
  "sd2_20x5_ppo_kd_L2_400_v1" \
  "data/FJSP/TNNLS/SD2/20x5+mix"

eval_ckpt_all_levels "SD2 15x10+mix" \
  "sd2_15x10_ppo_kd_L2_400_v1" \
  "data/FJSP/TNNLS/SD2/15x10+mix"

eval_ckpt_all_levels "SD2 20x10+mix" \
  "sd2_20x10_ppo_kd_L2_400" \
  "data/FJSP/TNNLS/SD2/20x10+mix" \
  "data/FJSP/TNNLS/SD2/30x10+mix" \
  "data/FJSP/TNNLS/SD2/40x10+mix"

echo "" | tee -a "$LOG_FILE"
echo "=== DONE! Results saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
