#!/usr/bin/env bash
set -euo pipefail

# Train PGMPO (DAN backbone) sequentially on all 8 settings:
# SD1 & SD2 x (10x5, 20x5, 15x10, 20x10) with 1200 updates (153,600 trajectories each),
# and immediately evaluate BOTH Greedy (1-shot) and Sampling-100.

MAX_UPDATES=1200
SAVE_STEP=200
BIT_DIM=7
NUM_ENVS=128
SUFFIX="1200u"
LOG_FILE="PGMPO_baseline/pgmpo_all_1200u.log"

mkdir -p PGMPO_baseline/trained_network/SD1 PGMPO_baseline/trained_network/SD2
: > "$LOG_FILE"

echo "=== Starting PGMPO Sequential Train + Greedy & Sampling-100 Eval (${MAX_UPDATES} updates = 153,600 traj) ===" | tee -a "$LOG_FILE"

# -------------------------
# 1. SD1 (low=1, high=20)
# -------------------------
for sz in "10 5" "20 5" "15 10" "20 10"; do
  set -- $sz
  NJ=$1
  NM=$2
  TAG="${NJ}x${NM}"
  CKPT="PGMPO_baseline/trained_network/SD1/${TAG}+${SUFFIX}_best.pth"

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [SD1 ${TAG}] Training (${MAX_UPDATES} updates = 153,600 traj)..." | tee -a "$LOG_FILE"
  python PGMPO_baseline/train_pgmpo.py \
    --data_source SD1 \
    --n_j "$NJ" --n_m "$NM" --low 1 --high 20 \
    --bit_dim "$BIT_DIM" --num_envs "$NUM_ENVS" \
    --num_problems 1 --accmulation_step 1 \
    --max_updates "$MAX_UPDATES" \
    --save_timestep "$SAVE_STEP" \
    --model_suffix "$SUFFIX" 2>&1 | tee -a "$LOG_FILE"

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

  echo ">>> [SD1 ${TAG}] Greedy (1-shot) Eval ($CKPT)..." | tee -a "$LOG_FILE"
  python PGMPO_baseline/eval_pgmpo.py \
    --ckpt "$CKPT" \
    --datasets "${DATASETS[@]}" \
    --eval_mode greedy \
    --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"

  echo ">>> [SD1 ${TAG}] Sampling-100 Eval ($CKPT)..." | tee -a "$LOG_FILE"
  python PGMPO_baseline/eval_pgmpo.py \
    --ckpt "$CKPT" \
    --datasets "${DATASETS[@]}" \
    --eval_mode sampling \
    --sample_times 100 \
    --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"
done

# -------------------------
# 2. SD2 (low=1, high=99, mix)
# -------------------------
for sz in "10 5" "20 5" "15 10" "20 10"; do
  set -- $sz
  NJ=$1
  NM=$2
  TAG="${NJ}x${NM}+mix"
  CKPT="PGMPO_baseline/trained_network/SD2/${TAG}+${SUFFIX}_best.pth"

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [SD2 ${TAG}] Training (${MAX_UPDATES} updates = 153,600 traj)..." | tee -a "$LOG_FILE"
  python PGMPO_baseline/train_pgmpo.py \
    --data_source SD2 --data_suffix mix \
    --n_j "$NJ" --n_m "$NM" --low 1 --high 99 \
    --bit_dim "$BIT_DIM" --num_envs "$NUM_ENVS" \
    --num_problems 1 --accmulation_step 1 \
    --max_updates "$MAX_UPDATES" \
    --save_timestep "$SAVE_STEP" \
    --model_suffix "$SUFFIX" 2>&1 | tee -a "$LOG_FILE"

  if [ "$NJ" = "10" ] || { [ "$NJ" = "20" ] && [ "$NM" = "10" ]; }; then
    DATASETS=(
      "data/FJSP/TNNLS/SD2/${TAG}"
      "data/FJSP/TNNLS/SD2/30x10+mix"
      "data/FJSP/TNNLS/SD2/40x10+mix"
    )
  else
    DATASETS=("data/FJSP/TNNLS/SD2/${TAG}")
  fi

  echo ">>> [SD2 ${TAG}] Greedy (1-shot) Eval ($CKPT)..." | tee -a "$LOG_FILE"
  python PGMPO_baseline/eval_pgmpo.py \
    --ckpt "$CKPT" \
    --datasets "${DATASETS[@]}" \
    --eval_mode greedy \
    --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"

  echo ">>> [SD2 ${TAG}] Sampling-100 Eval ($CKPT)..." | tee -a "$LOG_FILE"
  python PGMPO_baseline/eval_pgmpo.py \
    --ckpt "$CKPT" \
    --datasets "${DATASETS[@]}" \
    --eval_mode sampling \
    --sample_times 100 \
    --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "=== ALL DONE! Full log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
