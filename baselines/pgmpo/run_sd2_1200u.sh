#!/usr/bin/env bash
set -euo pipefail

# Train PGMPO (DAN backbone) on SD2 (10x5, 20x5, 15x10, 20x10, +mix) with 1200 updates (153,600 traj each),
# and immediately evaluate Greedy (1-shot).

MAX_UPDATES=1200
SAVE_STEP=200
BIT_DIM=7
NUM_ENVS=128
SUFFIX="1200u"
LOG_FILE="baselines/pgmpo/pgmpo_sd2_1200u.log"

mkdir -p baselines/pgmpo/trained_network/SD2
: > "$LOG_FILE"

echo "=== Starting PGMPO SD2 Sequential Train + Greedy Eval (${MAX_UPDATES} updates = 153,600 traj) ===" | tee -a "$LOG_FILE"

# -------------------------
# SD2 (low=1, high=99, mix)
# -------------------------
for sz in "10 5" "20 5" "15 10" "20 10"; do
  set -- $sz
  NJ=$1
  NM=$2
  TAG="${NJ}x${NM}+mix"
  CKPT="baselines/pgmpo/trained_network/SD2/${TAG}+${SUFFIX}_best.pth"

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [SD2 ${TAG}] Training (${MAX_UPDATES} updates = 153,600 traj)..." | tee -a "$LOG_FILE"
  python baselines/pgmpo/train_pgmpo.py \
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
  python baselines/pgmpo/eval_pgmpo.py \
    --ckpt "$CKPT" \
    --datasets "${DATASETS[@]}" \
    --eval_mode greedy \
    --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "=== SD2 ALL DONE! Full log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
