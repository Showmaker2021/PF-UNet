#!/usr/bin/env bash
set -euo pipefail

# Train PGMPO (DAN backbone) on SD1 10x5 for 1600 updates (1600 x 128 = 204,800 trajectories)
# and evaluate BOTH Greedy (1-shot) and Sampling-100 on SD1 (10x5, 30x10, 40x10) + BenchData.

MAX_UPDATES=1600
SAVE_STEP=200
BIT_DIM=7
NUM_ENVS=128
SUFFIX="1600u"
CKPT="baselines/pgmpo/trained_network/SD1/10x5+${SUFFIX}_best.pth"
LOG_FILE="baselines/pgmpo/pgmpo_sd1_10x5_1600u.log"

mkdir -p baselines/pgmpo/trained_network/SD1
: > "$LOG_FILE"

echo "=== Training PGMPO SD1 10x5 (${MAX_UPDATES} updates = 204,800 trajectories) ===" | tee -a "$LOG_FILE"
python baselines/pgmpo/train_pgmpo.py \
  --data_source SD1 \
  --n_j 10 --n_m 5 --low 1 --high 20 \
  --bit_dim "$BIT_DIM" --num_envs "$NUM_ENVS" \
  --num_problems 1 --accmulation_step 1 \
  --max_updates "$MAX_UPDATES" \
  --save_timestep "$SAVE_STEP" \
  --model_suffix "$SUFFIX" 2>&1 | tee -a "$LOG_FILE"

DATASETS=(
  "data/FJSP/TNNLS/SD1/10x5"
  "data/FJSP/TNNLS/SD1/30x10"
  "data/FJSP/TNNLS/SD1/40x10"
  "data/FJSP/TNNLS/BenchData/Brandimarte"
  "data/FJSP/TNNLS/BenchData/Hurink_edata"
  "data/FJSP/TNNLS/BenchData/Hurink_rdata"
  "data/FJSP/TNNLS/BenchData/Hurink_vdata"
)

echo "" | tee -a "$LOG_FILE"
echo "=== [1/2] Greedy (1-shot) Eval ($CKPT) ===" | tee -a "$LOG_FILE"
python baselines/pgmpo/eval_pgmpo.py \
  --ckpt "$CKPT" \
  --datasets "${DATASETS[@]}" \
  --eval_mode greedy \
  --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== [2/2] Sampling-100 Eval ($CKPT) ===" | tee -a "$LOG_FILE"
python baselines/pgmpo/eval_pgmpo.py \
  --ckpt "$CKPT" \
  --datasets "${DATASETS[@]}" \
  --eval_mode sampling \
  --sample_times 100 \
  --bit_dim "$BIT_DIM" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== DONE! Full log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
