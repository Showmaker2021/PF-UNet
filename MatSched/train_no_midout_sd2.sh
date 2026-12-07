#!/usr/bin/env bash
set -euo pipefail

# Train MatSched-Net ablation (--no_mid_out) on SD2: 10x5, 20x5, 15x10, 20x10
# using separate validation data (data_train_vali) and _v2 checkpoint paths.

LOG_FILE="MatSched/abl_no_midout_sd2_v2.log"
: > "$LOG_FILE"

echo "=== Training MatSched-Net no_midout on SD2 (v2, val=data_train_vali) ===" | tee -a "$LOG_FILE"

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
  SAVE_DIR="MatSched/checkpoints/abl_no_midout_sd2_${NJ}x${NM}_v2"
  VAL_PATH="data/FJSP/TNNLS/data_train_vali/SD2/${NJ}x${NM}+mix"

  echo "" | tee -a "$LOG_FILE"
  echo ">>> [SD2 ${NJ}x${NM}] Training no_midout (iters=400, ep=50, bs=${BS}, val=${VAL_PATH})..." | tee -a "$LOG_FILE"
  python -u MatSched/train_ppo.py \
    --problem fjsp --dataset SD2 --num_jobs "$NJ" --num_machines "$NM" \
    --num_layers 2 --no_mid_out --enable_kd \
    --iters 400 --episodes_per_iter 50 --batch_size "$BS" \
    --val_path "$VAL_PATH" \
    --save_dir "$SAVE_DIR" 2>&1 | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "=== SD2 no_midout (v2) DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
