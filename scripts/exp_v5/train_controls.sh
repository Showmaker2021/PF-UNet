#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # run from the repository root

# Run all 6 additional advisor-requested control experiments on SD1 10x5 (exp_v5, d=16/32/64):
#   1. Post-training pruning (pure_l3 -> d=16, 32)
#   2. RL for all widths (--slimmable_rl)
#   3. Joint RL + KD (--enable_kd --kd_mode both)
#   4. Standard slimmable network (--slimmable_concat --slimmable_rl --shared_head)
#   5. Conventional KD (independent teacher pure_l3 -> independent student d=16, 32)
#   6. Multi-width ReSched (nested 16/32/64 ReSched backbone + inner KD)
# Usage: bash scripts/exp_v5/train_controls.sh

OUT_ROOT="MatSched/checkpoints/exp_v5"
LOG_FILE="${OUT_ROOT}/advisor_controls.log"
VAL_10X5="data/FJSP/TNNLS/data_train_vali/SD1/10x5"
TEACHER_CKPT="${OUT_ROOT}/abl_pure_l3_10x5/best.pt"
EVAL_DATASETS=(
  "data/FJSP/TNNLS/SD1/10x5"
  "data/FJSP/TNNLS/SD1/30x10"
  "data/FJSP/TNNLS/SD1/40x10"
  "data/FJSP/TNNLS/BenchData/Brandimarte"
)

mkdir -p "$OUT_ROOT"
: > "$LOG_FILE"

eval_3lv() {
  local NAME="$1"
  local CKPT="$2"
  for LV in 1 2 3; do
    echo ">>> [${NAME} | L${LV} | Greedy]" | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level "$LV" \
      --sample_times 1 --batch_size 100 \
      --ckpt "$CKPT" \
      --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
}

echo "=== [1/6] Post-training Pruning ===" | tee -a "$LOG_FILE"
if [ -f "$TEACHER_CKPT" ]; then
  python -u MatSched/controls/post_pruning.py \
    --ckpt "$TEACHER_CKPT" --widths 16 32 \
    --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
else
  echo "[SKIP] Missing $TEACHER_CKPT" | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== [2/6] RL for All Widths (--slimmable_rl) ===" | tee -a "$LOG_FILE"
python -u MatSched/train_ppo.py \
  --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
  --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out \
  --slimmable_rl --iters 400 --episodes_per_iter 50 --batch_size 50 \
  --val_path "$VAL_10X5" --save_dir "${OUT_ROOT}/ctrl_rl_all_10x5" 2>&1 | tee -a "$LOG_FILE"
eval_3lv "ctrl_rl_all_10x5" "${OUT_ROOT}/ctrl_rl_all_10x5/best.pt"

echo "" | tee -a "$LOG_FILE"
echo "=== [3/6] Joint RL + KD (--kd_mode both) ===" | tee -a "$LOG_FILE"
python -u MatSched/train_ppo.py \
  --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
  --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out \
  --enable_kd --kd_mode both --iters 400 --episodes_per_iter 50 --batch_size 50 \
  --val_path "$VAL_10X5" --save_dir "${OUT_ROOT}/ctrl_joint_rl_kd_10x5" 2>&1 | tee -a "$LOG_FILE"
eval_3lv "ctrl_joint_rl_kd_10x5" "${OUT_ROOT}/ctrl_joint_rl_kd_10x5/best.pt"

echo "" | tee -a "$LOG_FILE"
echo "=== [4/6] Standard Slimmable Network ===" | tee -a "$LOG_FILE"
python -u MatSched/train_ppo.py \
  --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
  --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out \
  --slimmable_concat --slimmable_rl --shared_head \
  --iters 400 --episodes_per_iter 50 --batch_size 50 \
  --val_path "$VAL_10X5" --save_dir "${OUT_ROOT}/ctrl_slimmable_10x5" 2>&1 | tee -a "$LOG_FILE"
eval_3lv "ctrl_slimmable_10x5" "${OUT_ROOT}/ctrl_slimmable_10x5/best.pt"

echo "" | tee -a "$LOG_FILE"
echo "=== [5/6] Conventional KD (independent teacher -> student d=16, 32) ===" | tee -a "$LOG_FILE"
if [ -f "$TEACHER_CKPT" ]; then
  for W in 16 32; do
    S_DIR="${OUT_ROOT}/ctrl_conv_kd_d${W}_10x5"
    python -u MatSched/controls/conventional_kd.py \
      --teacher_ckpt "$TEACHER_CKPT" --student_width "$W" \
      --iters 300 --batch_size 50 --val_path "$VAL_10X5" --save_dir "$S_DIR" 2>&1 | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py \
      --mode matsched --problem fjsp --level 3 \
      --sample_times 1 --batch_size 100 \
      --ckpt "${S_DIR}/best.pt" --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
else
  echo "[SKIP] Missing $TEACHER_CKPT" | tee -a "$LOG_FILE"
fi

echo "" | tee -a "$LOG_FILE"
echo "=== [6/6] Multi-width ReSched ===" | tee -a "$LOG_FILE"
python -u MatSched/controls/multiwidth_resched.py \
  --iters 400 --batch_size 50 --val_path "$VAL_10X5" \
  --save_dir "${OUT_ROOT}/ctrl_mw_resched_10x5" 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=== ALL 6 ADVISOR CONTROLS DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
