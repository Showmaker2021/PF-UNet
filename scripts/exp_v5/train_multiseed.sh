#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # run from the repository root

# Run the remaining 2 seeds (123, 2026; seed 42 already exists in exp_v5) for the core multi-width
# claims required in Section 5 of the plan:
#   - Nested (d=16/32/64)
#   - Independent (d=64 pure_l3, d=32, d=16)
#   - Separate-student KD (d=16, d=32 from that seed's pure_l3)
#   - E4 no-B_mix ablation (alpha_dag = 0)
# Usage: bash scripts/exp_v5/train_multiseed.sh

OUT_ROOT="MatSched/checkpoints/exp_v5/seeds"
VAL_10X5="data/FJSP/TNNLS/data_train_vali/SD1/10x5"
LOG_FILE="${OUT_ROOT}/multiseed_v5.log"
EVAL_DATASETS=(
  "data/FJSP/TNNLS/SD1/10x5"
  "data/FJSP/TNNLS/SD1/30x10"
  "data/FJSP/TNNLS/SD1/40x10"
  "data/FJSP/TNNLS/BenchData/Brandimarte"
)

mkdir -p "$OUT_ROOT"
: > "$LOG_FILE"

for SEED in 123 2026; do
  echo "==================== SEED ${SEED} ====================" | tee -a "$LOG_FILE"

  # 1. Nested (ours)
  NEST_DIR="${OUT_ROOT}/nested_s${SEED}"
  if [ ! -f "${NEST_DIR}/best.pt" ]; then
    python -u MatSched/train_ppo.py \
      --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
      --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
      --iters 400 --episodes_per_iter 50 --batch_size 50 --seed "$SEED" \
      --val_path "$VAL_10X5" --save_dir "$NEST_DIR" 2>&1 | tee -a "$LOG_FILE"
  fi
  for LV in 1 2 3; do
    echo ">>> [nested_s${SEED} | L${LV}]" | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py --mode matsched --problem fjsp --level "$LV" \
      --sample_times 1 --batch_size 100 --ckpt "${NEST_DIR}/best.pt" \
      --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done

  # 2. E4 no-B_mix (alpha_dag = 0)
  NOBMIX_DIR="${OUT_ROOT}/no_bmix_s${SEED}"
  if [ ! -f "${NOBMIX_DIR}/best.pt" ]; then
    python -u MatSched/train_ppo.py \
      --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
      --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
      --dagger_episodes 8 --dagger_weight 0.0 \
      --iters 400 --episodes_per_iter 50 --batch_size 50 --seed "$SEED" \
      --val_path "$VAL_10X5" --save_dir "$NOBMIX_DIR" 2>&1 | tee -a "$LOG_FILE"
  fi
  for LV in 1 2 3; do
    echo ">>> [no_bmix_s${SEED} | L${LV}]" | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py --mode matsched --problem fjsp --level "$LV" \
      --sample_times 1 --batch_size 100 --ckpt "${NOBMIX_DIR}/best.pt" \
      --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done

  # 3. Independent d=64 (pure_l3) -- also serves as teacher for Separate-student KD
  PURE_DIR="${OUT_ROOT}/pure_l3_s${SEED}"
  if [ ! -f "${PURE_DIR}/best.pt" ]; then
    python -u MatSched/train_ppo.py \
      --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
      --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out \
      --iters 400 --episodes_per_iter 50 --batch_size 50 --seed "$SEED" \
      --val_path "$VAL_10X5" --save_dir "$PURE_DIR" 2>&1 | tee -a "$LOG_FILE"
  fi
  echo ">>> [pure_l3_s${SEED} | L3]" | tee -a "$LOG_FILE"
  python -u MatSched/evaluate.py --mode matsched --problem fjsp --level 3 \
    --sample_times 1 --batch_size 100 --ckpt "${PURE_DIR}/best.pt" \
    --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"

  # 4. Independent d=16, d=32
  for W in 16 32; do
    IND_DIR="${OUT_ROOT}/standalone_d${W}_s${SEED}"
    if [ ! -f "${IND_DIR}/best.pt" ]; then
      python -u MatSched/train_ppo.py \
        --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
        --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --fixed_width "$W" \
        --iters 400 --episodes_per_iter 50 --batch_size 50 --seed "$SEED" \
        --val_path "$VAL_10X5" --save_dir "$IND_DIR" 2>&1 | tee -a "$LOG_FILE"
    fi
    echo ">>> [standalone_d${W}_s${SEED} | L3]" | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py --mode matsched --problem fjsp --level 3 \
      --sample_times 1 --batch_size 100 --ckpt "${IND_DIR}/best.pt" \
      --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done

  # 5. Separate-student KD d=16, d=32
  for W in 16 32; do
    SKD_DIR="${OUT_ROOT}/conv_kd_d${W}_s${SEED}"
    if [ ! -f "${SKD_DIR}/best.pt" ]; then
      python -u MatSched/controls/conventional_kd.py \
        --teacher_ckpt "${PURE_DIR}/best.pt" --student_width "$W" \
        --iters 300 --batch_size 50 --seed "$SEED" \
        --val_path "$VAL_10X5" --save_dir "$SKD_DIR" 2>&1 | tee -a "$LOG_FILE"
    fi
    echo ">>> [conv_kd_d${W}_s${SEED} | L3]" | tee -a "$LOG_FILE"
    python -u MatSched/evaluate.py --mode matsched --problem fjsp --level 3 \
      --sample_times 1 --batch_size 100 --ckpt "${SKD_DIR}/best.pt" \
      --datasets "${EVAL_DATASETS[@]}" 2>&1 | tee -a "$LOG_FILE"
  done
done

echo "=== MULTI-SEED EXP_V5 DONE! Log saved to $LOG_FILE ===" | tee -a "$LOG_FILE"
