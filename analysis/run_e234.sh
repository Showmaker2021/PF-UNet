#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."  # run from the repository root

# Entry script for Mechanistic Analyses E3, E2, and E4.
# Usage:
#   bash analysis/run_e234.sh            # Train E4 no-B_mix control (if missing), then run E3 + E2 + E4
#   bash analysis/run_e234.sh eval_only  # Run E3 + E2 immediately without training E4
#   bash analysis/run_e234.sh e3a_indep  # Only add the independent d=16 student to E3A (vs nested pi3) and replot
#   bash analysis/run_e234.sh own_teacher  # Fig. 3: each 16-wide student vs its own teacher (needs
#                                          # abl_pure_l3_10x5, ctrl_conv_kd_d16_10x5, abl_standalone_d16_10x5)

MODE="${1:-full}"

if [ "$MODE" = "own_teacher" ]; then
  python -u analysis/run_e234.py --mode own_teacher
  exit 0
fi
if [ "$MODE" = "e3a_indep" ]; then
  python -u analysis/run_e234.py --mode e3a_indep
  exit 0
fi
NO_BMIX_DIR="MatSched/checkpoints/exp_v5/ctrl_no_bmix_10x5"

if [ "$MODE" != "eval_only" ] && [ ! -f "${NO_BMIX_DIR}/best.pt" ]; then
  echo "=== [E4 Control] Training alpha_dag=0 (auxiliary rollouts kept for matched compute) ==="
  python -u MatSched/train_ppo.py \
    --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
    --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
    --dagger_episodes 8 --dagger_weight 0.0 \
    --iters 400 --episodes_per_iter 50 --batch_size 50 \
    --val_path data/FJSP/TNNLS/data_train_vali/SD1/10x5 \
    --save_dir "$NO_BMIX_DIR"
fi

python -u analysis/run_e234.py --mode all
