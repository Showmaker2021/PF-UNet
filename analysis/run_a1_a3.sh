#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."  # run from the repository root

# Run all A1-A3 probing analyses (inference only) and generate CSVs, figures, and analysis/README_A1_A3.md.
# Usage: bash analysis/run_a1_a3.sh
python -u analysis/run_a1_a3.py \
  --ckpt MatSched/checkpoints/exp_v5/sd1_10x5/best.pt \
  --slimmable_ckpt MatSched/checkpoints/exp_v5/ctrl_slimmable_10x5/best.pt \
  --timing_n 10 \
  --seed 42
