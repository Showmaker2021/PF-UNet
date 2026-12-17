#!/usr/bin/env bash
set -euo pipefail

# Train & evaluate all 16 journal baseline models (8 MCGA-PPO + 8 ME-GNN).
bash baselines/mcga_megnn/run_mcga_8models.sh all
bash baselines/mcga_megnn/run_megnn_8models.sh all
