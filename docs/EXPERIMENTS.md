# Reproducing the Experiments (exp_v5)

All paper experiments use the **exp_v5** configuration of MatSched-Net:
core-only encoder (`--no_mid_out`), nested widths **16 / 32 / 64** (`--dmax 64`),
`--head_dim 8`, 2 layers (227,172 parameters), FJSP SD1/SD2 data.

Every script in `scripts/exp_v5/` can be launched from any directory. It changes to the
repository root first and writes to `MatSched/checkpoints/exp_v5/<run>/` (`best.pt`, `last.pt`
and a log). Scripts skip a run whose `best.pt` already exists only where noted below.

> **Hardware.** Training needs a CUDA GPU (bf16 autocast is enabled by default). Every command
> also runs on CPU (`--cpu --no_bf16` for `train_ppo.py`, `--cpu` for `evaluate.py`), which is
> fine for smoke tests and evaluation but far too slow for full training.

## 1. Training

| Script | What it trains | Output folders (`MatSched/checkpoints/exp_v5/…`) |
| :--- | :--- | :--- |
| `train_sd1_10x5.sh` | Main nested model, SD1 10×5 | `sd1_10x5` |
| `train.sh main` | Main model on the other SD1 sizes (skips `sd1_10x5` if present) | `sd1_<J>x<M>` |
| `train.sh abl` | 6 ablations + 2 standalone widths on SD1 10×5 | `abl_no_cc_10x5`, `abl_no_m2o_10x5`, `abl_pure_l3_10x5`, `abl_kd_start1_10x5`, `abl_layer1_10x5`, `abl_layer3_10x5`, `abl_standalone_d16_10x5`, `abl_standalone_d32_10x5` |
| `train_remaining_ablations.sh` | The same ablations in priority order (pure-L3 first) | subset of the `abl_*` folders above |
| `train_sd1_sizes.sh` / `train_sd2_sizes.sh` | Main model on SD1 20×5, 15×10, 20×10 / SD2 10×5–20×10, then greedy eval | `sd1_<J>x<M>`, `sd2_<J>x<M>` |
| `train_controls.sh` | Reviewer/advisor controls: RL on all widths, joint RL+KD, slimmable network, conventional KD, multi-width ReSched; plus post-training pruning (evaluation only). Pruning and conventional KD use `abl_pure_l3_10x5` as teacher, so train it first | `ctrl_rl_all_10x5`, `ctrl_joint_rl_kd_10x5`, `ctrl_slimmable_10x5`, `ctrl_conv_kd_d{16,32}_10x5`, `ctrl_mw_resched_10x5` |
| `train_multiseed.sh` | Extra seeds (123, 2026) of nested, independent, separate-KD and no-B_mix runs | `seeds/…_s<seed>` |

Ablation flags map to model switches documented in [ARCHITECTURE.md](ARCHITECTURE.md#5-configuration-switches-constructor-arguments-stored-in-every-checkpoints-cfgmodel).
The **E4 no-B_mix control** (`ctrl_no_bmix_10x5`, `--dagger_weight 0.0`) is trained by
`analysis/run_e234.sh` when it is missing.

### Training a single model by hand

```bash
python -u MatSched/train_ppo.py \
  --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
  --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
  --iters 400 --episodes_per_iter 50 --batch_size 50 \
  --val_path data/FJSP/TNNLS/data_train_vali/SD1/10x5 \
  --save_dir MatSched/checkpoints/exp_v5/sd1_10x5
```

Validation always uses `data_train_vali/…`, so the test sets under `SD1/`, `SD2/` and
`BenchData/` stay unseen during training. `python MatSched/train_ppo.py --help` lists every option.

**CPU smoke test** (about a minute; checks the whole PPO + KD + B_mix pipeline, not the results):

```bash
python -u MatSched/train_ppo.py --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
  --kd_start_iter 0 --dagger_episodes 4 --iters 2 --episodes_per_iter 8 --batch_size 8 --val_every 1 \
  --val_path data/FJSP/TNNLS/data_train_vali/SD1/10x5 --cpu --no_bf16 --save_dir /tmp/matsched_smoke
```

## 2. Evaluation

A capacity level is fixed for the whole episode: `--level 1|2|3` selects width 16, 32 or 64.

```bash
# Greedy, one level, several test sets
python MatSched/evaluate.py --ckpt MatSched/checkpoints/exp_v5/sd1_10x5/best.pt --level 1 \
  --datasets data/FJSP/TNNLS/SD1/10x5 data/FJSP/TNNLS/BenchData/Brandimarte

# Best-of-100 sampling
python MatSched/evaluate.py --ckpt MatSched/checkpoints/exp_v5/sd1_10x5/best.pt --level 3 --sample_times 100 \
  --datasets data/FJSP/TNNLS/SD1/10x5

# ReSched baseline with the same environment, data and timing
python MatSched/evaluate.py --mode resched --ckpt ckpt/PPO/SD1-10x05.pth --datasets data/FJSP/TNNLS/SD1/10x5
```

`bash scripts/exp_v5/eval_sampling.sh [N] [sd1|sd2|all]` runs best-of-N sampling for every
exp_v5 main model at all three levels.

The gap is `mean(makespan / reference − 1) × 100`, where the reference makespans come from
`data/FJSP/TNNLS/or_solution/` (SD1/SD2) or `BenchData/BenchDataSolution.csv` (benchmarks).

## 3. Analyses

Mechanistic and probing analyses (A1–A3, E2–E4) are inference-only. See [ANALYSIS.md](ANALYSIS.md).
