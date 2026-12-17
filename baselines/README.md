# Baselines

Third-party and earlier methods compared against MatSched-Net. They are self-contained: each
folder has its own copy of the scheduling environment, and MatSched-Net does not import from
here except for the ReSched comparison (`MatSched/evaluate.py --mode resched` and
`MatSched/controls/multiwidth_resched.py`).

| Folder | Method | Origin |
| :--- | :--- | :--- |
| `resched_ppo/` | ReSched (PPO) and PF-UNet (`resched_ppo/pfunet/`) | [ReSched, ICLR 2026](https://openreview.net/forum?id=s5pWbwf2tk), MIT licence; PF-UNet added in this repository |
| `resched_reinforce/` | ReSched (REINFORCE); also runs PF-UNet | ReSched |
| `pgmpo/` | PGMPO (DANIEL backbone + bit-conditioned policies) | PGMPO |
| `mcga_megnn/` | MCGA-PPO (*Applied Soft Computing* 2025) and ME-GNN (*Computers & Industrial Engineering* 2024) | Reimplemented on shared `FJSPEnv` equal-budget PPO protocol |

Pretrained ReSched checkpoints are in `ckpt/PPO/` and `ckpt/REINFORCE/{FJSP,JSSP,FFSP}/`
(see `ckpt/README.md` for the `Old-*.pth` compatibility note).
The upstream ReSched README is kept as [README_RESCHED.md](README_RESCHED.md).

## Working directory and paths

The ReSched code (`resched_ppo/`, `resched_reinforce/`) uses paths relative to its own folder,
such as `../../data/...` and `../../ckpt/...`. The entry points below change into that
folder themselves, so **dataset paths you pass to them are relative to
`baselines/resched_ppo/` or `baselines/resched_reinforce/`**, for example
`../../data/FJSP/TNNLS/SD1/10x5`. The PGMPO scripts are run from the repository root.

## Entry points

```bash
# ReSched / PF-UNet: train and test (FJSP)
python baselines/train_resched.py --algo ppo --model resched --size 10x5 --dataset SD1
python baselines/test_resched.py --algo ppo --model resched --model-path ckpt/PPO/SD1-10x05.pth \
  --dataset-path ../../data/FJSP/TNNLS/SD1/10x5
python baselines/run_all_resched.py --algo ppo --model pfunet        # all sizes sequentially

# ReSched with an exact epoch budget (equal-budget comparison; jssp / fjsp / ffsp)
python baselines/train_resched_ppo_budget.py --problem fjsp --epochs 400
python baselines/train_resched_reinforce_budget.py --problem fjsp --epochs 400

# Upstream usage: edit PROBLEM in SchedulingMain.py, then
cd baselines/resched_ppo && python SchedulingMain.py

# PGMPO (from the repository root)
bash baselines/pgmpo/run_sd1_10x5_1600u.sh
```

`--model-path` may be absolute or relative to the directory you run the command from.

## Tests

PF-UNet has its own tests: `cd baselines/resched_ppo && python -m pytest pfunet/tests`.
On Apple Silicon, `test_baseline_unchanged` fails with a CPU/MPS device mismatch. That is a
device-selection issue in the test, not a path problem.
