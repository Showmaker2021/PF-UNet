# MatSched-Net

**Nested (Matryoshka) multi-width dispatching policies for Flexible Job Shop Scheduling.**

MatSched-Net trains three dispatching policies π¹, π², π³ of widths **16, 32 and 64** inside
**one checkpoint** (227,172 parameters). The narrower policies are leading-channel prefixes of
the widest one. π³ is trained with reinforcement learning (PPO), and π¹ and π² learn from it by
prefix distillation, both on π³'s own states and on a mixed-capacity buffer (B_mix) of the
states the narrower policies reach themselves. At test time one level `q ∈ {1, 2, 3}` is
picked for the whole episode, trading solution quality for compute without retraining.

The repository also contains the baselines it is compared with (ReSched, PF-UNet, PGMPO) and the
scripts behind every experiment and analysis.

## Repository layout

```text
.
├── MatSched/                  MatSched-Net (the method)
│   ├── model.py               MatSchedNet: nested encoder + per-level policy heads
│   ├── nested.py              Prefix-safe layers (NLinear, NTriLinear, NRMSNorm, attention, FFN)
│   ├── adapter.py             Environment state -> job / machine / feasible-pair tokens
│   ├── rollout.py             Batched rollouts, GAE / returns, minibatching
│   ├── mixed_rollout.py       Mixed-capacity rollout for the B_mix distillation buffer (training only)
│   ├── train_ppo.py           Training: PPO/REINFORCE on π³ + prefix distillation
│   ├── evaluate.py            Fixed-level evaluation (greedy / best-of-N) and ReSched comparison
│   ├── profile_model.py       Parameters, FLOPs and CUDA latency per level
│   ├── configs/matsched_fjsp.py  Environments, dataset loaders, default hyper-parameters
│   ├── controls/              Control baselines (pruning, conventional KD, multi-width ReSched)
│   └── tests/                 Unit and smoke tests
├── envs/                      FJSP / JSSP / FFSP simulators used by MatSched-Net
├── scripts/exp_v5/            Training and evaluation scripts for every paper experiment
├── analysis/                  Inference-only analyses A1–A3, E2–E4 (figures + tables)
├── baselines/                 ReSched (PPO, REINFORCE), PF-UNet, PGMPO; see baselines/README.md
├── docs/                      ARCHITECTURE.md, EXPERIMENTS.md, ANALYSIS.md
├── data/                      FJSP (SD1, SD2, benchmarks, validation sets, OR-Tools references) and JSSP
├── ckpt/                      Pretrained ReSched checkpoints
└── archive/                   Superseded code and notes (not maintained); see archive/README.md
```

MatSched-Net's own checkpoints are written to `MatSched/checkpoints/` (git-ignored).

## Installation

Python 3.10–3.12:

```bash
pip install torch numpy scipy pandas matplotlib tqdm
pip install pytest        # optional, for the tests
```

`pyproject.toml` lists the same dependencies (for `uv sync`). The code runs from the source
tree; it is not an installable package. The datasets are included under `data/`.

## Quick start

Evaluate a trained model at each capacity level (add `--cpu` on a machine without CUDA):

```bash
for q in 1 2 3; do
  python MatSched/evaluate.py --ckpt MatSched/checkpoints/exp_v5/sd1_10x5/best.pt --level $q \
    --datasets data/FJSP/TNNLS/SD1/10x5 data/FJSP/TNNLS/BenchData/Brandimarte
done
```

Train the main SD1 10×5 model (needs a CUDA GPU; takes hours):

```bash
bash scripts/exp_v5/train_sd1_10x5.sh
```

Check that the pipeline works on CPU in about a minute (the results are meaningless):

```bash
python -u MatSched/train_ppo.py --dmax 64 --head_dim 8 --num_layers 2 --no_mid_out --enable_kd \
  --kd_start_iter 0 --dagger_episodes 4 --iters 2 --episodes_per_iter 8 --batch_size 8 --val_every 1 \
  --val_path data/FJSP/TNNLS/data_train_vali/SD1/10x5 --cpu --no_bf16 --save_dir /tmp/matsched_smoke
python -m pytest            # MatSched/tests
```

All entry points resolve data paths against the repository root, so they work from any directory.

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): state encoding, nested parameterisation, backbone, training objective, configuration switches.
* [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): which script trains which checkpoint, and how to evaluate.
* [docs/ANALYSIS.md](docs/ANALYSIS.md): the A1–A3 and E2–E4 analyses, the checkpoints they need, and their outputs.
* [baselines/README.md](baselines/README.md): running ReSched, PF-UNet and PGMPO.

## Acknowledgements

The scheduling environments, data pipeline and ReSched baseline come from
[ReSched](https://openreview.net/forum?id=s5pWbwf2tk) (MIT licence, see `LICENSE`):

```bibtex
@inproceedings{xiaoresched,
  title     = {RESCHED: Rethinking Flexible Job Shop Scheduling from a Transformer-based Architecture with Simplified States},
  author    = {Xiao, Xiangjie and Cao, Zhiguang and Zhang, Cong and Song, Wen},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=s5pWbwf2tk}
}
```
