# MatSched-Net

**Matryoshka Policy Learning for Flexible Job Shop Scheduling (FJSP & JSSP)**

MatSched-Net learns three nested scheduling policies ($\pi^{(1)}, \pi^{(2)}, \pi^{(3)}$) of widths $(16, 32, 64)$ inside a **single shared checkpoint** (`227,172` parameters). At evaluation time, a fixed capacity level $q \in \{1, 2, 3\}$ is selected before each episode and remains fixed throughout decoding (no dynamic router).

---

## Repository Structure

```text
.
├── Architecture.md                  # Detailed model & training architecture
├── README.md                        # Setup, training, and evaluation guide
├── pyproject.toml                   # Python project metadata
├── envs/                            # Standalone FJSP & JSSP simulation environments
│   ├── SchedulingEnvironment.py
│   ├── SchedulingGenerator.py
│   └── SD1FJSPGenerator.py
└── MatSched/                        # MatSched-Net implementation
    ├── adapter.py                   # Compact state encoder (job, machine, pair tokens)
    ├── model.py                     # MatSchedNet (nested prefix widths + NTriLinear + MHA)
    ├── nested.py                    # Prefix-safe NLinear, NTriLinear, NRMSNorm, NAttn, NFFN
    ├── rollout.py                   # Synchronous batched rollout + GAE / REINFORCE returns
    ├── mixed_rollout.py             # Training-only mixed-capacity rollout helper (B_mix)
    ├── train_ppo.py                 # PPO (FJSP) / REINFORCE (JSSP) + prefix KD trainer
    ├── evaluate.py                  # Fixed-capacity greedy / sampling evaluator
    └── configs/matsched_fjsp.py     # Dataset/benchmark loaders & default hyperparameters
```

---

## Quick Start

### 1. Environment
Python $\ge 3.10$ with PyTorch, NumPy, and Pandas:
```bash
pip install torch numpy pandas
```

### 2. Data Placement
Place the FJSP (`SD1`, `SD2`, `BenchData`, `data_train_vali`, `or_solution`) and JSSP (`L2D/Vali`, `L2D/BenchDataNmpy`) datasets under `data/`:
```text
data/
├── FJSP/TNNLS/{SD1, SD2, BenchData, data_train_vali, or_solution}
└── JSSP/L2D/{Vali, BenchDataNmpy}
```

### 3. Training

**FJSP (PPO + inner-model prefix distillation):**
```bash
python -u MatSched/train_ppo.py \
  --problem fjsp --dataset SD1 --num_jobs 10 --num_machines 5 \
  --dmax 64 --head_dim 8 --num_layers 2 --enable_kd \
  --iters 400 --episodes_per_iter 50 --batch_size 50 \
  --val_path data/FJSP/TNNLS/data_train_vali/SD1/10x5 \
  --save_dir checkpoints/fjsp_sd1_10x5
```
*(For `SD2`, pass `--dataset SD2` and `--val_path data/FJSP/TNNLS/data_train_vali/SD2/10x5+mix`. For `15x10` / `20x10`, use `--batch_size 25`.)*

**JSSP (REINFORCE or PPO on 10x10):**
```bash
python -u MatSched/train_ppo.py \
  --problem jssp --algo reinforce --num_jobs 10 --num_machines 10 \
  --dmax 64 --head_dim 8 --num_layers 2 --enable_kd \
  --iters 2000 --episodes_per_iter 500 --batch_size 50 \
  --lr 3e-4 --lr_min 5e-5 --kd_start_iter 500 --val_every 100 \
  --val_path data/JSSP/L2D/Vali/generatedData10_10_Seed200.npy \
  --val_batch_size 200 \
  --save_dir checkpoints/jssp_10x10_rf
```

### 4. Evaluation (Fixed Capacity Level $q \in \{1, 2, 3\}$)

**FJSP (Greedy at Level 3):**
```bash
python -u MatSched/evaluate.py \
  --problem fjsp --level 3 --sample_times 1 --batch_size 100 \
  --ckpt checkpoints/fjsp_sd1_10x5/best.pt \
  --datasets data/FJSP/TNNLS/SD1/10x5 \
             data/FJSP/TNNLS/SD1/30x10 \
             data/FJSP/TNNLS/SD1/40x10 \
             data/FJSP/TNNLS/BenchData/Brandimarte
```

**JSSP (Greedy at Level 3 on Taillard / DMU):**
```bash
python -u MatSched/evaluate.py \
  --problem jssp --level 3 --sample_times 1 --batch_size 100 \
  --ckpt checkpoints/jssp_10x10_rf/best.pt \
  --datasets data/JSSP/L2D/BenchDataNmpy/tai15x15.npy \
             data/JSSP/L2D/BenchDataNmpy/dmu20x15.npy
```
*(Set `--level 1`, `2`, or `3` to select $d \in \{16, 32, 64\}$ from the same checkpoint.)*
