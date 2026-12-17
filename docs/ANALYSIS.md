# Analyses (A1–A3, E2–E4)

The analysis scripts in `analysis/` only run inference (`torch.no_grad()`, no training) on
trained checkpoints. They use a GPU if one is available and otherwise run on CPU, which is slower
but works. Outputs go to `results/` (CSV), `figures/` (PDF + PNG, IJCAI single-column style) and
a generated `analysis/README_*.md`; reruns overwrite them, so back them up first if needed:

```bash
cp -r results results_backup && cp -r figures figures_backup
```

The one exception to "inference only" is `analysis/run_e234.sh` in its default mode, which first
trains the E4 control `ctrl_no_bmix_10x5` if its `best.pt` is missing.

## Checkpoints used

All paths are under `MatSched/checkpoints/exp_v5/` and are the scripts' defaults.

| Checkpoint | Role | Used by |
| :--- | :--- | :--- |
| `sd1_10x5` | Nested model (π¹/π² students, π³ teacher) | all analyses |
| `abl_standalone_d16_10x5` | Independently trained width-16 policy (dashed lines) | A2/A3, E3A, E2 |
| `abl_pure_l3_10x5` | Width-64 model trained without KD (teacher of the controls) | E3A control arm, E2 |
| `ctrl_conv_kd_d16_10x5` | Separate-student KD | E2 |
| `ctrl_no_bmix_10x5` | Same as nested but `--dagger_weight 0` | E4 |
| `ctrl_slimmable_10x5` | Slimmable network | A1 (optional line) |

## A1–A3: probing (`analysis/run_a1_a3.py`)

* **A1**: gap vs. encoder width `d ∈ {8, …, 64}` (prefix-sliced), with parameter counts and
  batch-size-1 latency on GPU and CPU.
* **A2**: top-1 agreement and KL(π³‖π^q) along π³'s greedy trajectories, vs. episode progress
  and vs. the number of feasible actions.
* **A3**: disagreement rate of π¹, π² and the independent width-16 policy, binned by π³'s
  normalised entropy (deciles) and by π³'s top-1 probability, using the same bins as E3A.

```bash
bash analysis/run_a1_a3.sh                    # full run
python -u analysis/run_a1_a3.py --reuse       # reuse saved A1 / A2–A3 results where possible
```

`--reuse` loads `results/a1_width_sweep.csv` and the saved step records. It reruns the
A2/A3 rollout automatically when the saved records lack a column the current code needs.

## E2–E4: mechanistic analyses (`analysis/run_e234.py`)

* **E3A**: counterfactual makespan cost of a student's disagreement with π³, against π³'s
  second choice and a random action, binned by π³'s top-1 probability. Students: π¹, π², and
  the independent width-16 policy against the same nested π³ teacher.
* **E3B**: exact telescoping decomposition of `C(π^q) − C(π³)` into per-step costs (asserted
  to machine precision).
* **E2**: agreement on identical π³-visited states for nested, separate-student KD and
  independent students, with paired per-instance bootstrap CIs on confident states.
* **E4**: state-distribution drift (KL on teacher vs. student states) with and without B_mix.

```bash
bash analysis/run_e234.sh             # trains ctrl_no_bmix_10x5 if missing, then E3 + E2 + E4
bash analysis/run_e234.sh eval_only   # skip that training step
bash analysis/run_e234.sh e3a_indep   # only add the independent width-16 student to E3A and replot
python -u analysis/run_e234.py --mode e3   # or e2, e4, all
```

`e3a_indep` merges its rows into an existing `results/e3a_sampled_costs.csv`, so run `--mode e3`
once before using it.

## Outputs used for the paper figure

| Panel | File |
| :--- | :--- |
| (a) disagreement vs. π³ confidence | `figures/a3_disagreement_vs_top1.pdf` |
| (b–d) disagreement cost | `figures/e3_disagreement_cost.pdf` |

Both share the x-axis "π³ top-1 probability" with bins `<0.3, 0.3–0.5, 0.5–0.7, 0.7–0.9, ≥0.9`.
