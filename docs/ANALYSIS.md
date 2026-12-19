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
| `abl_standalone_d16_10x5` | Independently trained width-16 policy (dashed lines); Table 4 "Independent d=16" | A2/A3, E3A, E2, own-teacher |
| `abl_pure_l3_10x5` | Width-64 model trained without KD; Table 4 "Independent RL d=64", teacher of the KD control | E3A control arm, E2, own-teacher |
| `ctrl_conv_kd_d16_10x5` | Separate-student KD (`MatSched/controls/conventional_kd.py`, teacher `abl_pure_l3_10x5`) | E2, own-teacher |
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
* **Own-teacher pairs** (`--mode own_teacher`, the Fig. 3 comparison): every width-16 student is
  measured against the model it learned from, on that teacher's own greedy states:

  | Arm | Student | Teacher (drives the episode) | Distilled? | Shares weights? |
  | :--- | :--- | :--- | :---: | :---: |
  | Nested | nested π¹ | nested π³ | yes | yes |
  | SeparateKD | `ctrl_conv_kd_d16_10x5` | `abl_pure_l3_10x5` | yes | no |
  | Independent | `abl_standalone_d16_10x5` | `abl_pure_l3_10x5` | no | no |

  SeparateKD vs Nested isolates weight sharing; Independent vs SeparateKD isolates distillation.
  The Independent student never had a teacher, so its "teacher" is the width-64 model trained the
  same way, a same-regime reference. One run gives all four panels: (i) agreement by teacher
  confidence, (ii) overall agreement, (iii) % of disagreements that worsen the final makespan when
  the teacher finishes the episode, (iv) % of disagreements equal to the teacher's 2nd choice.
  Branched disagreements are drawn **uniformly** (`--own_sampling uniform`, default), so (iii) is a
  representative rate; the stratified E3A design would weight each arm's confidence bins
  differently. Arms see different states (different teachers), so arm differences are paired per
  **instance** (`own_teacher_paired_diffs.csv`), not per step. Student and teacher greedy gaps are
  recomputed in the same run.

```bash
bash analysis/run_e234.sh             # trains ctrl_no_bmix_10x5 if missing, then E3 + E2 + E4
bash analysis/run_e234.sh eval_only   # skip that training step
bash analysis/run_e234.sh e3a_indep   # only add the independent width-16 student to E3A and replot
bash analysis/run_e234.sh own_teacher # own-teacher pairs (Fig. 3); writes results/own_teacher_*.csv
python -u analysis/run_e234.py --mode own_teacher --max_instances 5   # quick check on 5 instances/set
python -u analysis/run_e234.py --mode own_teacher_plot   # redraw its figures from results/own_teacher_*.csv
python -u analysis/run_e234.py --mode e3   # or e2, e4, all
```

`e3a_indep` merges its rows into an existing `results/e3a_sampled_costs.csv`, so run `--mode e3`
once before using it. `own_teacher` is standalone (not part of `all`) and keeps the other README
sections from the CSVs already in `results/`.

`own_teacher` **resumes after a crash**. Each (arm, dataset) piece is saved to
`results/own_teacher_parts/` as soon as it finishes, and a rerun with the same command skips the
finished pieces, so an out-of-memory crash loses only the piece in progress. Pieces are reused only
if they were made with the same checkpoints, `--own_samples`, `--own_sampling`, `--seed` and
`--max_instances`; otherwise the run stops and names the setting that changed. Add `--own_fresh` to
discard saved pieces and start over. A resumed run produces byte-identical CSVs to an uninterrupted
one.

### Reading the own-teacher result

| Outcome (agreement, worsens, 2nd choice) | Meaning | Claim |
| :--- | :--- | :--- |
| Nested > SeparateKD > Independent | Weight sharing adds something beyond distillation | Keep "nesting helps"; add the KD arm to Fig. 3 |
| Nested ≈ SeparateKD > Independent | The behaviour comes from distillation | Nesting's Table 4 gain needs another explanation, e.g. the nested teacher is trained together with its students and stays imitable at width 16 |
| SeparateKD > Nested | The analysis does not support nesting | Present the analysis as "why distillation helps"; rest the nesting claim on Table 4 |

Judge "≈" by the paired CIs in `own_teacher_paired_diffs.csv` (pooled `All` rows and per dataset).

`figures/fig3_teacher_decomposition` is the paper version. Panels:
- (a) each arm's teacher gap and student gap, mean over the four sets; the number on the student bar is student − teacher.
- (b) agreement with the own teacher by teacher confidence.
- (c) % of disagreements that worsen the makespan, with the rate for a random action in the same states (red dashes) and the paired Nested−KD and KD−Independent differences.

No CIs are drawn on the gaps in (a): they are per-dataset means from one training seed. The Independent arm's "teacher" is the independently trained width-64 model, a reference, not a teacher.

## Outputs used for the paper figure

| Panel | File |
| :--- | :--- |
| (a) disagreement vs. π³ confidence | `figures/a3_disagreement_vs_top1.pdf` |
| (b–d) disagreement cost | `figures/e3_disagreement_cost.pdf` |

Both share the x-axis "π³ top-1 probability" with bins `<0.3, 0.3–0.5, 0.5–0.7, 0.7–0.9, ≥0.9`.
