# Archive

Superseded code and documents, kept for provenance. **Nothing in the main tree imports from
here, and these files are not maintained.** Some refer to old paths (`PPO/`, `REINFORCE/`,
`MatSched/router.py`) that no longer exist; adjust them before running anything.

| Path | What it was | Superseded by |
| :--- | :--- | :--- |
| `router/router.py` | Evaluation-time adaptive router (confidence-based early exit across levels) and its `--mode pareto` sweep | Fixed-level evaluation. The training-time mixed-capacity rollout that lived in the same file is now `MatSched/mixed_rollout.py` |
| `scripts/*_v4*`, `*no_midout*`, `run_ablation.sh`, `train_core_ablations.sh`, `eval_ablation.sh`, `eval_all_sampling.sh` | exp_v4 and earlier training/evaluation runs (widths 32/64/128, 3-ring encoder) | `scripts/exp_v5/` |
| `tools/check_risks.py`, `tools/run_m6_eval.py` | One-off sanity checks from early milestones | `MatSched/tests/`, `MatSched/evaluate.py` |
| `docs/ARCHITECTURE_3RING_v1.md` | Architecture of the earlier 3-ring encoder (`use_mid_out=True`) | `docs/ARCHITECTURE.md` |
| `pfunet_docs/` | PF-UNet design notes and Vietnamese train/test guide | `baselines/README.md` |
| `assets/` | ReSched ICLR 2026 poster | n/a |
