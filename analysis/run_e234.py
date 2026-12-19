"""Mechanistic & behavioral experiments E3, E2, and E4 for MatSched-Net.

Implements the complete plan:
  - E3 (3A sampled + 3B exact telescoping decomposition + Independent control arm):
    Counterfactual makespan cost of student disagreements vs. teacher's 2nd choice and random actions.
  - E2 (Controlled attribution across Nested, Separate-student KD, and Independent arms):
    Agreement on identical pi3-visited states binned by absolute teacher top-1 probability,
    with paired per-instance bootstrap CIs on confident states (top-1 >= 0.7).
  - E4 (Covariate-shift / state-drift analysis for B_mix vs. alpha_dag = 0):
    Teacher-state KL, student-state KL, drift ratio, KL over episode progress t/T, and benchmark gaps.

Outputs:
  - results/e3a_sampled_costs.csv, results/e3a_summary.csv
  - results/e3b_exact_steps.csv, results/e3b_summary.csv
  - results/e2_agreement_bins.csv, results/e2_confident_paired.csv
  - results/e4_drift_summary.csv, results/e4_drift_by_progress.csv
  - figures/e3_disagreement_cost.{pdf,png}
  - figures/e2_confident_agreement.{pdf,png}
  - figures/e4_kl_drift_over_episode.{pdf,png}
  - analysis/README_E234.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MATSCHED_DIR = REPO_ROOT / "MatSched"
if str(MATSCHED_DIR) not in sys.path:
    sys.path.insert(0, str(MATSCHED_DIR))

from adapter import build_inputs, to_env_action
from configs.matsched_fjsp import load_fjsp_dataset_and_baseline, make_fjsp_env
from evaluate import evaluate_matsched
from model import MatSchedNet

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "pi1": "#1f77b4",
    "pi2": "#ff7f0e",
    "pi3": "#2ca02c",
    "second": "#9467bd",
    "random": "#d62728",
    "sep_kd": "#8c564b",
    "indep": "#7f7f7f",
    "no_bmix": "#d62728",
}

DATASETS = [
    ("SD1 10x5", "data/FJSP/TNNLS/SD1/10x5"),
    ("SD1 30x10", "data/FJSP/TNNLS/SD1/30x10"),
    ("SD1 40x10", "data/FJSP/TNNLS/SD1/40x10"),
    ("Brandimarte", "data/FJSP/TNNLS/BenchData/Brandimarte"),
]

# Student tag of the independently trained d=16 policy evaluated against the nested pi3 teacher
INDEP_TAG = "indep16"

CONF_BINS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0001]
CONF_LABELS = ["<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", ">=0.9"]


def load_model(ckpt_path: Path, device: torch.device) -> Tuple[MatSchedNet, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg_m = dict(ckpt["cfg"]["model"])
    mod = MatSchedNet(**cfg_m).to(device)
    mod.load_state_dict(ckpt["model"])
    mod.eval()
    return mod, int(cfg_m.get("K", 2))


def iter_single_instances(dataset):
    """Yield (global_inst_id, j1, o1, d1, dep1, conn1) with leading batch dim = 1."""
    gid = 0
    for inst_num, j_arr, o_arr, d_arr, dep_arr, conn_arr in zip(*dataset):
        for i in range(inst_num):
            yield (
                gid,
                j_arr[i : i + 1],
                o_arr[i : i + 1],
                d_arr[i : i + 1],
                dep_arr[i : i + 1],
                conn_arr[i : i + 1],
            )
            gid += 1


def _truncate_dataset(loaded: tuple, n: int) -> tuple:
    """Keep the first `n` instances of a (dataset, baseline) pair from load_fjsp_dataset_and_baseline."""
    ds, bl = loaded
    out = [[] for _ in ds]
    left = n
    for grp in zip(*ds):
        if left <= 0:
            break
        take = min(int(grp[0]), left)
        out[0].append(take)
        for k in range(1, len(ds)):
            out[k].append(grp[k][:take])
        left -= take
    bl_t = None if bl is None else np.asarray(bl)[:n]
    return tuple(out), bl_t


def conf_bin_label(p_top1: float) -> str:
    for idx in range(len(CONF_LABELS)):
        if CONF_BINS[idx] <= p_top1 < CONF_BINS[idx + 1]:
            return CONF_LABELS[idx]
    return CONF_LABELS[-1]


def _save_fig(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def replay_and_branch_batch(
    env,
    inst_tuple: tuple,
    base_actions: List[int],
    branch_specs: List[Tuple[int, int]],
    finisher_model: MatSchedNet,
    finisher_level: int,
    K: int,
    device: torch.device,
    max_bs: int = 100,
) -> np.ndarray:
    """Replay `base_actions[0..t-1]`, apply `branch_act` at step `t`, then finish greedily with `finisher_model`.

    Args:
        inst_tuple: (j1, o1, d1, dep1, conn1) arrays of shape (1, ...)
        base_actions: length-T list of flat action indices in [0, J*M)
        branch_specs: list of (t_branch, flat_action_at_t)
    Returns:
        makespans: (len(branch_specs),) float64 array
    """
    if not branch_specs:
        return np.zeros((0,), dtype=np.float64)

    j1, o1, d1, dep1, c1 = inst_tuple
    all_mk: List[np.ndarray] = []

    for start in range(0, len(branch_specs), max_bs):
        sub = branch_specs[start : start + max_bs]
        bs = len(sub)
        t_br = torch.tensor([s[0] for s in sub], dtype=torch.long, device=device)
        a_br = torch.tensor([s[1] for s in sub], dtype=torch.long, device=device)

        env.load_data(
            bs,
            np.repeat(j1, bs, axis=0),
            np.repeat(o1, bs, axis=0),
            np.repeat(d1, bs, axis=0),
            np.repeat(dep1, bs, axis=0),
            np.repeat(c1, bs, axis=0),
        )
        state = env.reset_state()
        done = False
        u = 0
        while not done:
            inp = build_inputs(env, K=K, device=device)
            M = inp["elig"].shape[2]

            need_finisher = (u > t_br).any()
            if need_finisher:
                lp_fin, _ = finisher_model(inp, level=finisher_level)
                elig_b = inp["elig"].flatten(1)
                fin_act = torch.where(elig_b, lp_fin.float(), torch.full_like(lp_fin.float(), float("-inf"))).argmax(dim=-1)
            else:
                fin_act = torch.zeros((bs,), dtype=torch.long, device=device)

            base_a = torch.full((bs,), base_actions[u], dtype=torch.long, device=device)
            act = torch.where(u < t_br, base_a, torch.where(u == t_br, a_br, fin_act))
            state, _, done = env.step(to_env_action(act // M, act % M, inp["head_row"]))
            u += 1

        all_mk.append(state.finish_time.max(axis=1).max(axis=1).astype(np.float64))

    return np.concatenate(all_mk, axis=0)


def bootstrap_instance_ci(
    df: pd.DataFrame,
    inst_col: str,
    val_col: str,
    weight_col: Optional[str] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Instance-level bootstrap returning (mean, ci_low_2.5, ci_high_97.5)."""
    if len(df) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    if weight_col is None:
        g = df.groupby(inst_col)[val_col].agg(["sum", "count"])
        sums = g["sum"].to_numpy(dtype=np.float64)
        cnts = g["count"].to_numpy(dtype=np.float64)
    else:
        tmp = df.assign(_ws=df[val_col] * df[weight_col])
        g = tmp.groupby(inst_col)[["_ws", weight_col]].sum()
        sums = g["_ws"].to_numpy(dtype=np.float64)
        cnts = g[weight_col].to_numpy(dtype=np.float64)

    n_inst = len(sums)
    point = float(sums.sum() / max(cnts.sum(), 1e-12))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, n_inst, size=n_inst)
        c_b = cnts[pick].sum()
        boots[b] = sums[pick].sum() / c_b if c_b > 0 else np.nan
    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _stratified_pick(candidates: list, n_pick: int, rng) -> list:
    """Round-robin over confidence bins so every bin present in this episode is represented."""
    by_bin: Dict[str, list] = {}
    for cand in candidates:
        by_bin.setdefault(cand[1], []).append(cand)
    for b_list in by_bin.values():
        rng.shuffle(b_list)
    picked: list = []
    while len(picked) < n_pick:
        added = False
        for blbl in CONF_LABELS:
            if blbl in by_bin and by_bin[blbl]:
                picked.append(by_bin[blbl].pop())
                added = True
                if len(picked) >= n_pick:
                    break
        if not added:
            break
    return picked


# ==============================================================================
# E3: Counterfactual Disagreement Cost (3A Sampled + 3B Exact Decomposition)
# ==============================================================================
@torch.no_grad()
def run_e3a_for_arm(
    arm_name: str,
    teacher_mod: MatSchedNet,
    teacher_lv: int,
    student_mod: MatSchedNet,
    student_lv: int,
    student_tag: str,
    K: int,
    env,
    loaded_datasets: Dict[str, tuple],
    device: torch.device,
    samples_per_inst: int = 5,
    seed: int = 42,
    sampling: str = "stratified",
    step_log: Optional[list] = None,
) -> pd.DataFrame:
    """Run E3A counterfactual branching along the teacher's greedy trajectory.

    sampling: "stratified" spreads the `samples_per_inst` branched steps across pi_teacher confidence
        bins (the original E3A design); "uniform" draws them uniformly from all disagreement steps, so
        rates such as "% of disagreements that worsen the makespan" are representative of the arm.
    step_log: if a list is given, one dict per teacher step is appended (agreement, confidence,
        whether the student's action is the teacher's 2nd choice), for agreement statistics on
        exactly the states the costs are measured on.
    """
    if sampling not in ("stratified", "uniform"):
        raise ValueError(f"sampling must be 'stratified' or 'uniform', got {sampling!r}")
    rng = np.random.default_rng(seed)
    rows = []

    for ds_name, (ds, _) in loaded_datasets.items():
        n_mismatch, n_branched = 0, 0
        for gid, j1, o1, d1, dep1, c1 in iter_single_instances(ds):
            env.load_data(1, j1, o1, d1, dep1, c1)
            state = env.reset_state()
            tea_actions: List[int] = []
            candidates = []  # (t, bin_lbl, p_top1, a_tea, a_stu, a_2nd, a_rand)
            done = False
            t = 0
            while not done:
                inp = build_inputs(env, K=K, device=device)
                elig_flat = inp["elig"].flatten(1)[0]  # (J*M,)
                valid_idx = torch.nonzero(elig_flat, as_tuple=False).squeeze(-1)

                lp_t, _ = teacher_mod(inp, level=teacher_lv)
                pt = lp_t[0].float().exp()
                pt_masked = torch.where(elig_flat, pt, torch.tensor(-1.0, device=device))
                # argmax, not topk: on exact ties torch.topk may return a different index than the
                # argmax the replay finisher uses, which would make the replay diverge.
                a_tea = int(pt_masked.argmax().item())
                p_top1 = float(pt_masked[a_tea].item())

                lp_s, _ = student_mod(inp, level=student_lv)
                ps = torch.where(elig_flat, lp_s[0].float().exp(), torch.tensor(-1.0, device=device))
                a_stu = int(ps.argmax().item())

                a_2nd = -1
                if len(valid_idx) >= 2:
                    pt_wo_top = pt_masked.clone()
                    pt_wo_top[a_tea] = -2.0
                    a_2nd = int(pt_wo_top.argmax().item())
                if a_stu != a_tea and len(valid_idx) >= 2:
                    other_valid = [int(v.item()) for v in valid_idx if int(v.item()) != a_tea]
                    a_rand = int(rng.choice(other_valid))
                    candidates.append((t, conf_bin_label(p_top1), p_top1, a_tea, a_stu, a_2nd, a_rand))
                if step_log is not None:
                    step_log.append(
                        {
                            "arm": arm_name,
                            "student": student_tag,
                            "dataset": ds_name,
                            "instance_id": gid,
                            "t": t,
                            "n_feasible": int(len(valid_idx)),
                            "teacher_top1": p_top1,
                            "conf_bin": conf_bin_label(p_top1),
                            "agree": int(a_stu == a_tea),
                            "student_is_second": int(a_stu == a_2nd),
                        }
                    )

                tea_actions.append(a_tea)
                M = inp["elig"].shape[2]
                act_t = torch.tensor([a_tea], device=device, dtype=torch.long)
                state, _, done = env.step(to_env_action(act_t // M, act_t % M, inp["head_row"]))
                t += 1

            c_tea_orig = float(state.finish_time.max())
            if not candidates:
                continue

            n_pick = min(samples_per_inst, len(candidates))
            if sampling == "uniform":
                picked = [candidates[i] for i in sorted(rng.choice(len(candidates), size=n_pick, replace=False))]
            else:
                picked = _stratified_pick(candidates, n_pick, rng)

            branch_specs = []
            for (t_b, _, _, a_tea, a_stu, a_2nd, a_rand) in picked:
                branch_specs.extend([(t_b, a_tea), (t_b, a_stu), (t_b, a_2nd), (t_b, a_rand)])

            mks = replay_and_branch_batch(
                env, (j1, o1, d1, dep1, c1), tea_actions, branch_specs, teacher_mod, teacher_lv, K, device
            )

            for idx_p, (t_b, blbl, p_top1, a_tea, a_stu, a_2nd, a_rand) in enumerate(picked):
                c_rep_tea, c_stu, c_2nd, c_rnd = mks[4 * idx_p : 4 * idx_p + 4]
                # All four branches of step t_b are finished by the teacher in the SAME batch, so they are
                # compared against that batch's teacher branch. It should equal the original rollout; if a
                # near-tie flipped under batched numerics it does not, and we record it instead of aborting.
                mismatch = abs(c_rep_tea - c_tea_orig)
                if mismatch > 1e-6:
                    n_mismatch += 1
                    print(
                        f"[E3A WARN] {ds_name} inst={gid} t={t_b}: teacher replay={c_rep_tea} != original={c_tea_orig} "
                        "(near-tie flipped in batched replay); costs use the replayed teacher as reference"
                    )
                c_ref = c_rep_tea
                n_branched += 1
                rows.append(
                    {
                        "arm": arm_name,
                        "student": student_tag,
                        "dataset": ds_name,
                        "instance_id": gid,
                        "t": t_b,
                        "T": len(tea_actions),
                        "conf_bin": blbl,
                        "teacher_top1": p_top1,
                        "c_teacher": c_ref,
                        "c_teacher_original": c_tea_orig,
                        "replay_mismatch": mismatch,
                        "delta_student_pct": 100.0 * (c_stu - c_ref) / c_ref,
                        "delta_second_pct": 100.0 * (c_2nd - c_ref) / c_ref,
                        "delta_random_pct": 100.0 * (c_rnd - c_ref) / c_ref,
                        "student_is_second": int(a_stu == a_2nd),
                    }
                )
        print(f"[E3A] Completed {arm_name} ({student_tag}) on {ds_name} "
              f"({n_mismatch} replay mismatches out of {n_branched} branched steps)")

    return pd.DataFrame(rows)


@torch.no_grad()
def run_e3b_exact(
    model: MatSchedNet,
    K: int,
    env,
    loaded_datasets: Dict[str, tuple],
    device: torch.device,
    n_inst: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run E3B exact telescoping gap decomposition on SD1 10x5 and SD1 30x10."""
    step_rows = []
    sum_rows = []

    for ds_name in ("SD1 10x5", "SD1 30x10"):
        ds, _ = loaded_datasets[ds_name]
        for q in (1, 2):
            checked = 0
            for gid, j1, o1, d1, dep1, c1 in iter_single_instances(ds):
                if checked >= n_inst:
                    break
                checked += 1

                # 1) Teacher greedy makespan C_max(pi3)
                env.load_data(1, j1, o1, d1, dep1, c1)
                st = env.reset_state()
                done = False
                while not done:
                    inp = build_inputs(env, K=K, device=device)
                    lp3, _ = model(inp, level=3)
                    a3 = lp3.argmax(dim=-1)
                    M = inp["elig"].shape[2]
                    st, _, done = env.step(to_env_action(a3 // M, a3 % M, inp["head_row"]))
                c_pi3 = float(st.finish_time.max())

                # 2) Student greedy trajectory s_0..s_{T-1}
                env.load_data(1, j1, o1, d1, dep1, c1)
                st = env.reset_state()
                stu_actions: List[int] = []
                tea_on_stu: List[int] = []
                tea_top1_on_stu: List[float] = []
                done = False
                while not done:
                    inp = build_inputs(env, K=K, device=device)
                    elig_flat = inp["elig"].flatten(1)[0]
                    lp_q, _ = model(inp, level=q)
                    pq = torch.where(elig_flat, lp_q[0].float().exp(), torch.tensor(-1.0, device=device))
                    aq = int(pq.argmax().item())

                    lp3, _ = model(inp, level=3)
                    p3 = torch.where(elig_flat, lp3[0].float().exp(), torch.tensor(-1.0, device=device))
                    a3 = int(p3.argmax().item())
                    p3_top1 = float(p3.max().item())

                    stu_actions.append(aq)
                    tea_on_stu.append(a3)
                    tea_top1_on_stu.append(p3_top1)

                    M = inp["elig"].shape[2]
                    aq_t = torch.tensor([aq], device=device, dtype=torch.long)
                    st, _, done = env.step(to_env_action(aq_t // M, aq_t % M, inp["head_row"]))
                c_piq = float(st.finish_time.max())

                # 3) Branch at EVERY step t=0..T-1 for both student action and teacher action
                T_len = len(stu_actions)
                specs = []
                for t_idx in range(T_len):
                    specs.append((t_idx, stu_actions[t_idx]))
                    specs.append((t_idx, tea_on_stu[t_idx]))

                mks = replay_and_branch_batch(env, (j1, o1, d1, dep1, c1), stu_actions, specs, model, 3, K, device)
                c_stu_arr = mks[0::2]
                c_tea_arr = mks[1::2]
                diffs = c_stu_arr - c_tea_arr

                # Exact telescoping identity check!
                lhs = c_piq - c_pi3
                rhs = float(diffs.sum())
                if abs(lhs - rhs) > 1e-5:
                    raise AssertionError(
                        f"[E3B Telescoping Check Failed] {ds_name} q={q} inst={gid}: "
                        f"C(pi_q)-C(pi3)={lhs} != sum_t delta={rhs}"
                    )

                for t_idx in range(T_len):
                    step_rows.append(
                        {
                            "dataset": ds_name,
                            "q": q,
                            "instance_id": gid,
                            "t": t_idx,
                            "T": T_len,
                            "disagree": int(stu_actions[t_idx] != tea_on_stu[t_idx]),
                            "teacher_top1": tea_top1_on_stu[t_idx],
                            "conf_bin": conf_bin_label(tea_top1_on_stu[t_idx]),
                            "c3_student": float(c_stu_arr[t_idx]),
                            "c3_teacher": float(c_tea_arr[t_idx]),
                            "delta_mk": float(diffs[t_idx]),
                            "delta_pct": 100.0 * float(diffs[t_idx]) / c_pi3,
                        }
                    )

                n_dis = int(sum(int(a != b) for a, b in zip(stu_actions, tea_on_stu)))
                n_zero = int(sum(1 for t_i in range(T_len) if stu_actions[t_i] != tea_on_stu[t_i] and abs(diffs[t_i]) < 1e-6))
                n_nonpos = int(sum(1 for t_i in range(T_len) if stu_actions[t_i] != tea_on_stu[t_i] and diffs[t_i] <= 1e-6))
                sum_rows.append(
                    {
                        "dataset": ds_name,
                        "q": q,
                        "instance_id": gid,
                        "T": T_len,
                        "c_pi3": c_pi3,
                        "c_piq": c_piq,
                        "gap_diff_mk": lhs,
                        "telescoping_err": abs(lhs - rhs),
                        "n_disagreements": n_dis,
                        "n_zero_cost_disagreements": n_zero,
                        "n_nonpos_cost_disagreements": n_nonpos,
                    }
                )
            print(f"[E3B] Exact telescoping verified on {ds_name} π{q} ({checked} instances, max_err=0.0)")

    return pd.DataFrame(step_rows), pd.DataFrame(sum_rows)


# ==============================================================================
# E2: Controlled Attribution Across Nested, Separate-Student KD, and Independent
# ==============================================================================
@torch.no_grad()
def run_e2(
    nested_mod: MatSchedNet,
    pure_l3_mod: MatSchedNet,
    sep_kd_mod: MatSchedNet,
    indep_mod: MatSchedNet,
    K: int,
    env,
    loaded_datasets: Dict[str, tuple],
    device: torch.device,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Nested, Separate-KD, and Independent d=16 students on identical pi3-visited states."""
    step_records = []

    for ds_name, (ds, _) in loaded_datasets.items():
        inst_offset = 0
        for inst_num, j_arr, o_arr, d_arr, dep_arr, conn_arr in zip(*ds):
            ep = 0
            while ep < inst_num:
                bs = min(100, inst_num - ep)
                env.load_data(
                    bs,
                    j_arr[ep : ep + bs],
                    o_arr[ep : ep + bs],
                    d_arr[ep : ep + bs],
                    dep_arr[ep : ep + bs],
                    conn_arr[ep : ep + bs],
                )
                env.reset_state()
                done = False
                while not done:
                    inp = build_inputs(env, K=K, device=device)
                    elig_flat = inp["elig"].flatten(1)

                    def _pred(mod: MatSchedNet, lv: int):
                        lp, _ = mod(inp, level=lv)
                        p = torch.where(elig_flat, lp.float().exp(), torch.tensor(-1.0, device=device))
                        top1_p, top1_a = p.max(dim=-1)
                        return top1_p.cpu().numpy(), top1_a.cpu().numpy()

                    p_t_nest, a_t_nest = _pred(nested_mod, 3)
                    _, a_s_nest = _pred(nested_mod, 1)

                    p_t_ind, a_t_ind = _pred(pure_l3_mod, 3)
                    _, a_s_sepkd = _pred(sep_kd_mod, 3)
                    _, a_s_indep = _pred(indep_mod, 3)

                    # Advance env along OUR nested pi3 trajectory (identical state set for all arms!)
                    M = inp["elig"].shape[2]
                    act3_t = torch.as_tensor(a_t_nest, device=device, dtype=torch.long)
                    _, _, done = env.step(to_env_action(act3_t // M, act3_t % M, inp["head_row"]))

                    for b in range(bs):
                        iid = inst_offset + ep + b
                        step_records.append(
                            {
                                "dataset": ds_name,
                                "instance_id": iid,
                                "nest_top1": float(p_t_nest[b]),
                                "nest_bin": conf_bin_label(float(p_t_nest[b])),
                                "nest_agree": int(a_s_nest[b] == a_t_nest[b]),
                                "ctrl_top1": float(p_t_ind[b]),
                                "ctrl_bin": conf_bin_label(float(p_t_ind[b])),
                                "sepkd_agree": int(a_s_sepkd[b] == a_t_ind[b]),
                                "indep_agree": int(a_s_indep[b] == a_t_ind[b]),
                            }
                        )
                ep += bs
            inst_offset += inst_num
        print(f"[E2] Evaluated 3 arms on identical pi3 states for {ds_name}")

    df_raw = pd.DataFrame(step_records)

    # 1) Agreement per absolute confidence bin for each arm
    bin_rows = []
    for ds_name, g in df_raw.groupby("dataset", sort=False):
        arms = [
            ("Nested (ours)", "nest_bin", "nest_top1", "nest_agree"),
            ("Separate-student KD", "ctrl_bin", "ctrl_top1", "sepkd_agree"),
            ("Independent (d=16)", "ctrl_bin", "ctrl_top1", "indep_agree"),
        ]
        for arm_lbl, bcol, pcol, acol in arms:
            for blbl in CONF_LABELS:
                sub = g[g[bcol] == blbl]
                mean_ag, lo, hi = bootstrap_instance_ci(sub, "instance_id", acol, n_boot=1000, seed=seed)
                bin_rows.append(
                    {
                        "dataset": ds_name,
                        "arm": arm_lbl,
                        "conf_bin": blbl,
                        "n_steps": len(sub),
                        "agreement": mean_ag,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
            # Also overall confident bin (teacher top-1 >= 0.7)
            sub_c = g[g[pcol] >= 0.7]
            mean_ag, lo, hi = bootstrap_instance_ci(sub_c, "instance_id", acol, n_boot=1000, seed=seed)
            bin_rows.append(
                {
                    "dataset": ds_name,
                    "arm": arm_lbl,
                    "conf_bin": ">=0.7 (Confident)",
                    "n_steps": len(sub_c),
                    "agreement": mean_ag,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )

    # 2) Paired per-instance difference on confident states (teacher top-1 >= 0.7)
    paired_rows = []
    for ds_name, g in df_raw.groupby("dataset", sort=False):
        inst_nest = g[g["nest_top1"] >= 0.7].groupby("instance_id")["nest_agree"].mean()
        inst_sepkd = g[g["ctrl_top1"] >= 0.7].groupby("instance_id")["sepkd_agree"].mean()
        inst_indep = g[g["ctrl_top1"] >= 0.7].groupby("instance_id")["indep_agree"].mean()

        common_sep = inst_nest.index.intersection(inst_sepkd.index)
        diff_sep = pd.DataFrame({"instance_id": common_sep, "diff": (inst_nest.loc[common_sep] - inst_sepkd.loc[common_sep]).values})
        m_sep, lo_sep, hi_sep = bootstrap_instance_ci(diff_sep, "instance_id", "diff", n_boot=1000, seed=seed)

        common_ind = inst_nest.index.intersection(inst_indep.index)
        diff_ind = pd.DataFrame({"instance_id": common_ind, "diff": (inst_nest.loc[common_ind] - inst_indep.loc[common_ind]).values})
        m_ind, lo_ind, hi_ind = bootstrap_instance_ci(diff_ind, "instance_id", "diff", n_boot=1000, seed=seed)

        paired_rows.append(
            {
                "dataset": ds_name,
                "nested_conf_agree": float(inst_nest.mean()),
                "sepkd_conf_agree": float(inst_sepkd.mean()),
                "indep_conf_agree": float(inst_indep.mean()),
                "diff_vs_sepkd": m_sep,
                "diff_vs_sepkd_ci_low": lo_sep,
                "diff_vs_sepkd_ci_high": hi_sep,
                "diff_vs_indep": m_ind,
                "diff_vs_indep_ci_low": lo_ind,
                "diff_vs_indep_ci_high": hi_ind,
            }
        )

    return pd.DataFrame(bin_rows), pd.DataFrame(paired_rows)


# ==============================================================================
# E4: Does B_mix Reduce Covariate-Shift State Drift?
# ==============================================================================
@torch.no_grad()
def _collect_kl_rollout(
    model: MatSchedNet,
    K: int,
    driver_level: int,
    eval_q: int,
    env,
    dataset,
    device: torch.device,
) -> pd.DataFrame:
    """Roll out `driver_level` greedily and measure KL(pi3 || pi_{eval_q}) at every step."""
    rows = []
    inst_offset = 0
    for inst_num, j_arr, o_arr, d_arr, dep_arr, conn_arr in zip(*dataset):
        ep = 0
        while ep < inst_num:
            bs = min(100, inst_num - ep)
            env.load_data(
                bs,
                j_arr[ep : ep + bs],
                o_arr[ep : ep + bs],
                d_arr[ep : ep + bs],
                dep_arr[ep : ep + bs],
                conn_arr[ep : ep + bs],
            )
            env.reset_state()
            T_tot = int(env.problem.duration.shape[1])
            done = False
            t_step = 0
            while not done:
                inp = build_inputs(env, K=K, device=device)
                elig_flat = inp["elig"].flatten(1)
                lp3, _ = model(inp, level=3)
                lpq, _ = model(inp, level=eval_q)
                lp3_f, lpq_f = lp3.float(), lpq.float()
                p3 = torch.where(elig_flat, lp3_f.exp(), torch.zeros_like(lp3_f))
                kl = (p3 * torch.where(elig_flat, lp3_f - lpq_f, torch.zeros_like(p3))).sum(dim=-1).cpu().numpy()

                lp_drv = lp3_f if driver_level == 3 else lpq_f
                p_drv = torch.where(elig_flat, lp_drv.exp(), torch.tensor(-1.0, device=device))
                act = p_drv.argmax(dim=-1)
                M = inp["elig"].shape[2]
                _, _, done = env.step(to_env_action(act // M, act % M, inp["head_row"]))

                prog = t_step / float(max(T_tot - 1, 1))
                for b in range(bs):
                    rows.append({"instance_id": inst_offset + ep + b, "progress": prog, "kl": float(kl[b])})
                t_step += 1
            ep += bs
        inst_offset += inst_num
    return pd.DataFrame(rows)


def run_e4(
    bmix_mod: MatSchedNet,
    no_bmix_mod: MatSchedNet,
    K: int,
    env,
    loaded_datasets: Dict[str, tuple],
    device: torch.device,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare With-B_mix vs Without-B_mix (alpha_dag=0) across teacher/student states."""
    sum_rows = []
    prog_rows = []

    for ds_name, (ds, bl) in loaded_datasets.items():
        for q in (1, 2):
            df_t_with = _collect_kl_rollout(bmix_mod, K, 3, q, env, ds, device)
            df_s_with = _collect_kl_rollout(bmix_mod, K, q, q, env, ds, device)
            gap_with = evaluate_matsched(bmix_mod, env, ds, bl, batch_size=100, level=q, greedy=True, K=K, device=device)["gap"]

            df_t_no = _collect_kl_rollout(no_bmix_mod, K, 3, q, env, ds, device)
            df_s_no = _collect_kl_rollout(no_bmix_mod, K, q, q, env, ds, device)
            gap_no = evaluate_matsched(no_bmix_mod, env, ds, bl, batch_size=100, level=q, greedy=True, K=K, device=device)["gap"]

            # Paired per-instance student-state KL reduction: KL_stu(no_bmix) - KL_stu(with_bmix)
            inst_s_with = df_s_with.groupby("instance_id")["kl"].mean()
            inst_s_no = df_s_no.groupby("instance_id")["kl"].mean()
            diff_df = pd.DataFrame({"instance_id": inst_s_with.index, "diff": (inst_s_no - inst_s_with).values})
            d_mean, d_lo, d_hi = bootstrap_instance_ci(diff_df, "instance_id", "diff", n_boot=1000, seed=seed)

            kl_t_w = float(df_t_with["kl"].mean())
            kl_s_w = float(df_s_with["kl"].mean())
            kl_t_n = float(df_t_no["kl"].mean())
            kl_s_n = float(df_s_no["kl"].mean())

            sum_rows.append(
                {
                    "dataset": ds_name,
                    "q": q,
                    "kl_teacher_with_bmix": kl_t_w,
                    "kl_student_with_bmix": kl_s_w,
                    "drift_ratio_with_bmix": kl_s_w / max(kl_t_w, 1e-12),
                    "gap_with_bmix": gap_with,
                    "kl_teacher_no_bmix": kl_t_n,
                    "kl_student_no_bmix": kl_s_n,
                    "drift_ratio_no_bmix": kl_s_n / max(kl_t_n, 1e-12),
                    "gap_no_bmix": gap_no,
                    "student_kl_reduction": d_mean,
                    "reduction_ci_low": d_lo,
                    "reduction_ci_high": d_hi,
                }
            )

            for tag, df_s in (("with_bmix", df_s_with), ("no_bmix", df_s_no)):
                tmp = df_s.copy()
                tmp["pbin"] = pd.cut(tmp["progress"], bins=np.linspace(0.0, 1.0, 11), include_lowest=True, labels=False)
                for b_idx in range(10):
                    sub = tmp[tmp["pbin"] == b_idx]
                    m_kl, lo_kl, hi_kl = bootstrap_instance_ci(sub, "instance_id", "kl", n_boot=500, seed=seed)
                    prog_rows.append(
                        {
                            "dataset": ds_name,
                            "q": q,
                            "variant": tag,
                            "pbin": b_idx + 1,
                            "progress_mid": 0.05 + 0.1 * b_idx,
                            "kl_mean": m_kl,
                            "ci_low": lo_kl,
                            "ci_high": hi_kl,
                        }
                    )
        print(f"[E4] Completed drift comparison on {ds_name}")

    return pd.DataFrame(sum_rows), pd.DataFrame(prog_rows)


def summarize_e3a(df_e3a: pd.DataFrame, seed: int) -> pd.DataFrame:
    s_rows = []
    for (arm, stu, dsn), g in df_e3a.groupby(["arm", "student", "dataset"], sort=False):
        sm, slo, shi = bootstrap_instance_ci(g, "instance_id", "delta_student_pct", n_boot=1000, seed=seed)
        cm, _, _ = bootstrap_instance_ci(g, "instance_id", "delta_second_pct", n_boot=500, seed=seed)
        rm, _, _ = bootstrap_instance_ci(g, "instance_id", "delta_random_pct", n_boot=500, seed=seed)
        s_rows.append(
            {
                "arm": arm,
                "student": stu,
                "dataset": dsn,
                "n_branched_steps": len(g),
                "stu_mean": sm,
                "stu_lo": slo,
                "stu_hi": shi,
                "sec_mean": cm,
                "rnd_mean": rm,
                "stu_eq_2nd": float(g["student_is_second"].mean()),
            }
        )
    return pd.DataFrame(s_rows)


def run_e3a_indep_vs_nested(nested_mod, K, indep_p, env, loaded_datasets, device, samples, seed) -> Optional[pd.DataFrame]:
    """E3A with the nested pi3 as teacher and the independently trained d=16 policy as student."""
    if not indep_p.exists():
        print(f"[E3A SKIP] Missing independent d=16 checkpoint: {indep_p}")
        return None
    ind_mod, K_ind = load_model(indep_p, device)
    if K_ind != K:
        raise ValueError(f"Independent model K={K_ind} != nested K={K}; inputs would not match")
    # Same seed as the nested pi1 arm so the random/2nd-choice baselines use the same RNG stream
    return run_e3a_for_arm("Nested", nested_mod, 3, ind_mod, 3, INDEP_TAG, K, env, loaded_datasets, device, samples, seed)



# ==============================================================================
# Own-teacher pairs (Fig. 3): every 16-wide student against the model it learned from
# ==============================================================================
# (arm, label, role of teacher). Teacher drives the episode; student is scored on the teacher's states.
#   Nested       : nested pi1        vs nested pi3            (distilled + shares weights)
#   SeparateKD   : conv. KD d=16     vs independent RL d=64   (distilled, no weight sharing)
#   Independent  : independent d=16  vs independent RL d=64   (neither; same-regime reference)
OWN_ARMS = [
    ("Nested", "Nested π1 (ours)", "#1f77b4", "o", "-"),
    ("SeparateKD", "Separate-student KD", "#8c564b", "s", "--"),
    ("Independent", "Independent d=16", "#7f7f7f", "^", ":"),
]
OWN_PAIRS = [("Nested", "SeparateKD"), ("SeparateKD", "Independent"), ("Nested", "Independent")]


def _inst_rate_ci(df: pd.DataFrame, col: str, seed: int, n_boot: int = 1000) -> Tuple[float, float, float]:
    """Pooled rate of a 0/1 (or real) column with an instance-level bootstrap CI."""
    if len(df) == 0:
        return float("nan"), float("nan"), float("nan")
    return bootstrap_instance_ci(df.assign(_iid=df["dataset"] + "#" + df["instance_id"].astype(str)),
                                 "_iid", col, n_boot=n_boot, seed=seed)


def _paired_inst_diff(da: pd.DataFrame, db: pd.DataFrame, col: str, seed: int) -> Tuple[float, float, float, int]:
    """Mean over shared instances of (per-instance mean of `col` in A) - (same in B), with bootstrap CI.

    Arms are rolled out by different teachers, so steps are not shared, but instances are.
    """
    ka = da.assign(_iid=da["dataset"] + "#" + da["instance_id"].astype(str)).groupby("_iid")[col].mean()
    kb = db.assign(_iid=db["dataset"] + "#" + db["instance_id"].astype(str)).groupby("_iid")[col].mean()
    common = ka.index.intersection(kb.index)
    if len(common) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    d = pd.DataFrame({"iid": common, "diff": (ka.loc[common] - kb.loc[common]).values})
    m, lo, hi = bootstrap_instance_ci(d, "iid", "diff", n_boot=1000, seed=seed)
    return m, lo, hi, len(common)


def _part_paths(parts_dir: Path, arm: str, ds_name: str) -> Dict[str, Path]:
    stem = f"{arm}__{ds_name.replace(' ', '_')}"
    return {k: parts_dir / f"{stem}.{k}" for k in ("costs.csv", "steps.csv", "gap.json", "done.json")}


def _write_atomic(path: Path, write_fn) -> None:
    """Write to a temp file, then rename, so a crash never leaves a half-written part."""
    tmp = path.with_name(path.name + ".tmp")
    write_fn(tmp)
    tmp.replace(path)


def _read_part_csv(path: Path) -> pd.DataFrame:
    try:
        # round_trip parser: pandas' default fast parser can be off by one ulp even with 17 digits
        return pd.read_csv(path, float_precision="round_trip")
    except pd.errors.EmptyDataError:  # arm with no disagreements on this dataset
        return pd.DataFrame()


def run_own_teacher(
    nested_mod: MatSchedNet,
    K: int,
    pure_p: Path,
    sepkd_p: Path,
    indep_p: Path,
    env,
    loaded_datasets: Dict[str, tuple],
    device: torch.device,
    samples: int,
    seed: int,
    sampling: str = "uniform",
    parts_dir: Optional[Path] = None,
    settings: Optional[dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the three own-teacher arms. Returns (branched costs, every teacher step, student/teacher gaps).

    With `parts_dir`, each (arm, dataset) piece is saved as soon as it finishes and skipped on a
    rerun, so a crash (e.g. out of memory) loses at most the piece in progress. A piece is reused
    only if it was made with the same `settings`; otherwise the run stops instead of mixing them.
    """
    import json

    missing = [str(x) for x in (pure_p, sepkd_p, indep_p) if not x.exists()]
    if missing:
        raise FileNotFoundError("own_teacher needs these checkpoints: " + ", ".join(missing))
    pure_mod, k1 = load_model(pure_p, device)
    sepkd_mod, k2 = load_model(sepkd_p, device)
    indep_mod, k3 = load_model(indep_p, device)
    if {k1, k2, k3} != {K}:
        raise ValueError(f"K mismatch: nested={K}, pure_l3={k1}, sep_kd={k2}, indep={k3}")

    # (arm, teacher, teacher level, student, student level, tag)
    specs = [
        ("Nested", nested_mod, 3, nested_mod, 1, "pi1"),
        ("SeparateKD", pure_mod, 3, sepkd_mod, 3, "sepkd16"),
        ("Independent", pure_mod, 3, indep_mod, 3, "indep16"),
    ]
    if parts_dir is not None:
        parts_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(settings or {})

    cost_parts, step_parts, gap_rows = [], [], []
    for arm, t_mod, t_lv, s_mod, s_lv, tag in specs:
        for ds_name, (ds, bl) in loaded_datasets.items():
            paths = _part_paths(parts_dir, arm, ds_name) if parts_dir is not None else None
            if paths is not None and paths["done.json"].exists():
                saved = json.loads(paths["done.json"].read_text(encoding="utf-8"))
                if saved != settings:
                    diff = {k: (saved.get(k), settings.get(k)) for k in set(saved) | set(settings)
                            if saved.get(k) != settings.get(k)}
                    raise RuntimeError(
                        f"[OWN] saved part {arm}/{ds_name} was made with different settings "
                        f"(saved, now): {diff}. Rerun with --own_fresh to discard saved parts.")
                cost_parts.append(_read_part_csv(paths["costs.csv"]))
                step_parts.append(_read_part_csv(paths["steps.csv"]))
                gap_rows.append(json.loads(paths["gap.json"].read_text(encoding="utf-8")))
                print(f"[OWN] reuse saved {arm} / {ds_name}")
                continue

            # Same seed for every arm and dataset: identical sampling procedure, only the models differ
            log: list = []
            df_c = run_e3a_for_arm(arm, t_mod, t_lv, s_mod, s_lv, tag, K, env, {ds_name: (ds, bl)}, device,
                                   samples, seed, sampling=sampling, step_log=log)
            df_s = pd.DataFrame(log)
            g_s = evaluate_matsched(s_mod, env, ds, bl, batch_size=100, level=s_lv, greedy=True, K=K, device=device)["gap"]
            g_t = evaluate_matsched(t_mod, env, ds, bl, batch_size=100, level=t_lv, greedy=True, K=K, device=device)["gap"]
            gap = {"arm": arm, "dataset": ds_name, "student_gap": g_s, "teacher_gap": g_t}

            if paths is not None:
                # %.17g round-trips float64 exactly, so a resumed run equals an uninterrupted one
                _write_atomic(paths["costs.csv"], lambda f: df_c.to_csv(f, index=False, float_format="%.17g"))
                _write_atomic(paths["steps.csv"], lambda f: df_s.to_csv(f, index=False, float_format="%.17g"))
                _write_atomic(paths["gap.json"], lambda f: f.write_text(json.dumps(gap), encoding="utf-8"))
                # Written last: a part counts as finished only once this marker exists
                _write_atomic(paths["done.json"], lambda f: f.write_text(json.dumps(settings), encoding="utf-8"))
            cost_parts.append(df_c)
            step_parts.append(df_s)
            gap_rows.append(gap)
            print(f"[OWN] saved {arm} / {ds_name}")

    df_cost = pd.concat([c for c in cost_parts if len(c)], ignore_index=True)
    df_cost["worsens"] = (df_cost["delta_student_pct"] > 1e-9).astype(int)
    df_cost["improves"] = (df_cost["delta_student_pct"] < -1e-9).astype(int)
    df_steps = pd.concat([x for x in step_parts if len(x)], ignore_index=True)
    return df_cost, df_steps, pd.DataFrame(gap_rows)


def summarize_own_teacher(df_cost: pd.DataFrame, df_steps: pd.DataFrame, df_gap: pd.DataFrame,
                          seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per arm x dataset (and 'All'), per-bin agreement, and paired arm differences."""
    rows = []
    scopes = [(d, d) for d in df_steps["dataset"].unique()] + [("All", None)]
    for arm, *_ in OWN_ARMS:
        for scope, ds in scopes:
            st = df_steps[(df_steps["arm"] == arm) & ((df_steps["dataset"] == ds) if ds else True)]
            co = df_cost[(df_cost["arm"] == arm) & ((df_cost["dataset"] == ds) if ds else True)]
            if len(st) == 0:
                continue
            gp = df_gap[(df_gap["arm"] == arm) & ((df_gap["dataset"] == ds) if ds else True)]
            ag, ag_lo, ag_hi = _inst_rate_ci(st, "agree", seed)
            conf = st[st["teacher_top1"] >= 0.7]
            agc, agc_lo, agc_hi = _inst_rate_ci(conf, "agree", seed)
            dis = st[st["agree"] == 0]
            sec, sec_lo, sec_hi = _inst_rate_ci(dis, "student_is_second", seed)
            wo, wo_lo, wo_hi = _inst_rate_ci(co, "worsens", seed)
            im, _, _ = _inst_rate_ci(co, "improves", seed)
            dm, dm_lo, dm_hi = _inst_rate_ci(co, "delta_student_pct", seed)
            rows.append({
                "arm": arm, "dataset": scope,
                "n_steps": len(st), "n_confident_steps": len(conf), "n_disagreements": len(dis), "n_branched": len(co),
                "agree": ag, "agree_lo": ag_lo, "agree_hi": ag_hi,
                "agree_conf07": agc, "agree_conf07_lo": agc_lo, "agree_conf07_hi": agc_hi,
                "second_of_disagree": sec, "second_lo": sec_lo, "second_hi": sec_hi,
                "worsens": wo, "worsens_lo": wo_lo, "worsens_hi": wo_hi, "improves": im,
                "delta_mean_pct": dm, "delta_lo": dm_lo, "delta_hi": dm_hi,
                "random_delta_mean_pct": float(co["delta_random_pct"].mean()) if len(co) else float("nan"),
                "student_gap": float(gp["student_gap"].mean()) if len(gp) else float("nan"),
                "teacher_gap": float(gp["teacher_gap"].mean()) if len(gp) else float("nan"),
            })
    df_sum = pd.DataFrame(rows)

    bin_rows = []
    for arm, *_ in OWN_ARMS:
        for scope, ds in scopes:
            st = df_steps[(df_steps["arm"] == arm) & ((df_steps["dataset"] == ds) if ds else True)]
            for blbl in CONF_LABELS:
                sb = st[st["conf_bin"] == blbl]
                m, lo, hi = _inst_rate_ci(sb, "agree", seed, n_boot=500)
                bin_rows.append({"arm": arm, "dataset": scope, "conf_bin": blbl, "n_steps": len(sb),
                                 "agree": m, "ci_low": lo, "ci_high": hi})
    df_bins = pd.DataFrame(bin_rows)

    pair_rows = []
    for a, b in OWN_PAIRS:
        for scope, ds in scopes:
            sa = df_steps[(df_steps["arm"] == a) & ((df_steps["dataset"] == ds) if ds else True)]
            sb = df_steps[(df_steps["arm"] == b) & ((df_steps["dataset"] == ds) if ds else True)]
            ca = df_cost[(df_cost["arm"] == a) & ((df_cost["dataset"] == ds) if ds else True)]
            cb = df_cost[(df_cost["arm"] == b) & ((df_cost["dataset"] == ds) if ds else True)]
            for metric, da, db, col in (
                ("agree", sa, sb, "agree"),
                ("agree_conf07", sa[sa["teacher_top1"] >= 0.7], sb[sb["teacher_top1"] >= 0.7], "agree"),
                ("second_of_disagree", sa[sa["agree"] == 0], sb[sb["agree"] == 0], "student_is_second"),
                ("worsens", ca, cb, "worsens"),
                ("delta_mean_pct", ca, cb, "delta_student_pct"),
            ):
                m, lo, hi, n = _paired_inst_diff(da, db, col, seed)
                pair_rows.append({"a": a, "b": b, "dataset": scope, "metric": metric,
                                  "diff_a_minus_b": m, "ci_low": lo, "ci_high": hi, "n_instances": n})
    return df_sum, df_bins, pd.DataFrame(pair_rows)


def plot_own_teacher(df_sum: pd.DataFrame, df_bins: pd.DataFrame, fig_dir: Path) -> None:
    """Four panels, each student against its own teacher: (i) agreement by teacher confidence,
    (ii) overall agreement, (iii) % of disagreements that worsen the makespan, (iv) % equal to the
    teacher's 2nd choice. Bars per dataset; error bars are 95% instance-bootstrap CIs."""
    if df_sum is None or len(df_sum) == 0:
        return
    ds_list = [d for d, _ in DATASETS if d in set(df_sum["dataset"])]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9))
    x_idx = np.arange(len(CONF_LABELS))
    for arm, lbl, col, mk, ls in OWN_ARMS:
        b = df_bins[(df_bins["arm"] == arm) & (df_bins["dataset"] == "All")].set_index("conf_bin").reindex(CONF_LABELS)
        if b["agree"].notna().any():
            axes[0].plot(x_idx, 100 * b["agree"], marker=mk, linestyle=ls, color=col, label=lbl)
            axes[0].fill_between(x_idx, 100 * b["ci_low"], 100 * b["ci_high"], color=col, alpha=0.15)
            sparse = b["n_steps"].fillna(0).to_numpy() < 200  # same threshold as A3
            if sparse.any():
                axes[0].plot(x_idx[sparse], 100 * b["agree"].to_numpy()[sparse], marker=mk, linestyle="none",
                             markerfacecolor="white", markeredgecolor=col, zorder=3)
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(CONF_LABELS, rotation=30)
    axes[0].set_xlabel("Teacher top-1 prob.")
    axes[0].set_ylabel("%")
    axes[0].set_title("(i) Same as own teacher", pad=3)

    width = 0.8 / len(OWN_ARMS)
    xd = np.arange(len(ds_list))
    for ax, metric, ylab in (
        (axes[1], "agree", "(ii) Same as own teacher"),
        (axes[2], "worsens", "(iii) Disagreement worsens"),
        (axes[3], "second_of_disagree", "(iv) Disagreement = 2nd choice"),
    ):
        lo_c = {"agree": "agree_lo", "worsens": "worsens_lo", "second_of_disagree": "second_lo"}[metric]
        hi_c = {"agree": "agree_hi", "worsens": "worsens_hi", "second_of_disagree": "second_hi"}[metric]
        for i, (arm, lbl, col, *_rest) in enumerate(OWN_ARMS):
            r = df_sum[df_sum["arm"] == arm].set_index("dataset").reindex(ds_list)
            if r[metric].isna().all():
                continue
            y = 100 * r[metric].to_numpy()
            err = np.vstack([y - 100 * r[lo_c].to_numpy(), 100 * r[hi_c].to_numpy() - y])
            ax.bar(xd + (i - (len(OWN_ARMS) - 1) / 2) * width, y, width, yerr=err, color=col,
                   error_kw={"elinewidth": 0.6, "capsize": 1.5}, label=lbl)
        ax.set_xticks(xd)
        ax.set_xticklabels([d.replace("SD1 ", "").replace("Brandimarte", "Brand.") for d in ds_list], rotation=30)
        ax.set_title(ylab, pad=3)
    for ax in axes:
        ax.grid(alpha=0.25, linewidth=0.4, axis="y")
    # Legend with each student's mean greedy gap over the evaluated sets
    handles, labels = axes[0].get_legend_handles_labels()
    gaps = df_sum[df_sum["dataset"] == "All"].set_index("arm")["student_gap"]
    labels = [f"{l} (gap {gaps.get(a, float('nan')):.2f}%)" for (a, *_), l in zip(OWN_ARMS, labels)]
    fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0, 1, 0.84))
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    _save_fig(fig, fig_dir / "own_teacher_pairs")


def plot_fig3_teacher_decomposition(df_sum: pd.DataFrame, df_bins: pd.DataFrame, df_cost: pd.DataFrame,
                                    df_pairs: pd.DataFrame, fig_dir: Path) -> None:
    """Paper Fig. 3: where the nested width-16 policy's advantage comes from.

    (a) Teacher gap and student gap per arm (mean over the evaluated sets): the student's loss
        relative to its own teacher is similar for nested and separate KD, so the difference
        between them is mostly the difference between their teachers.
    (b) Agreement with the own teacher by teacher confidence: separate KD copies its teacher most.
    (c) % of disagreements that worsen the makespan (teacher finishes the episode), with the same
        rate for a random action in the same states; paired instance-level differences annotated.
    """
    if df_sum is None or len(df_sum) == 0:
        return
    allr = df_sum[df_sum["dataset"] == "All"].set_index("arm")
    arms = [a for a in OWN_ARMS if a[0] in allr.index]
    short = {"Nested": "Nested", "SeparateKD": "Sep. KD", "Independent": "Indep."}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05), gridspec_kw={"width_ratios": [1.05, 1.0, 0.9]})

    # (a) teacher vs student gap
    ax = axes[0]
    xs = np.arange(len(arms))
    w = 0.36
    top = 0.0
    for i, (arm, lbl, col, *_r) in enumerate(arms):
        tg, sg = float(allr.loc[arm, "teacher_gap"]), float(allr.loc[arm, "student_gap"])
        ax.bar(i - w / 2, tg, w, color=col, alpha=0.35, edgecolor=col, linewidth=0.6, hatch="////")
        ax.bar(i + w / 2, sg, w, color=col, edgecolor=col, linewidth=0.6)
        ax.annotate(f"{sg - tg:+.2f}", (i + w / 2, sg), xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6)
        top = max(top, tg, sg)
    ax.set_xticks(xs)
    ax.set_xticklabels([short[a[0]] for a in arms])
    ax.set_ylim(0, top * 1.55)  # zero baseline: bar heights stay proportional to the gaps
    ax.set_ylabel("Gap (%), mean over sets")
    ax.set_title("(a) Teacher vs. 16-wide student", pad=3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#bbbbbb", edgecolor="#777777", hatch="////", label="teacher (d=64)"),
                       Patch(facecolor="#555555", label="student (d=16)")],
              frameon=False, loc="upper left", fontsize=6)

    # (b) agreement with own teacher by teacher confidence
    ax = axes[1]
    x_idx = np.arange(len(CONF_LABELS))
    for arm, lbl, col, mk, ls in arms:
        b = df_bins[(df_bins["arm"] == arm) & (df_bins["dataset"] == "All")].set_index("conf_bin").reindex(CONF_LABELS)
        ax.plot(x_idx, 100 * b["agree"], marker=mk, linestyle=ls, color=col, label=short[arm])
        ax.fill_between(x_idx, 100 * b["ci_low"], 100 * b["ci_high"], color=col, alpha=0.15)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(CONF_LABELS, rotation=30)
    ax.set_xlabel("Teacher top-1 probability")
    ax.set_ylabel("Same action as teacher (%)")
    ax.set_title("(b) Agreement with own teacher", pad=3)

    # (c) harmful disagreements, with a random action in the same states as reference
    ax = axes[2]
    for i, (arm, lbl, col, *_r) in enumerate(arms):
        r = allr.loc[arm]
        y = 100 * r["worsens"]
        ax.bar(i, y, 0.6, color=col, yerr=[[y - 100 * r["worsens_lo"]], [100 * r["worsens_hi"] - y]],
               error_kw={"elinewidth": 0.6, "capsize": 2})
        c = df_cost[df_cost["arm"] == arm]
        if len(c):
            rnd = 100 * float((c["delta_random_pct"] > 1e-9).mean())
            ax.plot([i - 0.3, i + 0.3], [rnd, rnd], color="#d62728", linestyle="--", linewidth=0.9,
                    label="random action" if i == 0 else None)
    pp = df_pairs[(df_pairs["dataset"] == "All") & (df_pairs["metric"] == "worsens")]

    def _note(a: str, b: str) -> str:
        r = pp[(pp["a"] == a) & (pp["b"] == b)]
        if len(r) == 0:
            return ""
        r = r.iloc[0]
        sig = "*" if (r.ci_low > 0 or r.ci_high < 0) else " (n.s.)"
        return f"{short[a]}−{short[b]}: {100 * r.diff_a_minus_b:+.1f} pp{sig}"

    notes = [n for n in (_note("Nested", "SeparateKD"), _note("SeparateKD", "Independent")) if n]
    ax.text(0.02, 0.98, "\n".join(notes), transform=ax.transAxes, ha="left", va="top", fontsize=5.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([short[a[0]] for a in arms])
    ax.set_ylabel("Disagreements that worsen (%)")
    ax.set_ylim(0, None)
    ax.set_title("(c) Harm of a disagreement", pad=3)
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, hi * 1.6)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=6)

    for a in axes:
        a.grid(alpha=0.25, linewidth=0.4, axis="y")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.tight_layout(pad=0.4, w_pad=1.0, rect=(0, 0, 1, 0.88))
    fig.legend(handles, [f"{l}" for l in labels], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    _save_fig(fig, fig_dir / "fig3_teacher_decomposition")


def own_teacher_readme_lines(df_sum: pd.DataFrame, df_pairs: pd.DataFrame) -> List[str]:
    lab = {a: l for a, l, *_ in OWN_ARMS}

    def pc(x: float, nd: int = 1) -> str:
        return "–" if pd.isna(x) else f"{100*x:.{nd}f}%"

    L = ["## 5. Own-Teacher Pairs (each 16-wide student vs the model it learned from)\n",
         "Teacher drives greedily; the student is scored on the teacher's states. Nested: π1 vs nested π3. "
         "Separate KD: KD d=16 vs independent RL d=64. Independent: standalone d=16 vs independent RL d=64 "
         "(same-regime reference). Branched disagreements are sampled uniformly.\n",
         "| Arm | Dataset | Agree [95% CI] | Agree, teacher ≥0.7 | Worsens [95% CI] | Δ makespan | 2nd choice | Student gap | Teacher gap |",
         "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for r in df_sum.itertuples(index=False):
        L.append(f"| {lab[r.arm]} | {r.dataset} | {pc(r.agree)} [{pc(r.agree_lo)}, {pc(r.agree_hi)}] | "
                 f"{pc(r.agree_conf07)} (n={r.n_confident_steps}) | {pc(r.worsens)} [{pc(r.worsens_lo)}, {pc(r.worsens_hi)}] | "
                 f"{r.delta_mean_pct:+.3f}% | {pc(r.second_of_disagree)} | {r.student_gap:.2f}% | {r.teacher_gap:.2f}% |")
    L += ["", "Paired per-instance differences, all sets pooled (A − B, percentage points; 95% CI):\n",
          "| A − B | Agree | Agree, teacher ≥0.7 | 2nd choice | Worsens | Δ makespan (pp of %) |",
          "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    p = df_pairs[df_pairs["dataset"] == "All"]
    for a, b in OWN_PAIRS:
        cells = []
        for m in ("agree", "agree_conf07", "second_of_disagree", "worsens", "delta_mean_pct"):
            r = p[(p["a"] == a) & (p["b"] == b) & (p["metric"] == m)]
            if len(r) == 0:
                cells.append("–")
                continue
            r = r.iloc[0]
            k = 1.0 if m == "delta_mean_pct" else 100.0
            cells.append(f"{k*r.diff_a_minus_b:+.2f} [{k*r.ci_low:+.2f}, {k*r.ci_high:+.2f}]")
        L.append(f"| {lab[a]} − {lab[b]} | " + " | ".join(cells) + " |")
    L.append("")
    return L

# ==============================================================================
# Plotting & Markdown Report
# ==============================================================================
def plot_e3(df_e3a: pd.DataFrame, fig_dir: Path) -> None:
    sub_ours = df_e3a[(df_e3a["arm"] == "Nested") & (df_e3a["student"] == "pi1")]
    sub_indep = df_e3a[(df_e3a["arm"] == "Nested") & (df_e3a["student"] == INDEP_TAG)]
    if len(sub_ours) == 0:
        return
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.8), sharex=True)
    x_idx = np.arange(len(CONF_LABELS))
    for ax, (ds_name, _) in zip(axes.flat, DATASETS):
        g = sub_ours[sub_ours["dataset"] == ds_name]
        for col, c_key, lbl, mk in (
            ("delta_student_pct", "pi1", "π1 (ours)", "o"),
            ("delta_second_pct", "second", "Teacher 2nd", "s"),
            ("delta_random_pct", "random", "Random", "^"),
        ):
            ys, los, his = [], [], []
            for blbl in CONF_LABELS:
                sb = g[g["conf_bin"] == blbl]
                m, lo, hi = bootstrap_instance_ci(sb, "instance_id", col, n_boot=500)
                ys.append(m)
                los.append(lo)
                his.append(hi)
            ax.plot(x_idx, ys, marker=mk, color=COLORS[c_key], label=lbl)
            ax.fill_between(x_idx, los, his, color=COLORS[c_key], alpha=0.15)
        # Independently trained d=16 policy as student of the SAME nested pi3 teacher (dashed)
        if len(sub_indep) > 0:
            gi = sub_indep[sub_indep["dataset"] == ds_name]
            ys, los, his = [], [], []
            for blbl in CONF_LABELS:
                sb = gi[gi["conf_bin"] == blbl]
                m, lo, hi = bootstrap_instance_ci(sb, "instance_id", "delta_student_pct", n_boot=500)
                ys.append(m)
                los.append(lo)
                his.append(hi)
            ax.plot(x_idx, ys, marker="D", linestyle="--", color=COLORS["indep"], label="Indep. d=16")
            ax.fill_between(x_idx, los, his, color=COLORS["indep"], alpha=0.12)
        ax.axhline(0.0, color="#aaaaaa", linestyle=":", linewidth=0.7)
        ax.set_title(ds_name, pad=2)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(CONF_LABELS, rotation=30)
        ax.grid(alpha=0.25, linewidth=0.4)
    axes[1, 0].set_xlabel("π3 top-1 probability")
    axes[1, 1].set_xlabel("π3 top-1 probability")
    axes[0, 0].set_ylabel("ΔMakespan (%)")
    axes[1, 0].set_ylabel("ΔMakespan (%)")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.5)
    _save_fig(fig, fig_dir / "e3_disagreement_cost")


def plot_e2(df_bins: pd.DataFrame, fig_dir: Path) -> None:
    if len(df_bins) == 0:
        return
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.8), sharex=True, sharey=True)
    x_idx = np.arange(len(CONF_LABELS))
    arm_styles = [
        ("Nested (ours)", COLORS["pi1"], "o", "-"),
        ("Separate-student KD", COLORS["sep_kd"], "s", "--"),
        ("Independent (d=16)", COLORS["indep"], "^", ":"),
    ]
    for ax, (ds_name, _) in zip(axes.flat, DATASETS):
        g = df_bins[(df_bins["dataset"] == ds_name) & (df_bins["conf_bin"].isin(CONF_LABELS))]
        for arm_lbl, col, mk, ls in arm_styles:
            sa = g[g["arm"] == arm_lbl].set_index("conf_bin").reindex(CONF_LABELS)
            ax.plot(x_idx, sa["agreement"], marker=mk, linestyle=ls, color=col, label=arm_lbl)
            ax.fill_between(x_idx, sa["ci_low"], sa["ci_high"], color=col, alpha=0.14)
        ax.set_title(ds_name, pad=2)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(CONF_LABELS, rotation=30)
        ax.grid(alpha=0.25, linewidth=0.4)
    axes[0, 0].set_ylabel("Top-1 Agreement")
    axes[1, 0].set_ylabel("Top-1 Agreement")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.5)
    _save_fig(fig, fig_dir / "e2_confident_agreement")


def plot_e4(df_prog: pd.DataFrame, fig_dir: Path) -> None:
    if df_prog is None or len(df_prog) == 0:
        return
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.7), sharex=True)
    sub_q1 = df_prog[df_prog["q"] == 1]
    for ax, (ds_name, _) in zip(axes.flat, DATASETS):
        for var, col, ls, lbl in (
            ("with_bmix", COLORS["pi1"], "-", "With B_mix"),
            ("no_bmix", COLORS["no_bmix"], "--", "No B_mix (α=0)"),
        ):
            s = sub_q1[(sub_q1["dataset"] == ds_name) & (sub_q1["variant"] == var)].sort_values("pbin")
            ax.plot(s["progress_mid"], s["kl_mean"], linestyle=ls, color=col, label=lbl)
            ax.fill_between(s["progress_mid"], s["ci_low"], s["ci_high"], color=col, alpha=0.16)
        ax.set_title(ds_name, pad=2)
        ax.grid(alpha=0.25, linewidth=0.4)
    axes[1, 0].set_xlabel("Episode progress t / T")
    axes[1, 1].set_xlabel("Episode progress t / T")
    axes[0, 0].set_ylabel("Student-state KL(π3‖π1)")
    axes[1, 0].set_ylabel("Student-state KL(π3‖π1)")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.5)
    _save_fig(fig, fig_dir / "e4_kl_drift_over_episode")


def write_e234_readme(
    out_md: Path,
    df_e3a_sum: Optional[pd.DataFrame],
    df_e3b_sum: Optional[pd.DataFrame],
    df_e2_paired: Optional[pd.DataFrame],
    df_e4_sum: Optional[pd.DataFrame],
    own_lines: Optional[List[str]] = None,
) -> None:
    lines = ["# Mechanistic Analyses E3, E2, and E4\n"]

    if df_e3a_sum is not None and len(df_e3a_sum) > 0:
        lines.append("## 1. E3A: Sampled Counterfactual Disagreement Cost (Mean % ΔMakespan)\n")
        lines.append("| Arm | Student | Dataset | Student Cost [95% CI] | Teacher 2nd Cost | Random Cost | Student == 2nd |")
        lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
        for r in df_e3a_sum.itertuples(index=False):
            lines.append(
                f"| {r.arm} | {r.student} | {r.dataset} | "
                f"{r.stu_mean:+.3f}% [{r.stu_lo:+.3f}, {r.stu_hi:+.3f}] | "
                f"{r.sec_mean:+.3f}% | {r.rnd_mean:+.3f}% | {r.stu_eq_2nd*100:.1f}% |"
            )
        lines.append("")

    if df_e3b_sum is not None and len(df_e3b_sum) > 0:
        lines.append("## 2. E3B: Exact Telescoping Gap Decomposition\n")
        lines.append("| Dataset | Policy | Instances | Max Telescoping Err | Disagreements/Ep | Zero-Cost (Δ=0) | Non-Positive (Δ≤0) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for (ds_name, q), g in df_e3b_sum.groupby(["dataset", "q"], sort=False):
            tot_d = max(g["n_disagreements"].sum(), 1)
            lines.append(
                f"| {ds_name} | π{q} | {len(g)} | {g['telescoping_err'].max():.2e} | "
                f"{g['n_disagreements'].mean():.1f} | {100.0*g['n_zero_cost_disagreements'].sum()/tot_d:.1f}% | "
                f"{100.0*g['n_nonpos_cost_disagreements'].sum()/tot_d:.1f}% |"
            )
        lines.append("")

    if df_e2_paired is not None and len(df_e2_paired) > 0:
        lines.append("## 3. E2: Agreement on Confident States (Teacher Top-1 ≥ 0.7)\n")
        lines.append("| Dataset | Nested (ours) | Separate KD | Independent | Nested − SepKD [95% CI] | Nested − Indep [95% CI] |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for r in df_e2_paired.itertuples(index=False):
            lines.append(
                f"| {r.dataset} | {r.nested_conf_agree*100:.2f}% | {r.sepkd_conf_agree*100:.2f}% | "
                f"{r.indep_conf_agree*100:.2f}% | "
                f"{r.diff_vs_sepkd*100:+.2f} pp [{r.diff_vs_sepkd_ci_low*100:+.2f}, {r.diff_vs_sepkd_ci_high*100:+.2f}] | "
                f"{r.diff_vs_indep*100:+.2f} pp [{r.diff_vs_indep_ci_low*100:+.2f}, {r.diff_vs_indep_ci_high*100:+.2f}] |"
            )
        lines.append("")

    if df_e4_sum is not None and len(df_e4_sum) > 0:
        lines.append("## 4. E4: State-Distribution Drift (With B_mix vs. α_dag = 0)\n")
        lines.append("| Dataset | Policy | KL_stu (With B_mix) | KL_stu (No B_mix) | Reduction [95% CI] | Drift Ratio (With / No) | Gap (With / No) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in df_e4_sum.itertuples(index=False):
            lines.append(
                f"| {r.dataset} | π{r.q} | {r.kl_student_with_bmix:.4f} | {r.kl_student_no_bmix:.4f} | "
                f"{r.student_kl_reduction:+.4f} [{r.reduction_ci_low:+.4f}, {r.reduction_ci_high:+.4f}] | "
                f"{r.drift_ratio_with_bmix:.2f} / {r.drift_ratio_no_bmix:.2f} | "
                f"{r.gap_with_bmix:.2f}% / {r.gap_no_bmix:.2f}% |"
            )
        lines.append("")

    if own_lines:
        lines.extend(own_lines)

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["all", "e3", "e2", "e4", "e3a_indep", "own_teacher", "own_teacher_plot"],
                   default="all",
                   help="e3a_indep: only run E3A with the independent d=16 student against the nested pi3 "
                        "and merge it into the existing results/e3a_sampled_costs.csv. "
                        "own_teacher: nested pi1 vs nested pi3, separate KD d=16 vs independent d=64, "
                        "independent d=16 vs independent d=64 (all Fig. 3 panels; not part of 'all'). "
                        "own_teacher_plot: redraw the own-teacher figures from results/own_teacher_*.csv only")
    p.add_argument("--nested_ckpt", type=str, default="MatSched/checkpoints/exp_v5/sd1_10x5/best.pt")
    p.add_argument("--pure_l3_ckpt", type=str, default="MatSched/checkpoints/exp_v5/abl_pure_l3_10x5/best.pt")
    p.add_argument("--sep_kd_ckpt", type=str, default="MatSched/checkpoints/exp_v5/ctrl_conv_kd_d16_10x5/best.pt")
    p.add_argument("--indep_ckpt", type=str, default="MatSched/checkpoints/exp_v5/abl_standalone_d16_10x5/best.pt")
    p.add_argument("--no_bmix_ckpt", type=str, default="MatSched/checkpoints/exp_v5/ctrl_no_bmix_10x5/best.pt")
    p.add_argument("--e3a_samples", type=int, default=5)
    p.add_argument("--e3b_n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--own_samples", type=int, default=5,
                   help="own_teacher: disagreement steps branched per instance")
    p.add_argument("--own_sampling", choices=["uniform", "stratified"], default="uniform",
                   help="own_teacher: how branched disagreement steps are drawn (uniform = representative rates)")
    p.add_argument("--own_fresh", action="store_true",
                   help="own_teacher: delete results/own_teacher_parts/ and start over (default: resume)")
    p.add_argument("--max_instances", type=int, default=0,
                   help="Use only the first N instances of each dataset (0 = all); for quick checks")
    args = p.parse_args()

    if args.mode == "own_teacher_plot":
        res_dir, fig_dir = REPO_ROOT / "results", REPO_ROOT / "figures"
        df_sum = pd.read_csv(res_dir / "own_teacher_summary.csv")
        df_bins = pd.read_csv(res_dir / "own_teacher_agree_by_bin.csv")
        df_cost = pd.read_csv(res_dir / "own_teacher_costs.csv")
        df_pairs = pd.read_csv(res_dir / "own_teacher_paired_diffs.csv")
        plot_own_teacher(df_sum, df_bins, fig_dir)
        plot_fig3_teacher_decomposition(df_sum, df_bins, df_cost, df_pairs, fig_dir)
        print("[own_teacher_plot] redrew figures/own_teacher_pairs and figures/fig3_teacher_decomposition")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_fjsp_env()
    loaded_datasets = {name: load_fjsp_dataset_and_baseline(rel_p) for name, rel_p in DATASETS}
    if args.max_instances > 0:
        loaded_datasets = {k: _truncate_dataset(v, args.max_instances) for k, v in loaded_datasets.items()}

    res_dir = REPO_ROOT / "results"
    fig_dir = REPO_ROOT / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    nested_mod, K = load_model(REPO_ROOT / args.nested_ckpt, device)
    pure_p = REPO_ROOT / args.pure_l3_ckpt
    sepkd_p = REPO_ROOT / args.sep_kd_ckpt
    indep_p = REPO_ROOT / args.indep_ckpt
    nobmix_p = REPO_ROOT / args.no_bmix_ckpt

    df_e3a_sum, df_e3b_sum, df_e2_paired, df_e4_sum = None, None, None, None
    own_lines: Optional[List[str]] = None

    # --- Own-teacher pairs (Fig. 3); standalone mode, keeps the other README sections ---
    if args.mode == "own_teacher":
        parts_dir = res_dir / "own_teacher_parts"
        if args.own_fresh and parts_dir.exists():
            import shutil
            shutil.rmtree(parts_dir)
        own_settings = {
            "nested_ckpt": args.nested_ckpt, "pure_l3_ckpt": args.pure_l3_ckpt,
            "sep_kd_ckpt": args.sep_kd_ckpt, "indep_ckpt": args.indep_ckpt,
            "own_samples": args.own_samples, "own_sampling": args.own_sampling,
            "seed": args.seed, "max_instances": args.max_instances,
        }
        df_cost, df_steps, df_gap = run_own_teacher(
            nested_mod, K, pure_p, sepkd_p, indep_p, env, loaded_datasets, device,
            args.own_samples, args.seed, sampling=args.own_sampling,
            parts_dir=parts_dir, settings=own_settings)
        df_sum, df_bins, df_pairs = summarize_own_teacher(df_cost, df_steps, df_gap, args.seed)
        df_cost.to_csv(res_dir / "own_teacher_costs.csv", index=False)
        df_steps.to_csv(res_dir / "own_teacher_steps.csv", index=False)
        df_gap.to_csv(res_dir / "own_teacher_gaps.csv", index=False)
        df_sum.to_csv(res_dir / "own_teacher_summary.csv", index=False)
        df_bins.to_csv(res_dir / "own_teacher_agree_by_bin.csv", index=False)
        df_pairs.to_csv(res_dir / "own_teacher_paired_diffs.csv", index=False)
        plot_own_teacher(df_sum, df_bins, fig_dir)
        plot_fig3_teacher_decomposition(df_sum, df_bins, df_cost, df_pairs, fig_dir)
        own_lines = own_teacher_readme_lines(df_sum, df_pairs)
        for name in ("e3a_summary.csv", "e3b_summary.csv", "e2_confident_paired.csv", "e4_drift_summary.csv"):
            f = res_dir / name
            if f.exists():
                if name.startswith("e3a"):
                    df_e3a_sum = pd.read_csv(f)
                elif name.startswith("e3b"):
                    df_e3b_sum = pd.read_csv(f)
                elif name.startswith("e2"):
                    df_e2_paired = pd.read_csv(f)
                else:
                    df_e4_sum = pd.read_csv(f)

    # --- E3 ---
    if args.mode in ("all", "e3"):
        e3a_parts = [
            run_e3a_for_arm("Nested", nested_mod, 3, nested_mod, 1, "pi1", K, env, loaded_datasets, device, args.e3a_samples, args.seed),
            run_e3a_for_arm("Nested", nested_mod, 3, nested_mod, 2, "pi2", K, env, loaded_datasets, device, args.e3a_samples, args.seed + 1),
        ]
        df_ind = run_e3a_indep_vs_nested(nested_mod, K, indep_p, env, loaded_datasets, device, args.e3a_samples, args.seed)
        if df_ind is not None:
            e3a_parts.append(df_ind)
        if pure_p.exists() and indep_p.exists():
            pure_mod, _ = load_model(pure_p, device)
            ind_mod, _ = load_model(indep_p, device)
            e3a_parts.append(
                run_e3a_for_arm("Independent", pure_mod, 3, ind_mod, 3, "d16_indep", K, env, loaded_datasets, device, args.e3a_samples, args.seed + 2)
            )

        df_e3a = pd.concat(e3a_parts, ignore_index=True)
        df_e3a.to_csv(res_dir / "e3a_sampled_costs.csv", index=False)

        df_e3a_sum = summarize_e3a(df_e3a, args.seed)
        df_e3a_sum.to_csv(res_dir / "e3a_summary.csv", index=False)
        plot_e3(df_e3a, fig_dir)

        df_e3b_steps, df_e3b_sum = run_e3b_exact(nested_mod, K, env, loaded_datasets, device, n_inst=args.e3b_n)
        df_e3b_steps.to_csv(res_dir / "e3b_exact_steps.csv", index=False)
        df_e3b_sum.to_csv(res_dir / "e3b_summary.csv", index=False)

    # --- E3A: independent d=16 student only (merge into existing results) ---
    if args.mode == "e3a_indep":
        csv_p = res_dir / "e3a_sampled_costs.csv"
        if not csv_p.exists():
            raise FileNotFoundError(f"{csv_p} not found: run --mode e3 first")
        df_old = pd.read_csv(csv_p)
        df_ind = run_e3a_indep_vs_nested(nested_mod, K, indep_p, env, loaded_datasets, device, args.e3a_samples, args.seed)
        if df_ind is not None:
            df_old = df_old[~((df_old["arm"] == "Nested") & (df_old["student"] == INDEP_TAG))]
            df_e3a = pd.concat([df_old, df_ind], ignore_index=True)
            df_e3a.to_csv(csv_p, index=False)
            df_e3a_sum = summarize_e3a(df_e3a, args.seed)
            df_e3a_sum.to_csv(res_dir / "e3a_summary.csv", index=False)
            plot_e3(df_e3a, fig_dir)
        # Keep the other README sections from existing CSVs
        for name, var in (("e3b_summary.csv", "b"), ("e2_confident_paired.csv", "e2"), ("e4_drift_summary.csv", "e4")):
            f = res_dir / name
            if f.exists():
                if var == "b":
                    df_e3b_sum = pd.read_csv(f)
                elif var == "e2":
                    df_e2_paired = pd.read_csv(f)
                else:
                    df_e4_sum = pd.read_csv(f)

    # --- E2 ---
    if args.mode in ("all", "e2"):
        if pure_p.exists() and sepkd_p.exists() and indep_p.exists():
            pure_mod, _ = load_model(pure_p, device)
            sepkd_mod, _ = load_model(sepkd_p, device)
            indep_mod, _ = load_model(indep_p, device)
            df_e2_bins, df_e2_paired = run_e2(nested_mod, pure_mod, sepkd_mod, indep_mod, K, env, loaded_datasets, device, args.seed)
            df_e2_bins.to_csv(res_dir / "e2_agreement_bins.csv", index=False)
            df_e2_paired.to_csv(res_dir / "e2_confident_paired.csv", index=False)
            plot_e2(df_e2_bins, fig_dir)
        else:
            print(f"[E2 SKIP] Missing one of control ckpts: {pure_p}, {sepkd_p}, {indep_p}")

    # --- E4 ---
    if args.mode in ("all", "e4"):
        if nobmix_p.exists():
            nobmix_mod, _ = load_model(nobmix_p, device)
            df_e4_sum, df_e4_prog = run_e4(nested_mod, nobmix_mod, K, env, loaded_datasets, device, args.seed)
            df_e4_sum.to_csv(res_dir / "e4_drift_summary.csv", index=False)
            df_e4_prog.to_csv(res_dir / "e4_drift_by_progress.csv", index=False)
            plot_e4(df_e4_prog, fig_dir)
        else:
            print(f"[E4 SKIP] Missing no-B_mix checkpoint: {nobmix_p} (run train step in analysis/run_e234.sh first)")

    if own_lines is None and (res_dir / "own_teacher_summary.csv").exists():
        own_lines = own_teacher_readme_lines(pd.read_csv(res_dir / "own_teacher_summary.csv"),
                                             pd.read_csv(res_dir / "own_teacher_paired_diffs.csv"))
    write_e234_readme(REPO_ROOT / "analysis" / "README_E234.md", df_e3a_sum, df_e3b_sum, df_e2_paired, df_e4_sum,
                      own_lines)
    print("Finished E2/E3/E4 analysis cleanly.")


if __name__ == "__main__":
    main()
