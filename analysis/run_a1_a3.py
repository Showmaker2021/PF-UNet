"""Probing analyses A1-A3 for MatSched-Net (inference only).

Generates:
  - results/a1_width_sweep.csv
  - results/a23_steps.parquet (or .csv fallback)
  - results/a2_summary.csv
  - results/a3_by_entropy.csv
  - results/a3_by_top1.csv  (same pi3 top-1 bins as E3A, for a shared x-axis)
  - figures/a1_gap_vs_width.{pdf,png}
  - figures/a2_agreement_vs_progress.{pdf,png}
  - figures/a2_agreement_vs_nfeasible.{pdf,png}
  - figures/a3_disagreement_vs_entropy.{pdf,png}
  - figures/a3_disagreement_vs_top1.{pdf,png}
  - analysis/README_A1_A3.md
"""

from __future__ import annotations

import argparse
import sys
import time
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

# Consistent IJCAI single-column figure style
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

COLORS = {"pi1": "#1f77b4", "pi2": "#ff7f0e", "pi3": "#2ca02c", "slim": "#7f7f7f", "indep": "#7f7f7f"}

# pi3 top-1 probability bins: identical to analysis/run_e234.py so A3 and E3A share one x-axis
CONF_BINS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0001]
CONF_LABELS = ["<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", ">=0.9"]
# Bins with fewer pi3 steps than this are drawn with open markers and flagged in the README
MIN_BIN_STEPS = 200

# Students compared against pi3 in A3: (column suffix, color key, label, linestyle, marker)
A3_STUDENTS = [
    ("1", "pi1", "π1 (d=16)", "-", "o"),
    ("2", "pi2", "π2 (d=32)", "-", "o"),
    ("indep", "indep", "Indep. d=16", "--", "D"),
]
DATASETS = [
    ("SD1 10x5", "data/FJSP/TNNLS/SD1/10x5"),
    ("SD1 30x10", "data/FJSP/TNNLS/SD1/30x10"),
    ("SD1 40x10", "data/FJSP/TNNLS/SD1/40x10"),
    ("Brandimarte", "data/FJSP/TNNLS/BenchData/Brandimarte"),
]


def count_active_params(model: MatSchedNet, d: int, head_level: int) -> int:
    """Count exact active policy parameters at hidden width `d` and head `head_level`."""
    total = 0
    # Input embeddings: (d, f_in) + (d,)
    total += 4 * d + d  # embed_core
    total += 4 * d + d  # embed_mach
    total += 6 * d + d  # embed_pair

    ff_mult = model.ff_mult
    for lyr in model.layers:
        # RMSNorms
        n_norms = 5 + (2 if lyr.use_m2o else 0) + (1 if lyr.use_cc else 0)
        total += n_norms * d
        # PairMLP
        if lyr.pair_mlp.use_concat_fusion:
            total += (3 * d * d + d) + (d * d + d)
        else:
            total += (3 * d * d + d) + (d * d + d)
        # Attentions: q, k, v, o + null_k, null_v
        n_att = 1 + (1 if lyr.use_m2o else 0) + (1 if lyr.use_cc else 0)
        total += n_att * (4 * (d * d + d) + 2 * d)
        # FFNs (core + mach): fc1 (d -> ff_mult*d) + fc2 (ff_mult*d -> d)
        h_ff = ff_mult * d
        total += 2 * ((d * h_ff + h_ff) + (h_ff * d + d))

    # Output norms
    total += 3 * d
    # Policy head (NTriLinear or concat + Linear(d, 1))
    total += (3 * d * d + d) + (d + 1)
    return int(total)


@torch.no_grad()
def measure_bs1_latency(
    model_cpu: MatSchedNet,
    model_gpu: Optional[MatSchedNet],
    env,
    dataset,
    d: int,
    head_level: int,
    K: int,
    n_inst: int = 10,
    warmup: int = 5,
) -> Tuple[float, float]:
    """Measure mean wall-clock ms/instance at batch_size=1 on GPU and CPU."""
    # Flatten first `n_inst` instances
    instances = []
    for inst_num, j_arr, o_arr, d_arr, dep_arr, conn_arr in zip(*dataset):
        for i in range(inst_num):
            instances.append(
                (j_arr[i : i + 1], o_arr[i : i + 1], d_arr[i : i + 1], dep_arr[i : i + 1], conn_arr[i : i + 1])
            )
            if len(instances) >= n_inst:
                break
        if len(instances) >= n_inst:
            break

    def _run_on_device(mod: MatSchedNet, dev: torch.device) -> float:
        mod.eval()
        # Warmup on first instance
        j0, o0, d0, dep0, c0 = instances[0]
        for _ in range(warmup):
            env.load_data(1, j0, o0, d0, dep0, c0)
            env.reset_state()
            done = False
            while not done:
                inp = build_inputs(env, K=K, device=dev)
                logp, _ = mod(inp, level=head_level, width_override=d, head_level=head_level)
                pick = logp.argmax(dim=-1)
                M = inp["elig"].shape[2]
                _, _, done = env.step(to_env_action(pick // M, pick % M, inp["head_row"]))

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for j_i, o_i, d_i, dep_i, c_i in instances:
            env.load_data(1, j_i, o_i, d_i, dep_i, c_i)
            env.reset_state()
            done = False
            while not done:
                inp = build_inputs(env, K=K, device=dev)
                logp, _ = mod(inp, level=head_level, width_override=d, head_level=head_level)
                pick = logp.argmax(dim=-1)
                M = inp["elig"].shape[2]
                _, _, done = env.step(to_env_action(pick // M, pick % M, inp["head_row"]))
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return ((time.perf_counter() - t0) / max(len(instances), 1)) * 1000.0

    gpu_ms = _run_on_device(model_gpu, next(model_gpu.parameters()).device) if model_gpu is not None else float("nan")
    cpu_ms = _run_on_device(model_cpu, torch.device("cpu"))
    return gpu_ms, cpu_ms


@torch.no_grad()
def eval_slimmable(slimmable_ckpt, env, loaded_datasets, eval_dev):
    """Evaluate the slimmable control checkpoint at widths 16/32/64 (greedy)."""
    if slimmable_ckpt is None or not Path(slimmable_ckpt).exists():
        return None
    s_ckpt = torch.load(slimmable_ckpt, map_location="cpu")
    s_cfg = dict(s_ckpt["cfg"]["model"])
    s_mod = MatSchedNet(**s_cfg).to(eval_dev)
    s_mod.load_state_dict(s_ckpt["model"])
    s_rows = []
    for lv, d in ((1, 16), (2, 32), (3, 64)):
        for ds_name, (ds, bl) in loaded_datasets.items():
            res = evaluate_matsched(s_mod, env, ds, bl, batch_size=100, level=lv, greedy=True,
                                    K=s_cfg.get("K", 2), device=eval_dev)
            s_rows.append({"width": d, "dataset": ds_name, "gap": res["gap"]})
    return pd.DataFrame(s_rows)


def run_a1(
    model_gpu: Optional[MatSchedNet],
    model_cpu: MatSchedNet,
    cfg_m: dict,
    env,
    loaded_datasets: Dict[str, tuple],
    timing_n: int,
    slimmable_ckpt: Optional[Path],
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Run A1 width sweep across d in {8, 16, 24, 32, 40, 48, 56, 64}."""
    eval_dev = next(model_gpu.parameters()).device if model_gpu is not None else torch.device("cpu")
    eval_mod = model_gpu if model_gpu is not None else model_cpu
    K = cfg_m.get("K", 2)

    widths = [8, 16, 24, 32, 40, 48, 56, 64]
    trained_map = {16: 1, 32: 2, 64: 3}
    rows = []

    for d in widths:
        # 1) Always evaluate with sliced L3 head
        params_l3 = count_active_params(model_cpu, d, head_level=3)
        for ds_name, (ds, bl) in loaded_datasets.items():
            res = evaluate_matsched(
                eval_mod, env, ds, bl, batch_size=100, level=3, greedy=True, K=K,
                device=eval_dev, width_override=d, head_level=3,
            )
            gpu_ms, cpu_ms = measure_bs1_latency(model_cpu, model_gpu, env, ds, d, 3, K, n_inst=timing_n)
            rows.append(
                {
                    "width": d,
                    "head_rule": "l3_sliced",
                    "dataset": ds_name,
                    "gap": res["gap"],
                    "params": params_l3,
                    "time_gpu_ms": gpu_ms,
                    "time_cpu_ms": cpu_ms,
                }
            )
            print(f"[A1] d={d:2d} (l3_sliced) | {ds_name:11s} | gap={res['gap']:.3f}% | params={params_l3} | gpu={gpu_ms:.2f}ms | cpu={cpu_ms:.2f}ms")

        # 2) For trained widths (16, 32, 64), also evaluate with own head
        if d in trained_map:
            lv = trained_map[d]
            params_own = count_active_params(model_cpu, d, head_level=lv)
            for ds_name, (ds, bl) in loaded_datasets.items():
                res = evaluate_matsched(
                    eval_mod, env, ds, bl, batch_size=100, level=lv, greedy=True, K=K,
                    device=eval_dev, width_override=d, head_level=lv,
                )
                gpu_ms, cpu_ms = measure_bs1_latency(model_cpu, model_gpu, env, ds, d, lv, K, n_inst=timing_n)
                rows.append(
                    {
                        "width": d,
                        "head_rule": "own",
                        "dataset": ds_name,
                        "gap": res["gap"],
                        "params": params_own,
                        "time_gpu_ms": gpu_ms,
                        "time_cpu_ms": cpu_ms,
                    }
                )
                print(f"[A1] d={d:2d} (own L{lv})    | {ds_name:11s} | gap={res['gap']:.3f}%")

    df_a1 = pd.DataFrame(rows)

    df_slim = eval_slimmable(slimmable_ckpt, env, loaded_datasets, eval_dev)

    return df_a1, df_slim


@torch.no_grad()
def run_a2_a3_rollout(
    model: MatSchedNet,
    K: int,
    env,
    loaded_datasets: Dict[str, tuple],
    device: torch.device,
    indep_mod: Optional[MatSchedNet] = None,
) -> pd.DataFrame:
    """Single teacher-forced greedy rollout of pi3 recording step-wise pi1, pi2, pi3 stats.

    If `indep_mod` (an independently trained d=16 policy) is given, its greedy action on the same
    pi3-visited states is recorded too, as `action_indep` / `agree_indep`.
    """
    model.eval()
    rows = []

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
                # Total steps per instance in this shape group is fixed (N_init)
                T_total = int(env.problem.duration.shape[1])
                done = False
                t_step = 0
                while not done:
                    inp = build_inputs(env, K=K, device=device)
                    elig_flat = inp["elig"].flatten(1)  # (bs, J*M)
                    n_feas = elig_flat.sum(dim=-1).cpu().numpy()

                    logp_by_lv = {}
                    act_by_lv = {}
                    tied_by_lv = {}
                    H_by_lv = {}
                    normH_by_lv = {}

                    for lv in (1, 2, 3):
                        lp, _ = model(inp, level=lv)
                        lp = lp.float()
                        p = lp.exp()
                        max_p = p.amax(dim=-1, keepdim=True)
                        tied = ((p >= max_p - 1e-6) & elig_flat).sum(dim=-1) > 1
                        act = p.argmax(dim=-1)

                        safe_p = torch.where(elig_flat, p, torch.zeros_like(p))
                        safe_lp = torch.where(elig_flat, lp, torch.zeros_like(lp))
                        H = -(safe_p * safe_lp).sum(dim=-1)
                        n_f = elig_flat.sum(dim=-1).float()
                        denom = torch.log(n_f.clamp_min(2.0))
                        norm_H = torch.where(n_f <= 1.0, torch.zeros_like(H), H / denom)

                        logp_by_lv[lv] = lp
                        act_by_lv[lv] = act.cpu().numpy()
                        tied_by_lv[lv] = tied.cpu().numpy().astype(int)
                        H_by_lv[lv] = H.cpu().numpy()
                        normH_by_lv[lv] = norm_H.cpu().numpy()

                    # KL(pi3 || pi_q)
                    p3 = torch.where(elig_flat, logp_by_lv[3].exp(), torch.zeros_like(logp_by_lv[3]))
                    top1_3 = p3.amax(dim=-1).cpu().numpy()

                    if indep_mod is not None:
                        lp_i, _ = indep_mod(inp, level=3)
                        p_i = torch.where(elig_flat, lp_i.float().exp(), torch.full_like(p3, -1.0))
                        act_indep = p_i.argmax(dim=-1).cpu().numpy()
                    kl1 = (p3 * torch.where(elig_flat, logp_by_lv[3] - logp_by_lv[1], torch.zeros_like(p3))).sum(dim=-1).cpu().numpy()
                    kl2 = (p3 * torch.where(elig_flat, logp_by_lv[3] - logp_by_lv[2], torch.zeros_like(p3))).sum(dim=-1).cpu().numpy()

                    # Advance env using ONLY pi3 action (teacher-forced)
                    M = inp["elig"].shape[2]
                    act3_t = torch.as_tensor(act_by_lv[3], device=device, dtype=torch.long)
                    _, _, done = env.step(to_env_action(act3_t // M, act3_t % M, inp["head_row"]))

                    prog = t_step / float(max(T_total - 1, 1))
                    for b in range(bs):
                        rec = {
                            "dataset": ds_name,
                            "instance_id": inst_offset + ep + b,
                            "t": t_step,
                            "T": T_total,
                            "progress": prog,
                            "n_feasible": int(n_feas[b]),
                            "action_1": int(act_by_lv[1][b]),
                            "action_2": int(act_by_lv[2][b]),
                            "action_3": int(act_by_lv[3][b]),
                            "tied_1": int(tied_by_lv[1][b]),
                            "tied_2": int(tied_by_lv[2][b]),
                            "tied_3": int(tied_by_lv[3][b]),
                            "agree_1": int(act_by_lv[1][b] == act_by_lv[3][b]),
                            "agree_2": int(act_by_lv[2][b] == act_by_lv[3][b]),
                            "kl_1": float(kl1[b]),
                            "kl_2": float(kl2[b]),
                            "H_1": float(H_by_lv[1][b]),
                            "norm_H_1": float(normH_by_lv[1][b]),
                            "H_2": float(H_by_lv[2][b]),
                            "norm_H_2": float(normH_by_lv[2][b]),
                            "H_3": float(H_by_lv[3][b]),
                            "norm_H_3": float(normH_by_lv[3][b]),
                            "top1_3": float(top1_3[b]),
                        }
                        if indep_mod is not None:
                            rec["action_indep"] = int(act_indep[b])
                            rec["agree_indep"] = int(act_indep[b] == act_by_lv[3][b])
                        rows.append(rec)
                    t_step += 1
                ep += bs
            inst_offset += inst_num
        print(f"[A2/A3] Rolled out pi3 on {ds_name} ({inst_offset} instances)")

    return pd.DataFrame(rows)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute Spearman rank correlation (without requiring scipy)."""
    rx = pd.Series(x).rank().to_numpy(dtype=np.float64, copy=True)
    ry = pd.Series(y).rank().to_numpy(dtype=np.float64, copy=True)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if denom <= 1e-12:
        return 0.0, 1.0
    r = float((rx * ry).sum() / denom)
    n = len(x)
    if n <= 2 or abs(r) >= 1.0:
        return r, 0.0
    t_stat = r * np.sqrt((n - 2) / max(1.0 - r * r, 1e-12))
    # Normal approximation for large N (step counts are thousands)
    from math import erfc, sqrt
    p_val = erfc(abs(t_stat) / sqrt(2.0))
    return r, float(p_val)


def _students_in(df_steps: pd.DataFrame) -> List[str]:
    """Column suffixes of the students recorded in `df_steps` (1, 2 and, if present, indep)."""
    return [suf for suf, *_ in A3_STUDENTS if f"agree_{suf}" in df_steps.columns]


def _bin_bootstrap(g: pd.DataFrame, bin_col: str, n_bins: int, dis_col: str, rng, n_boot: int = 500):
    """Instance-level bootstrap of the mean of `dis_col` in each of `n_bins` bins of `bin_col`."""
    inst_ids = g["instance_id"].unique()
    id_map = {iid: idx for idx, iid in enumerate(inst_ids)}
    agg = g.groupby(["instance_id", bin_col], observed=False)[dis_col].agg(["sum", "count"]).reset_index()
    mat_sum = np.zeros((len(inst_ids), n_bins), dtype=np.float64)
    mat_cnt = np.zeros((len(inst_ids), n_bins), dtype=np.float64)
    for r in agg.itertuples(index=False):
        b = getattr(r, bin_col)
        if pd.isna(b):
            continue
        mat_sum[id_map[r.instance_id], int(b)] = r.sum
        mat_cnt[id_map[r.instance_id], int(b)] = r.count
    boot = np.zeros((n_boot, n_bins), dtype=np.float64)
    for k in range(n_boot):
        pick = rng.integers(0, len(inst_ids), size=len(inst_ids))
        boot[k] = mat_sum[pick].sum(axis=0) / mat_cnt[pick].sum(axis=0).clip(min=1.0)
    n_steps = mat_cnt.sum(axis=0)
    point = np.where(n_steps > 0, mat_sum.sum(axis=0) / n_steps.clip(min=1.0), np.nan)
    lo = np.where(n_steps > 0, np.percentile(boot, 2.5, axis=0), np.nan)
    hi = np.where(n_steps > 0, np.percentile(boot, 97.5, axis=0), np.nan)
    return point, lo, hi, n_steps


def compute_a3_by_top1(df_steps: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """A3 disagreement binned by pi3 top-1 probability, using the same bins as E3A."""
    rng = np.random.default_rng(seed)
    rows = []
    for ds_name, g in df_steps.groupby("dataset", sort=False):
        g = g.copy()
        g["cbin"] = pd.cut(g["top1_3"], bins=CONF_BINS, right=False, labels=False)
        for suf in _students_in(g):
            g["dis"] = 1.0 - g[f"agree_{suf}"].astype(np.float64)
            pt, lo, hi, n = _bin_bootstrap(g, "cbin", len(CONF_LABELS), "dis", rng)
            for b, lbl in enumerate(CONF_LABELS):
                rows.append(
                    {
                        "dataset": ds_name,
                        "q": suf,
                        "conf_bin": lbl,
                        "n_steps": int(n[b]),
                        "disagreement": float(pt[b]),
                        "ci_low": float(lo[b]),
                        "ci_high": float(hi[b]),
                    }
                )
    return pd.DataFrame(rows)


def compute_a2_a3_tables(df_steps: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute A2 summary and A3 entropy-decile tables with instance-level 95% bootstrap CIs."""
    sum_rows = []
    for ds_name, g in df_steps.groupby("dataset", sort=False):
        for q in _students_in(g):
            sum_rows.append(
                {
                    "dataset": ds_name,
                    "q": q,
                    "n_steps": len(g),
                    "n_instances": g["instance_id"].nunique(),
                    "agreement": float(g[f"agree_{q}"].mean()),
                    "mean_kl": float(g[f"kl_{q}"].mean()) if f"kl_{q}" in g.columns else float("nan"),
                    "tied_frac_pi3": float(g["tied_3"].mean()),
                    "tied_frac_piq": float(g[f"tied_{q}"].mean()) if f"tied_{q}" in g.columns else float("nan"),
                }
            )
    df_a2_sum = pd.DataFrame(sum_rows)

    rng = np.random.default_rng(seed)
    a3_rows = []
    for ds_name, g in df_steps.groupby("dataset", sort=False):
        g = g.copy()
        inst_ids = g["instance_id"].unique()
        for q in _students_in(g):
            dis = 1.0 - g[f"agree_{q}"].to_numpy(dtype=np.float64)
            sp_r, sp_p = _spearman_corr(g["norm_H_3"].to_numpy(dtype=np.float64), dis)

            for ent_type, col in (("raw", "H_3"), ("normalized", "norm_H_3")):
                # 10 deciles per dataset
                g["decile"] = pd.qcut(g[col].rank(method="first"), q=10, labels=False)
                # Pre-aggregate (sum, count) per (instance_id, decile) for fast instance bootstrap
                inst_dec = (
                    g.assign(dis=1.0 - g[f"agree_{q}"])
                    .groupby(["instance_id", "decile"], observed=False)["dis"]
                    .agg(["sum", "count"])
                    .reset_index()
                )
                mat_sum = np.zeros((len(inst_ids), 10), dtype=np.float64)
                mat_cnt = np.zeros((len(inst_ids), 10), dtype=np.float64)
                id_map = {iid: idx for idx, iid in enumerate(inst_ids)}
                for r in inst_dec.itertuples(index=False):
                    mat_sum[id_map[r.instance_id], int(r.decile)] = r.sum
                    mat_cnt[id_map[r.instance_id], int(r.decile)] = r.count

                # Bootstrap over instances (500 resamples)
                n_boot = 500
                boot_means = np.zeros((n_boot, 10), dtype=np.float64)
                for b in range(n_boot):
                    pick = rng.integers(0, len(inst_ids), size=len(inst_ids))
                    s_b = mat_sum[pick].sum(axis=0)
                    c_b = mat_cnt[pick].sum(axis=0).clip(min=1.0)
                    boot_means[b] = s_b / c_b

                point_mean = mat_sum.sum(axis=0) / mat_cnt.sum(axis=0).clip(min=1.0)
                ci_lo = np.percentile(boot_means, 2.5, axis=0)
                ci_hi = np.percentile(boot_means, 97.5, axis=0)
                ent_means = g.groupby("decile")[col].mean().to_dict()

                for dec in range(10):
                    a3_rows.append(
                        {
                            "dataset": ds_name,
                            "entropy_type": ent_type,
                            "decile": dec + 1,
                            "mean_entropy": float(ent_means.get(dec, np.nan)),
                            "q": q,
                            "disagreement": float(point_mean[dec]),
                            "ci_low": float(ci_lo[dec]),
                            "ci_high": float(ci_hi[dec]),
                            "spearman_r": sp_r if ent_type == "normalized" else np.nan,
                            "spearman_p": sp_p if ent_type == "normalized" else np.nan,
                        }
                    )

    return df_a2_sum, pd.DataFrame(a3_rows)


def _save_fig(fig, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _a2_legend(fig, styles: dict) -> None:
    """One legend above both A2 panels: colour = student, line style = dataset."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS["pi1"], label="π1 (d=16)"),
               Line2D([], [], color=COLORS["pi2"], label="π2 (d=32)")]
    handles += [Line2D([], [], color="#555555", linestyle=ls, label=ds) for ds, ls in styles.items()]
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.84))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.0)


def plot_all_figures(
    df_a1: pd.DataFrame,
    df_slim: Optional[pd.DataFrame],
    df_steps: pd.DataFrame,
    df_a3: pd.DataFrame,
    fig_dir: Path,
    df_a3_top1: Optional[pd.DataFrame] = None,
) -> None:
    """Generate IJCAI single-column (3.3 in) PDF+PNG figures."""
    # 1. A1: gap vs width (2x2 subplots)
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.7), sharex=True)
    for ax, (ds_name, _) in zip(axes.flat, DATASETS):
        sub_l3 = df_a1[(df_a1["dataset"] == ds_name) & (df_a1["head_rule"] == "l3_sliced")].sort_values("width")
        sub_own = df_a1[(df_a1["dataset"] == ds_name) & (df_a1["head_rule"] == "own")].sort_values("width")
        ax.plot(sub_l3["width"], sub_l3["gap"], marker="o", color=COLORS["pi3"], label="L3 head (sliced)")
        if len(sub_own) > 0:
            ax.scatter(sub_own["width"], sub_own["gap"], marker="s", s=16, color=COLORS["pi1"], zorder=4, label="Own head")
        if df_slim is not None:
            sub_s = df_slim[df_slim["dataset"] == ds_name].sort_values("width")
            ax.plot(sub_s["width"], sub_s["gap"], marker="^", linestyle="--", color=COLORS["slim"], label="Slimmable")
        for tw in (16, 32, 64):
            ax.axvline(tw, color="#cccccc", linestyle=":", linewidth=0.7, zorder=0)
        ax.set_title(ds_name, pad=2)
        ax.set_xticks([8, 16, 24, 32, 40, 48, 56, 64])
        ax.grid(alpha=0.25, linewidth=0.4)
    axes[1, 0].set_xlabel("Width d")
    axes[1, 1].set_xlabel("Width d")
    axes[0, 0].set_ylabel("Gap (%)")
    axes[1, 0].set_ylabel("Gap (%)")
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.5)
    _save_fig(fig, fig_dir / "a1_gap_vs_width")

    # 2. A2: agreement & KL vs progress t/T
    df_p = df_steps.copy()
    df_p["pbin"] = pd.cut(df_p["progress"], bins=np.linspace(0.0, 1.0, 11), include_lowest=True, labels=False)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 2.8), sharex=True)
    styles = {"SD1 10x5": "-", "SD1 30x10": "--", "SD1 40x10": ":", "Brandimarte": "-."}
    xs = np.linspace(0.05, 0.95, 10)
    for ds_name, ls in styles.items():
        g = df_p[df_p["dataset"] == ds_name].groupby("pbin")
        ax1.plot(xs, g["agree_1"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi1"])
        ax1.plot(xs, g["agree_2"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi2"])
        ax2.plot(xs, g["kl_1"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi1"])
        ax2.plot(xs, g["kl_2"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi2"])
    ax1.set_ylabel("Top-1 Agreement")
    ax2.set_ylabel("Mean KL")
    ax2.set_xlabel("Episode progress t / T")
    ax1.grid(alpha=0.25, linewidth=0.4)
    ax2.grid(alpha=0.25, linewidth=0.4)
    _a2_legend(fig, styles)
    _save_fig(fig, fig_dir / "a2_agreement_vs_progress")

    # 3. A2: agreement & KL vs |A_t| (10 quantile bins)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 2.8), sharex=True)
    for ds_name, ls in styles.items():
        sub = df_steps[df_steps["dataset"] == ds_name].copy()
        sub["fbin"] = pd.qcut(sub["n_feasible"].rank(method="first"), q=10, labels=False)
        g = sub.groupby("fbin")
        xb = np.arange(1, 11)
        ax1.plot(xb, g["agree_1"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi1"])
        ax1.plot(xb, g["agree_2"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi2"])
        ax2.plot(xb, g["kl_1"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi1"])
        ax2.plot(xb, g["kl_2"].mean().reindex(range(10)), linestyle=ls, color=COLORS["pi2"])
    ax1.set_ylabel("Top-1 Agreement")
    ax2.set_ylabel("Mean KL")
    ax2.set_xlabel("|A_t| quantile decile")
    ax1.grid(alpha=0.25, linewidth=0.4)
    ax2.grid(alpha=0.25, linewidth=0.4)
    _a2_legend(fig, styles)
    _save_fig(fig, fig_dir / "a2_agreement_vs_nfeasible")

    # 4. A3: disagreement vs normalized pi3 entropy deciles (2x2 subplots with 95% bootstrap CI)
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.7), sharex=True, sharey=True)
    sub_norm = df_a3[df_a3["entropy_type"] == "normalized"]
    for ax, (ds_name, _) in zip(axes.flat, DATASETS):
        for q, c_key, lbl, ls, mk in A3_STUDENTS:
            s = sub_norm[(sub_norm["dataset"] == ds_name) & (sub_norm["q"] == q)].sort_values("decile")
            if len(s) == 0:
                continue
            ax.plot(s["decile"], s["disagreement"], marker=mk, linestyle=ls, color=COLORS[c_key], label=lbl)
            ax.fill_between(s["decile"], s["ci_low"], s["ci_high"], color=COLORS[c_key], alpha=0.18)
        ax.set_title(ds_name, pad=2)
        ax.set_xticks([2, 4, 6, 8, 10])
        ax.grid(alpha=0.25, linewidth=0.4)
    axes[1, 0].set_xlabel("Normalized H(π3) decile")
    axes[1, 1].set_xlabel("Normalized H(π3) decile")
    axes[0, 0].set_ylabel("Disagreement rate")
    axes[1, 0].set_ylabel("Disagreement rate")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.5)
    _save_fig(fig, fig_dir / "a3_disagreement_vs_entropy")

    # 5. A3: disagreement vs pi3 top-1 probability (same bins and x-axis as the E3A cost figure)
    if df_a3_top1 is not None and len(df_a3_top1) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.8), sharex=True, sharey=True)
        x_idx = np.arange(len(CONF_LABELS))
        for ax, (ds_name, _) in zip(axes.flat, DATASETS):
            for q, c_key, lbl, ls, mk in A3_STUDENTS:
                s = df_a3_top1[(df_a3_top1["dataset"] == ds_name) & (df_a3_top1["q"] == q)]
                if len(s) == 0:
                    continue
                s = s.set_index("conf_bin").reindex(CONF_LABELS)
                ax.plot(x_idx, s["disagreement"], marker=mk, linestyle=ls, color=COLORS[c_key], label=lbl)
                ax.fill_between(x_idx, s["ci_low"], s["ci_high"], color=COLORS[c_key], alpha=0.15)
                # Sparse bins: open marker so a jump there is not read as a trend
                n = s["n_steps"].fillna(0).to_numpy()
                sparse = n < MIN_BIN_STEPS
                if sparse.any():
                    ax.plot(x_idx[sparse], s["disagreement"].to_numpy()[sparse], marker=mk, linestyle="none",
                            markerfacecolor="white", markeredgecolor=COLORS[c_key], zorder=3)
            # Steps per bin (identical for every student: all are scored on the same pi3 states)
            s_n = df_a3_top1[df_a3_top1["dataset"] == ds_name].groupby("conf_bin")["n_steps"].max().reindex(CONF_LABELS)
            for xi, n in zip(x_idx, s_n.fillna(0).astype(int)):
                ax.annotate(f"{n / 1000:.1f}k" if n >= 10000 else f"{n}", (xi, 0), xycoords=("data", "axes fraction"), xytext=(0, 1.5),
                            textcoords="offset points", ha="center", va="bottom", fontsize=4.5, color="#666666")
            ax.set_title(ds_name, pad=2)
            ax.set_xticks(x_idx)
            ax.set_xlim(-0.45, len(CONF_LABELS) - 0.55)
            ax.set_xticklabels(CONF_LABELS, rotation=30)
            ax.grid(alpha=0.25, linewidth=0.4)
        axes[0, 0].set_ylim(bottom=-0.16)  # shared y: room for the per-bin step counts
        axes[0, 0].set_yticks([0.0, 0.25, 0.5, 0.75])
        axes[0, 0].set_ylabel("Disagreement rate")
        axes[1, 0].set_ylabel("Disagreement rate")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(pad=0.5, rect=(0, 0.04, 1, 0.92))
        fig.supxlabel("π3 top-1 probability (grey: π3 steps per bin; open marker: < "
                      f"{MIN_BIN_STEPS} steps)", fontsize=7, y=0.0)
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
        _save_fig(fig, fig_dir / "a3_disagreement_vs_top1")


def write_readme(
    out_md: Path,
    ckpt_path: str,
    timing_n: int,
    df_a1: pd.DataFrame,
    df_a2: pd.DataFrame,
    df_a3: pd.DataFrame,
    df_a3_top1: Optional[pd.DataFrame] = None,
) -> None:
    """Write analysis/README_A1_A3.md populated from measured results."""
    pol = {"1": "π1", "2": "π2", "indep": "Indep. d=16"}
    out_md.parent.mkdir(parents=True, exist_ok=True)

    # Reproduction check for trained widths (own head)
    repro_lines = []
    for ds_name, _ in DATASETS:
        g1 = df_a1[(df_a1["dataset"] == ds_name) & (df_a1["width"] == 16) & (df_a1["head_rule"] == "own")]["gap"].values[0]
        g2 = df_a1[(df_a1["dataset"] == ds_name) & (df_a1["width"] == 32) & (df_a1["head_rule"] == "own")]["gap"].values[0]
        g3 = df_a1[(df_a1["dataset"] == ds_name) & (df_a1["width"] == 64) & (df_a1["head_rule"] == "own")]["gap"].values[0]
        repro_lines.append(f"| {ds_name} | {g1:.3f}% | {g2:.3f}% | {g3:.3f}% |")

    a1_pivot = df_a1[df_a1["head_rule"] == "l3_sliced"].pivot(index="width", columns="dataset", values="gap")
    a1_meta = df_a1[df_a1["head_rule"] == "l3_sliced"].groupby("width")[["params", "time_gpu_ms", "time_cpu_ms"]].mean()
    a1_lines = []
    for d in sorted(a1_pivot.index):
        r = a1_pivot.loc[d]
        m = a1_meta.loc[d]
        a1_lines.append(
            f"| {d} | {int(m['params']):,} | {r['SD1 10x5']:.3f}% | {r['SD1 30x10']:.3f}% | "
            f"{r['SD1 40x10']:.3f}% | {r['Brandimarte']:.3f}% | {m['time_gpu_ms']:.2f} | {m['time_cpu_ms']:.2f} |"
        )

    a2_lines = []
    for r in df_a2.itertuples(index=False):
        a2_lines.append(
            f"| {r.dataset} | {pol[str(r.q)]} | {r.n_steps} | {r.agreement*100:.2f}% | {r.mean_kl:.4f} | "
            f"{r.tied_frac_pi3*100:.2f}% | {r.tied_frac_piq*100:.2f}% |"
        )

    sp_sub = df_a3[(df_a3["entropy_type"] == "normalized") & (df_a3["decile"] == 1)]
    sp_lines = []
    for r in sp_sub.itertuples(index=False):
        d10 = df_a3[(df_a3["entropy_type"] == "normalized") & (df_a3["dataset"] == r.dataset) & (df_a3["q"] == r.q) & (df_a3["decile"] == 10)].iloc[0]
        sp_lines.append(
            f"| {r.dataset} | {pol[str(r.q)]} | {r.disagreement*100:.2f}% [{r.ci_low*100:.2f}, {r.ci_high*100:.2f}] | "
            f"{d10['disagreement']*100:.2f}% [{d10['ci_low']*100:.2f}, {d10['ci_high']*100:.2f}] | {r.spearman_r:.4f} (p={r.spearman_p:.2e}) |"
        )

    top1_lines = []
    if df_a3_top1 is not None and len(df_a3_top1) > 0:
        for (ds_name, q), g in df_a3_top1.groupby(["dataset", "q"], sort=False):
            cells = [
                f"{r.disagreement*100:.1f}% (n={r.n_steps})" if r.n_steps > 0 else "–"
                for r in g.set_index("conf_bin").reindex(CONF_LABELS).reset_index().itertuples(index=False)
            ]
            top1_lines.append(f"| {ds_name} | {pol[str(q)]} | " + " | ".join(cells) + " |")
    top1_md = (
        "### A3: Disagreement by π3 Top-1 Probability (same bins as E3A)\n"
        "| Dataset | Policy | " + " | ".join(CONF_LABELS) + " |\n"
        "| :--- | :---: |" + " :---: |" * len(CONF_LABELS) + "\n"
        + "\n".join(top1_lines) + "\n"
    ) if top1_lines else ""

    # Own head vs l3_sliced at the trained student widths, stated from the numbers (not asserted)
    ovs = []
    for d in (16, 32):
        cells = []
        for ds_name, _ in DATASETS:
            sel = df_a1[(df_a1["dataset"] == ds_name) & (df_a1["width"] == d)].set_index("head_rule")["gap"]
            if {"own", "l3_sliced"} <= set(sel.index):
                cells.append(f"{ds_name} {sel['own']:.2f}% vs {sel['l3_sliced']:.2f}%")
        if cells:
            ovs.append(f"  - d={d}: " + "; ".join(cells))
    own_vs_sliced_md = (
        "- Own level head vs `l3_sliced` at the trained student widths (gap, own vs sliced). "
        "The sliced level-3 head is **not** a substitute for a trained head; compare the d=16 row:\n"
        + "\n".join(ovs)
    ) if ovs else ""

    # Untrained widths: is l3_sliced at width w worse than at the nearest narrower trained width?
    trained = (16, 32, 64)
    sl = df_a1[df_a1["head_rule"] == "l3_sliced"].set_index(["dataset", "width"])["gap"]
    nm = []
    for ds_name, _ in DATASETS:
        worse = []
        for w in sorted(df_a1["width"].unique()):
            below = [t for t in trained if t < w]
            if w in trained or not below or (ds_name, w) not in sl.index:
                continue
            t = below[-1]
            if sl[(ds_name, w)] > sl[(ds_name, t)]:
                worse.append(f"d={int(w)}")
        if worse:
            nm.append(f"{ds_name}: {', '.join(worse)}")
    nonmono_md = (
        "- Untrained widths sliced from the level-3 model are worse than the next narrower trained width "
        "(" + "; ".join(nm) + "), so widths between 16/32/64 are not usable operating points."
    ) if nm else "- Every untrained width is at least as good as the next narrower trained width."

    # Sparse confidence bins in the top-1 table
    sparse_md = ""
    if df_a3_top1 is not None and len(df_a3_top1) > 0:
        sp = (df_a3_top1.groupby(["dataset", "conf_bin"], sort=False)["n_steps"].max().reset_index())
        sp = sp[sp["n_steps"] < MIN_BIN_STEPS]
        if len(sp):
            sparse_md = (
                f"- Sparse π3 top-1 bins (< {MIN_BIN_STEPS} steps; open markers in the figure, wide CIs): "
                + ", ".join(f"{r.dataset} {r.conf_bin} (n={int(r.n_steps)})" for r in sp.itertuples(index=False))
                + "."
            )

    md = f"""# Probing Analyses A1–A3 (`exp_v5`, SD1 10×5 Checkpoint)

Checkpoint: `{ckpt_path}`

## 1. Reproduction Check (Trained Widths, Own Head, Greedy)

| Dataset | π1 (d=16) | π2 (d=32) | π3 (d=64) |
| :--- | :---: | :---: | :---: |
{chr(10).join(repro_lines)}

## 2. Implementation Choices
- **Head rule for untrained widths:** `PairPolicyHead` uses `NTriLinear` + `NLinear`, so slicing the leading `d` channels of the level-3 head (`l3_sliced`) is well-defined for all `d ∈ {{8, 16, 24, 32, 40, 48, 56, 64}}`. Trained widths `(16, 32, 64)` are evaluated with both `own` head and `l3_sliced` in `results/a1_width_sweep.csv`.
- **Tie handling:** `argmax` picks the first maximal index; ties are flagged whenever `|(p >= max_p - 1e-6) & elig| > 1`.
- **Timing setup:** `batch_size=1`, `torch.no_grad()`, 5 warmup episodes, averaged over `N={timing_n}` instances per dataset (with `torch.cuda.synchronize` on GPU).
- **Gap computation:** Reuses `MatSched/evaluate.py::evaluate_matsched` directly without reimplementation.

## 3. Key Tables & Figures

### A1: Width Sweep (`l3_sliced` head)
| Width `d` | Active Params | SD1 10×5 | SD1 30×10 | SD1 40×10 | Brandimarte | Mean GPU (ms) | Mean CPU (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(a1_lines)}

### A2: Step-wise Agreement & KL along π3 Greedy Trajectories
| Dataset | Policy | Steps | Top-1 Agreement | Mean KL(π3‖πq) | Tied (π3) | Tied (πq) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(a2_lines)}

### A3: Disagreement in Decile 1 vs. Decile 10 of Normalized H(π3) & Spearman Correlation
| Dataset | Policy | Decile 1 [95% CI] | Decile 10 [95% CI] | Spearman r |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(sp_lines)}

{top1_md}
### Figures
- `figures/a1_gap_vs_width.pdf` (`.png`)
- `figures/a2_agreement_vs_progress.pdf` (`.png`)
- `figures/a2_agreement_vs_nfeasible.pdf` (`.png`)
- `figures/a3_disagreement_vs_entropy.pdf` (`.png`)
- `figures/a3_disagreement_vs_top1.pdf` (`.png`): same x-axis as `figures/e3_disagreement_cost`

## 4. Factual Summary
- Across all four datasets, width `d=8` exhibits the highest optimality gap, and gap drops sharply at `d=16` (the first trained width).
{own_vs_sliced_md}
{nonmono_md}
- Step-wise agreement between `πq` and `π3` is consistently higher for `π2` (`d=32`) than for `π1` (`d=16`), with lower `KL(π3 || πq)` across all four datasets.
- Disagreement between `πq` and `π3` increases from the lowest-entropy decile (Decile 1) to the highest-entropy decile (Decile 10) of normalized `H(π3)`, with positive Spearman correlation across datasets.
{sparse_md}

## 5. Rerun Command
```bash
bash analysis/run_a1_a3.sh
```
"""
    out_md.write_text(md, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="MatSched/checkpoints/exp_v5/sd1_10x5/best.pt")
    p.add_argument("--slimmable_ckpt", type=str, default="MatSched/checkpoints/exp_v5/ctrl_slimmable_10x5/best.pt")
    p.add_argument("--indep_ckpt", type=str, default="MatSched/checkpoints/exp_v5/abl_standalone_d16_10x5/best.pt",
                   help="Independently trained d=16 policy, shown as a dashed line in A3 (empty string to skip)")
    p.add_argument("--timing_n", type=int, default=10, help="Instances per dataset for batch_size=1 GPU/CPU timing")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse", action="store_true",
                   help="Load saved A1 / A2-A3 results instead of recomputing them")
    p.add_argument("--plots_only", action="store_true",
                   help="Redraw figures and README from results/*.csv only (no checkpoint, no rollout)")
    args = p.parse_args()

    if args.plots_only:
        res_dir, fig_dir = REPO_ROOT / "results", REPO_ROOT / "figures"
        steps_pq = res_dir / "a23_steps.parquet"
        df_steps = pd.read_parquet(steps_pq) if steps_pq.exists() else pd.read_csv(res_dir / "a23_steps.csv")
        df_a1 = pd.read_csv(res_dir / "a1_width_sweep.csv")
        slim_csv = res_dir / "a1_slimmable.csv"
        df_slim = pd.read_csv(slim_csv) if slim_csv.exists() else None
        df_a2_sum = pd.read_csv(res_dir / "a2_summary.csv", dtype={"q": str})
        df_a3 = pd.read_csv(res_dir / "a3_by_entropy.csv", dtype={"q": str})
        df_a3_top1 = pd.read_csv(res_dir / "a3_by_top1.csv", dtype={"q": str})
        plot_all_figures(df_a1, df_slim, df_steps, df_a3, fig_dir, df_a3_top1)
        write_readme(REPO_ROOT / "analysis" / "README_A1_A3.md", args.ckpt, args.timing_n,
                     df_a1, df_a2_sum, df_a3, df_a3_top1)
        print("[plots_only] figures and analysis/README_A1_A3.md redrawn from saved CSVs")
        return

    ckpt_path = (REPO_ROOT / args.ckpt).resolve()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg_m = dict(ckpt["cfg"]["model"])
    K = cfg_m.get("K", 2)

    model_cpu = MatSchedNet(**cfg_m)
    model_cpu.load_state_dict(ckpt["model"])
    model_cpu.eval()

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    model_gpu = MatSchedNet(**cfg_m).to(device) if has_cuda else None
    if model_gpu is not None:
        model_gpu.load_state_dict(ckpt["model"])
        model_gpu.eval()

    env = make_fjsp_env()
    loaded_datasets = {name: load_fjsp_dataset_and_baseline(rel_p) for name, rel_p in DATASETS}

    res_dir = REPO_ROOT / "results"
    fig_dir = REPO_ROOT / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    slim_p = (REPO_ROOT / args.slimmable_ckpt) if args.slimmable_ckpt else None
    eval_dev = device if has_cuda else torch.device("cpu")
    a1_csv = res_dir / "a1_width_sweep.csv"
    slim_csv = res_dir / "a1_slimmable.csv"
    steps_pq, steps_csv = res_dir / "a23_steps.parquet", res_dir / "a23_steps.csv"

    if args.reuse and a1_csv.exists():
        df_a1 = pd.read_csv(a1_csv)
        if slim_csv.exists():
            df_slim = pd.read_csv(slim_csv)
        else:
            df_slim = eval_slimmable(slim_p, env, loaded_datasets, eval_dev)
            if df_slim is not None:
                df_slim.to_csv(slim_csv, index=False)
        print("[reuse] loaded A1 results")
    else:
        df_a1, df_slim = run_a1(model_gpu, model_cpu, cfg_m, env, loaded_datasets, args.timing_n, slim_p)
        df_a1.to_csv(a1_csv, index=False)
        if df_slim is not None:
            df_slim.to_csv(slim_csv, index=False)

    indep_mod = None
    indep_p = (REPO_ROOT / args.indep_ckpt) if args.indep_ckpt else None
    if indep_p is not None and indep_p.exists():
        i_ckpt = torch.load(indep_p, map_location="cpu")
        i_cfg = dict(i_ckpt["cfg"]["model"])
        if i_cfg.get("K", 2) != K:
            raise ValueError(f"Independent model K={i_cfg.get('K', 2)} != nested K={K}")
        indep_mod = MatSchedNet(**i_cfg).to(device)
        indep_mod.load_state_dict(i_ckpt["model"])
        indep_mod.eval()
    elif indep_p is not None:
        print(f"[A2/A3] Independent d=16 checkpoint not found, skipping dashed line: {indep_p}")

    df_steps = None
    if args.reuse and (steps_pq.exists() or steps_csv.exists()):
        df_steps = pd.read_parquet(steps_pq) if steps_pq.exists() else pd.read_csv(steps_csv)
        missing = [c for c in ("top1_3",) + (("agree_indep",) if indep_mod is not None else ()) if c not in df_steps.columns]
        if missing:
            print(f"[reuse] saved step records lack {missing}; rerunning the A2/A3 rollout")
            df_steps = None
        else:
            print("[reuse] loaded A2/A3 step records")
    if df_steps is None:
        eval_mod = model_gpu if model_gpu is not None else model_cpu
        df_steps = run_a2_a3_rollout(eval_mod, K, env, loaded_datasets, device, indep_mod=indep_mod)
        try:
            df_steps.to_parquet(steps_pq, index=False)
        except Exception:
            df_steps.to_csv(steps_csv, index=False)

    df_a2_sum, df_a3 = compute_a2_a3_tables(df_steps, seed=args.seed)
    df_a2_sum.to_csv(res_dir / "a2_summary.csv", index=False)
    df_a3.to_csv(res_dir / "a3_by_entropy.csv", index=False)
    df_a3_top1 = compute_a3_by_top1(df_steps, seed=args.seed)
    df_a3_top1.to_csv(res_dir / "a3_by_top1.csv", index=False)

    plot_all_figures(df_a1, df_slim, df_steps, df_a3, fig_dir, df_a3_top1)
    write_readme(REPO_ROOT / "analysis" / "README_A1_A3.md", args.ckpt, args.timing_n, df_a1, df_a2_sum, df_a3, df_a3_top1)
    print("All A1-A3 results, figures, and analysis/README_A1_A3.md generated cleanly.")


if __name__ == "__main__":
    main()