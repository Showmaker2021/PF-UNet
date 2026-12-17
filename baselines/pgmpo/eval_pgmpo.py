"""Evaluate PGMPO (DAN backbone) checkpoints on SD1, SD2, and BenchData in Sampling-100 or Greedy mode."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

PGMPO_DIR = Path(__file__).resolve().parent
REPO_ROOT = PGMPO_DIR.parents[1]
if str(PGMPO_DIR) not in sys.path:
    sys.path.insert(0, str(PGMPO_DIR))

from common_utils import greedy_select_action, sample_action, setup_seed
from data_utils import load_data_from_files
from fjsp_env_various_op_nums import FJSPEnvForVariousOpNums
from model.main_model import DANIEL as Model
from params import configs


def load_baseline(data_dir: Path) -> Optional[np.ndarray]:
    s = str(data_dir).replace("\\", "/")
    if "/BenchData/" in s:
        bname = data_dir.name
        csv_path = REPO_ROOT / "data" / "FJSP" / "TNNLS" / "BenchData" / "BenchDataSolution.csv"
        if not csv_path.exists():
            return None
        bench_map = {
            "Brandimarte": "Brandimarte",
            "Hurink_edata": "Hurink_edata",
            "Hurink_rdata": "Hurink_rdata",
            "Hurink_vdata": "Hurink_vdata",
        }
        target = bench_map.get(bname)
        if target is None:
            return None
        vals = []
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["benchname"] == target:
                    vals.append(float(row["ub"]))
        return np.array(vals, dtype=np.float64) if vals else None
    else:
        source = data_dir.parent.name
        dname = data_dir.name
        or_path = REPO_ROOT / "data" / "FJSP" / "TNNLS" / "or_solution" / source / f"solution_{dname}.npy"
        if or_path.exists():
            return np.load(or_path)[:, 0].astype(np.float64)
        return None


@torch.no_grad()
def eval_dataset(
    model: Model,
    data_dir: Path,
    bit_vectors: torch.Tensor,
    eval_mode: str,
    sample_times: int,
    greedy_bit_idx: int,
    seed: int,
    device: torch.device,
) -> dict:
    setup_seed(seed)
    job_lengths, op_pts = load_data_from_files(str(data_dir))
    baseline = load_baseline(data_dir)
    model.eval()

    num_bits = bit_vectors.size(0)
    if eval_mode == "sampling":
        if sample_times <= num_bits:
            idx = torch.randperm(num_bits, device=device)[:sample_times]
        else:
            idx = torch.randint(num_bits, (sample_times,), device=device)
        z_eval = bit_vectors[idx]
        rep = sample_times
    else:
        z_eval = bit_vectors[greedy_bit_idx : greedy_bit_idx + 1]
        rep = 1

    scores: List[float] = []
    total_time = 0.0

    for j_len, op_pt in zip(job_lengths, op_pts):
        n_j = j_len.shape[0]
        n_m = op_pt.shape[1]
        env = FJSPEnvForVariousOpNums(n_j, n_m)
        j_rep = [j_len for _ in range(rep)]
        op_rep = [op_pt for _ in range(rep)]
        state = env.set_initial_data(j_rep, op_rep)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        while True:
            pi = model(
                fea_j=state.fea_j_tensor,
                op_mask=state.op_mask_tensor,
                candidate=state.candidate_tensor,
                fea_m=state.fea_m_tensor,
                mch_mask=state.mch_mask_tensor,
                comp_idx=state.comp_idx_tensor,
                dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                fea_pairs=state.fea_pairs_tensor,
                bit_vector=z_eval,
            )
            if eval_mode == "greedy":
                action_envs, _ = greedy_select_action(pi)
            else:
                action_envs, _ = sample_action(pi)
            state, _, done = env.step(actions=action_envs.cpu().numpy())
            if done.all():
                break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        total_time += time.perf_counter() - t0
        scores.append(float(np.min(env.current_makespan)))

    scores_arr = np.array(scores, dtype=np.float64)
    gap = float(np.mean((scores_arr / baseline - 1.0) * 100.0)) if baseline is not None else None
    return {
        "dataset": str(data_dir),
        "makespan": float(scores_arr.mean()),
        "gap": gap,
        "ms_per_inst": (total_time / max(len(scores), 1)) * 1000.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--eval_mode", choices=["sampling", "greedy"], default="sampling")
    p.add_argument("--sample_times", type=int, default=100)
    p.add_argument("--bit_dim", type=int, default=7)
    p.add_argument("--greedy_bit_idx", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_default_tensor_type("torch.cuda.FloatTensor")
    else:
        torch.set_default_tensor_type("torch.FloatTensor")

    configs.bit_dim = args.bit_dim
    model = Model(configs).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    bit_seed = torch.arange(2 ** args.bit_dim, device=device)
    bit_vectors = ((bit_seed.unsqueeze(1) >> torch.arange(args.bit_dim - 1, -1, -1, device=device)) & 1).float()

    tag = f"S{args.sample_times}" if args.eval_mode == "sampling" else f"Greedy(z{args.greedy_bit_idx})"
    for d in args.datasets:
        dpath = Path(d) if Path(d).is_absolute() else (REPO_ROOT / d)
        r = eval_dataset(model, dpath, bit_vectors, args.eval_mode, args.sample_times, args.greedy_bit_idx, args.seed, device)
        gap_s = f"{r['gap']:.3f}%" if r["gap"] is not None else "N/A"
        print(f"{d} [PGMPO|{tag}] | mk={r['makespan']:.3f} | gap={gap_s} | ms/inst={r['ms_per_inst']:.2f}")


if __name__ == "__main__":
    main()
