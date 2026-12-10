"""Fixed-capacity evaluation for MatSched-Net on FJSP and JSSP benchmarks."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.distributions import Categorical

MATSCHED_DIR = Path(__file__).resolve().parent
if str(MATSCHED_DIR) not in sys.path:
    sys.path.insert(0, str(MATSCHED_DIR))

from adapter import build_inputs, to_env_action
from configs.matsched_fjsp import (
    load_fjsp_dataset_and_baseline,
    load_jssp_dataset_and_baseline,
    make_fjsp_env,
    make_jssp_env,
)
from model import MatSchedNet


@torch.no_grad()
def evaluate_matsched(
    model: MatSchedNet,
    env,
    dataset,
    baseline: Optional[np.ndarray],
    batch_size: int = 100,
    level: int = 3,
    sample_times: int = 1,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    """Evaluate MatSchedNet at a fixed nested capacity `level` in {1, 2, 3}."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model.eval()

    greedy = sample_times <= 1
    all_scores: List[np.ndarray] = []
    total_time = 0.0
    total_inst = 0

    for inst_num, j_arr, o_arr, d_arr, dep_arr, conn_arr in zip(*dataset):
        ep = 0
        while ep < inst_num:
            bs = min(batch_size, inst_num - ep)
            env.load_data(
                bs,
                j_arr[ep : ep + bs],
                o_arr[ep : ep + bs],
                d_arr[ep : ep + bs],
                dep_arr[ep : ep + bs],
                conn_arr[ep : ep + bs],
            )
            best_mk = np.full(bs, np.inf, dtype=np.float64)
            for _ in range(max(1, sample_times)):
                state = env.reset_state()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()

                done = False
                while not done:
                    inp = build_inputs(env, device=device)
                    logp, _ = model(inp, level=level)
                    probs = logp.exp()
                    act = probs.argmax(dim=-1) if greedy else Categorical(probs=probs).sample()

                    M = inp["elig"].shape[2]
                    env_act = to_env_action(act // M, act % M, inp["head_row"])
                    state, _, done = env.step(env_act)

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                total_time += time.perf_counter() - t0
                mk = state.finish_time.max(axis=1).max(axis=1)
                best_mk = np.minimum(best_mk, mk)

            all_scores.append(best_mk)
            total_inst += bs
            ep += bs

    scores = np.concatenate(all_scores, axis=0)
    gap = float(((scores / baseline - 1.0) * 100.0).mean()) if baseline is not None else None
    return {
        "makespan": float(scores.mean()),
        "gap": gap,
        "sec_per_inst": total_time / max(total_inst, 1),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--problem", choices=["fjsp", "jssp"], default="fjsp")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--level", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--sample_times", type=int, default=1, help="1 = greedy decoding; >1 = best-of-N sampling")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_jssp_env() if args.problem == "jssp" else make_fjsp_env()

    model_cfg = dict(ckpt["cfg"]["model"])
    # Backward-compatible filtering if evaluating an older checkpoint
    model_cfg.pop("K", None)
    model_cfg.pop("use_mid_out", None)
    model_cfg.pop("use_pair_ffn", None)
    model_cfg.pop("use_out_ffn", None)

    model = MatSchedNet(**model_cfg).to(device)
    model.load_state_dict(ckpt["model"])

    mode_tag = "Greedy" if args.sample_times <= 1 else f"S{args.sample_times}"
    for dpath in args.datasets:
        ds, bl = load_jssp_dataset_and_baseline(dpath) if args.problem == "jssp" else load_fjsp_dataset_and_baseline(dpath)
        res = evaluate_matsched(
            model=model,
            env=env,
            dataset=ds,
            baseline=bl,
            batch_size=args.batch_size,
            level=args.level,
            sample_times=args.sample_times,
            device=device,
        )
        gap_s = f"{res['gap']:.3f}%" if res["gap"] is not None else "N/A"
        print(
            f"{dpath} [L{args.level}|{mode_tag}] | mk={res['makespan']:.3f} | "
            f"gap={gap_s} | ms/inst={res['sec_per_inst']*1000:.3f}"
        )
