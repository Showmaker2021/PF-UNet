"""Evaluate MatSched-Net at a fixed capacity level, or the ReSched baseline, on FJSP/JSSP/FFSP test sets.

A level q in {1, 2, 3} (width dmax/4, dmax/2, dmax) is chosen before an episode and used for every
decision of that episode. Decoding is greedy, or best-of-N sampling with ``--sample_times N``.

    python MatSched/evaluate.py --ckpt MatSched/checkpoints/exp_v5/sd1_10x5/best.pt \
        --level 1 --datasets data/FJSP/TNNLS/SD1/10x5 data/FJSP/TNNLS/BenchData/Brandimarte

``evaluate_matsched`` is also the library entry point used by training and the analysis scripts.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

MATSCHED_DIR = Path(__file__).resolve().parent
if str(MATSCHED_DIR) not in sys.path:
    sys.path.insert(0, str(MATSCHED_DIR))

from adapter import build_inputs, to_env_action
from configs.matsched_fjsp import (
    REPO_ROOT,
    ensure_resched_on_path,
    load_fjsp_dataset_and_baseline,
    load_jssp_dataset_and_baseline,
    load_ffsp_dataset_and_baseline,
    make_fjsp_env,
    make_jssp_env,
    make_ffsp_env,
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
    greedy: bool = True,
    sample_times: int = 1,
    K: int = 2,
    device: Optional[torch.device | str] = None,
    measure_flops: bool = False,
    width_override: Optional[int] = None,
    head_level: Optional[int] = None,
) -> Dict[str, object]:
    """Roll out `model` at a fixed capacity `level` on every instance of `dataset`.

    Args:
        dataset, baseline: as returned by the ``load_*_dataset_and_baseline`` helpers.
        greedy / sample_times: greedy decoding, or best-of-`sample_times` sampling when > 1.
        width_override / head_level: probing only (analysis A1): run the encoder at an arbitrary
            prefix width and pick which level's policy head scores the actions.

    Returns:
        dict with mean ``makespan``, mean ``gap`` (% over `baseline`, None without one),
        ``sec_per_inst``, ``level_frac`` and, if `measure_flops`, ``flops_per_inst``.
    """
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model.eval()
    use_greedy = greedy and (sample_times <= 1)

    all_scores: List[np.ndarray] = []
    level_counts = torch.zeros(4, dtype=torch.long)  # indices 1,2,3
    total_time = 0.0
    total_inst = 0
    total_flops = 0

    for inst_num, j_arr, o_arr, d_arr, dep_arr, conn_arr in zip(*dataset):
        if sample_times > 1:
            j_run = np.repeat(j_arr, sample_times, axis=0)
            o_run = np.repeat(o_arr, sample_times, axis=0)
            d_run = np.repeat(d_arr, sample_times, axis=0)
            dep_run = np.repeat(dep_arr, sample_times, axis=0)
            conn_run = np.repeat(conn_arr, sample_times, axis=0)
            run_num = inst_num * sample_times
        else:
            j_run, o_run, d_run, dep_run, conn_run = j_arr, o_arr, d_arr, dep_arr, conn_arr
            run_num = inst_num

        group_scores: List[np.ndarray] = []
        ep = 0
        while ep < run_num:
            bs = min(batch_size, run_num - ep)
            env.load_data(
                bs,
                j_run[ep : ep + bs],
                o_run[ep : ep + bs],
                d_run[ep : ep + bs],
                dep_run[ep : ep + bs],
                conn_run[ep : ep + bs],
            )
            env.reset_state()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            flop_ctx = None
            if measure_flops and total_inst == 0:
                from torch.utils.flop_counter import FlopCounterMode
                flop_ctx = FlopCounterMode(display=False)
                flop_ctx.__enter__()

            done = False
            while not done:
                inp = build_inputs(env, K=K, device=device)
                logp, _ = model(inp, level=level, width_override=width_override, head_level=head_level)
                p = logp.exp()
                pick = p.argmax(dim=-1) if use_greedy else torch.distributions.Categorical(probs=p).sample()
                M = inp["elig"].shape[2]
                action = to_env_action(pick // M, pick % M, inp["head_row"])
                level_counts[level] += bs

                state, _, done = env.step(action)

            if flop_ctx is not None:
                flop_ctx.__exit__(None, None, None)
                total_flops = flop_ctx.get_total_flops() // bs

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_time += time.perf_counter() - t0
            group_scores.append(state.finish_time.max(axis=1).max(axis=1))
            ep += bs

        total_inst += inst_num
        grp = np.concatenate(group_scores, axis=0)
        if sample_times > 1:
            grp = grp.reshape(inst_num, sample_times).min(axis=1)
        all_scores.append(grp)

    scores = np.concatenate(all_scores, axis=0)
    gap = float(np.mean((scores / baseline - 1.0) * 100.0)) if baseline is not None else None
    tot_steps = int(level_counts[1:].sum().item())
    lv_frac = {lv: (float(level_counts[lv].item()) / tot_steps if tot_steps else 0.0) for lv in (1, 2, 3)}
    return {
        "makespan": float(scores.mean()),
        "gap": gap,
        "sec_per_inst": total_time / max(total_inst, 1),
        "level_frac": lv_frac,
        "flops_per_inst": total_flops if measure_flops else None,
    }


@torch.no_grad()
def evaluate_resched_baseline(
    ckpt_path: str,
    dataset_paths: List[str],
    batch_size: int = 200,
    device: Optional[torch.device | str] = None,
    measure_flops: bool = False,
) -> List[Dict[str, object]]:
    """Evaluate a ReSched PPO checkpoint (greedy) with the same environment, data and timing as MatSched-Net."""
    ensure_resched_on_path()
    from SchedulingEnvironment import FJSPEnv
    from SchedulingModel import Model as ReSchedModel, build_model_input

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    model_params = {
        "action_space": 2,
        "embedding_dim": 128,
        "block_num": 2,
        "head_num": 8,
        "qkv_dim": 16,
        "ff_hidden_dim": 512,
    }
    model = ReSchedModel(**model_params).to(device)
    ckpt = torch.load(REPO_ROOT / ckpt_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    model.set_decode_type("greedy")

    env = FJSPEnv()
    results = []
    for dpath in dataset_paths:
        dataset, baseline = load_fjsp_dataset_and_baseline(dpath)
        all_scores = []
        total_time = 0.0
        total_inst = 0
        flops_per_inst = None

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
                state = env.reset_state()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()

                flop_ctx = None
                if measure_flops and flops_per_inst is None:
                    from torch.utils.flop_counter import FlopCounterMode
                    flop_ctx = FlopCounterMode(display=False)
                    flop_ctx.__enter__()

                done = False
                while not done:
                    m_in, _ = build_model_input(state, env)
                    m_in = [t.to(device) if isinstance(t, torch.Tensor) else t for t in m_in]
                    action, _, _, _ = model(m_in)
                    state, _, done = env.step(action)

                if flop_ctx is not None:
                    flop_ctx.__exit__(None, None, None)
                    flops_per_inst = flop_ctx.get_total_flops() // bs

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                total_time += time.perf_counter() - t0
                total_inst += bs
                all_scores.append(state.finish_time.max(axis=1).max(axis=1))
                ep += bs

        scores = np.concatenate(all_scores, axis=0)
        gap = float(np.mean((scores / baseline - 1.0) * 100.0)) if baseline is not None else None
        results.append(
            {
                "dataset": dpath,
                "makespan": float(scores.mean()),
                "gap": gap,
                "sec_per_inst": total_time / max(total_inst, 1),
                "flops_per_inst": flops_per_inst,
            }
        )
    return results


def _load_matsched(ckpt_path: str, device: torch.device) -> Tuple[MatSchedNet, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg_m = dict(ckpt["cfg"]["model"])
    model = MatSchedNet(**cfg_m).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg_m


def main() -> None:
    p = argparse.ArgumentParser(
        description="Evaluate MatSched-Net at a fixed level (default) or the ReSched baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["matsched", "resched", "resched_m0"], default="matsched",
                   help="resched_m0 is an alias of resched")
    p.add_argument("--problem", choices=["fjsp", "jssp", "ffsp"], default="fjsp")
    p.add_argument("--ckpt", type=str, default=None,
                   help="MatSched-Net best.pt; for --mode resched defaults to ckpt/PPO/SD1-10x05.pth")
    p.add_argument("--datasets", nargs="+", default=["data/FJSP/TNNLS/SD1/10x5"])
    p.add_argument("--level", type=int, choices=[1, 2, 3], default=3, help="Capacity level q (width dmax/4, dmax/2, dmax)")
    p.add_argument("--sample_times", type=int, default=1, help="1 = greedy; N > 1 = best of N samples")
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--flops", action="store_true", help="Also count FLOPs per instance")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    if args.mode in ("resched", "resched_m0"):
        if args.problem != "fjsp":
            p.error("--mode resched only supports --problem fjsp")
        ckpt = args.ckpt or "ckpt/PPO/SD1-10x05.pth"
        rows = evaluate_resched_baseline(ckpt, args.datasets, batch_size=args.batch_size, device=device, measure_flops=args.flops)
        for r in rows:
            gap_s = f"{r['gap']:.3f}%" if r["gap"] is not None else "N/A"
            fl_s = f"{r['flops_per_inst']/1e6:.2f}M" if r["flops_per_inst"] is not None else "N/A"
            print(f"{r['dataset']} | mk={r['makespan']:.3f} | gap={gap_s} | ms/inst={r['sec_per_inst']*1000:.3f} | FLOPs/inst={fl_s}")
        return

    if args.ckpt is None:
        p.error("--ckpt is required for --mode matsched")
    model, cfg_m = _load_matsched(args.ckpt, device)
    K = int(cfg_m.get("K", 2))
    env = {"jssp": make_jssp_env, "ffsp": make_ffsp_env}.get(args.problem, make_fjsp_env)()

    for dpath in args.datasets:
        if args.problem == "jssp":
            ds, bl = load_jssp_dataset_and_baseline(dpath)
        elif args.problem == "ffsp":
            ds, bl = load_ffsp_dataset_and_baseline(dpath, instance_num=1000)
        else:
            ds, bl = load_fjsp_dataset_and_baseline(dpath)
        r = evaluate_matsched(
            model, env, ds, bl,
            batch_size=args.batch_size, level=args.level, sample_times=args.sample_times,
            K=K, device=device, measure_flops=args.flops,
        )
        gap_s = f"{r['gap']:.3f}%" if r["gap"] is not None else "N/A"
        tag = f"S{args.sample_times}" if args.sample_times > 1 else "Greedy"
        print(f"{dpath} [L{args.level}|{tag}] | mk={r['makespan']:.3f} | gap={gap_s} | ms/inst={r['sec_per_inst']*1000:.3f}")


if __name__ == "__main__":
    main()
