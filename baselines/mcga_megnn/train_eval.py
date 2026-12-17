"""Unified equal-budget PPO trainer and evaluator for MCGA-PPO and ME-GNN on FJSP."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

CUR_DIR = Path(__file__).resolve().parent
REPO_ROOT = CUR_DIR.parents[1]
MATSCHED_DIR = REPO_ROOT / "MatSched"
for p_str in (str(CUR_DIR), str(MATSCHED_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

from configs.matsched_fjsp import load_fjsp_dataset_and_baseline, make_fjsp_env
from graph_adapter import (
    build_graph_inputs,
    collate_graph_inputs,
    flat_to_env_action,
    move_graph_to,
    select_graph_rows,
)
from mcga_model import MCGAPPOModel
from megnn_model import MEGNNPPOModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(arch: str, cfg: dict) -> nn.Module:
    if arch == "mcga":
        return MCGAPPOModel(
            gnn_dim=cfg.get("gnn_dim", 64),
            mcga_dim=cfg.get("mcga_dim", 32),
            num_layers=cfg.get("num_layers", 2),
            num_channels=cfg.get("mcga_k", 120),
            num_codewords=cfg.get("mcga_codewords", 4),
            actor_hidden=cfg.get("actor_hidden", 64),
        )
    if arch == "megnn":
        return MEGNNPPOModel(
            gnn_dim=cfg.get("gnn_dim", 64),
            num_gnn_layers=cfg.get("num_layers", 2),
            num_experts=cfg.get("num_experts", 2),
            expert_depth=cfg.get("expert_depth", 2),
            actor_hidden=cfg.get("actor_hidden", 64),
        )
    raise ValueError(f"Unknown architecture: {arch}")


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, gamma: float = 1.0, lam: float = 0.98) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T = rewards.shape
    next_vals = torch.cat([values[:, 1:], torch.zeros((B, 1), dtype=values.dtype)], dim=1)
    deltas = rewards + gamma * next_vals - values
    adv = torch.zeros_like(rewards)
    gae = torch.zeros((B,), dtype=rewards.dtype)
    for t in reversed(range(T)):
        gae = deltas[:, t] + gamma * lam * gae
        adv[:, t] = gae
    return adv, adv + values


@torch.no_grad()
def rollout_graph_episodes(
    model: nn.Module,
    env,
    num_episodes: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool = True,
    gamma: float = 1.0,
    lam: float = 0.98,
) -> Tuple[List[Dict[str, object]], np.ndarray]:
    """Collect `num_episodes` trajectories; returns list of per-step transition chunks (kept unpadded until minibatch)."""
    model.eval()
    amp_on = use_bf16 and device.type == "cuda"

    chunks: List[Dict[str, object]] = []
    makespans_all: List[np.ndarray] = []

    done_eps = 0
    while done_eps < num_episodes:
        bs = min(batch_size, num_episodes - done_eps)
        env.generate_data(bs)
        state = env.reset_state()

        step_inps: List[Dict[str, torch.Tensor]] = []
        step_acts: List[torch.Tensor] = []
        step_logps: List[torch.Tensor] = []
        step_vals: List[torch.Tensor] = []
        step_rews: List[torch.Tensor] = []

        done = False
        while not done:
            inp_gpu = build_graph_inputs(env, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                logp, val = model(inp_gpu, compute_value=True)
            probs = logp.float().exp()
            act = Categorical(probs=probs).sample()
            act_lp = logp.float().gather(1, act.unsqueeze(1)).squeeze(1)

            M = inp_gpu["action_mask"].shape[2]
            state, rew, done = env.step(flat_to_env_action(act, M))
            sc_np = inp_gpu["scaler"].detach().cpu().numpy()
            rew_scaled = torch.as_tensor(rew / sc_np, dtype=torch.float32)

            step_inps.append(move_graph_to(inp_gpu, "cpu"))
            step_acts.append(act.detach().cpu())
            step_logps.append(act_lp.detach().cpu())
            step_vals.append(val.detach().float().cpu())
            step_rews.append(rew_scaled)

        makespans_all.append(state.finish_time.max(axis=1).max(axis=1))
        rew_bt = torch.stack(step_rews, dim=1)
        val_bt = torch.stack(step_vals, dim=1)
        adv_bt, ret_bt = compute_gae(rew_bt, val_bt, gamma=gamma, lam=lam)

        for t_idx in range(len(step_inps)):
            chunks.append(
                {
                    "inp": step_inps[t_idx],
                    "action": step_acts[t_idx],
                    "old_logp": step_logps[t_idx],
                    "old_val": val_bt[:, t_idx],
                    "adv": adv_bt[:, t_idx],
                    "ret": ret_bt[:, t_idx],
                }
            )
        done_eps += bs

    # Normalize advantages across the whole iteration buffer
    all_adv = torch.cat([c["adv"] for c in chunks], dim=0)
    adv_mean = all_adv.mean()
    adv_std = all_adv.std() + 1e-8
    for c in chunks:
        c["adv"] = (c["adv"] - adv_mean) / adv_std

    return chunks, np.concatenate(makespans_all, axis=0)


def iter_graph_minibatches(
    chunks: List[Dict[str, object]],
    minibatch_size: int,
    device: torch.device,
) -> Iterator[Dict[str, object]]:
    """Group chunks of similar N_rem into minibatches to avoid excessive padding waste."""
    order = list(range(len(chunks)))
    random.shuffle(order)
    # Sort within coarse buckets of 16 chunks by N_rem so padding is minimal while keeping stochasticity
    bucket = 16
    for b_start in range(0, len(order), bucket):
        sub = order[b_start : b_start + bucket]
        sub.sort(key=lambda idx: int(chunks[idx]["inp"]["op_feat"].shape[1]))
        order[b_start : b_start + bucket] = sub

    cur_inps, cur_act, cur_lp, cur_val, cur_adv, cur_ret = [], [], [], [], [], []
    cur_cnt = 0

    def _flush():
        inp_mb = collate_graph_inputs(cur_inps, device=device)
        act_mb = torch.cat(cur_act, dim=0).to(device)
        lp_mb = torch.cat(cur_lp, dim=0).to(device)
        val_mb = torch.cat(cur_val, dim=0).to(device)
        adv_mb = torch.cat(cur_adv, dim=0).to(device)
        ret_mb = torch.cat(cur_ret, dim=0).to(device)
        perm = torch.randperm(act_mb.shape[0], device=device)
        return {
            "inp": select_graph_rows(inp_mb, perm),
            "action": act_mb[perm],
            "old_logp": lp_mb[perm],
            "old_val": val_mb[perm],
            "adv": adv_mb[perm],
            "ret": ret_mb[perm],
        }

    for idx in order:
        c = chunks[idx]
        bs = int(c["action"].shape[0])
        if cur_cnt > 0 and cur_cnt + bs > minibatch_size:
            yield _flush()
            cur_inps, cur_act, cur_lp, cur_val, cur_adv, cur_ret = [], [], [], [], [], []
            cur_cnt = 0
        cur_inps.append(c["inp"])
        cur_act.append(c["action"])
        cur_lp.append(c["old_logp"])
        cur_val.append(c["old_val"])
        cur_adv.append(c["adv"])
        cur_ret.append(c["ret"])
        cur_cnt += bs

    if cur_cnt > 0:
        yield _flush()


def ppo_loss_step(model: nn.Module, mb: Dict[str, object], clip_range: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01):
    inp = mb["inp"]
    elig_flat = inp["action_mask"].flatten(1)
    logp, val = model(inp, compute_value=True)
    lp_f = logp.float()
    val_f = val.float()

    new_lp = lp_f.gather(1, mb["action"].unsqueeze(1)).squeeze(1)
    ratio = torch.exp((new_lp - mb["old_logp"]).clamp(-20.0, 20.0))
    adv = mb["adv"]
    pg_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * adv).mean()

    v_old = mb["old_val"]
    v_clip = v_old + (val_f - v_old).clamp(-clip_range, clip_range)
    vf_loss = torch.max((val_f - mb["ret"]).pow(2), (v_clip - mb["ret"]).pow(2)).mean()

    p = torch.where(elig_flat, lp_f.exp(), torch.zeros_like(lp_f))
    safe_lp = torch.where(elig_flat, lp_f, torch.zeros_like(lp_f))
    ent = -(p * safe_lp).sum(dim=-1).mean()

    loss = pg_loss + vf_coef * vf_loss - ent_coef * ent
    return loss, float(pg_loss.item()), float(vf_loss.item()), float(ent.item())


@torch.no_grad()
def evaluate_journal_model(
    model: nn.Module,
    env,
    dataset,
    baseline: Optional[np.ndarray],
    batch_size: int = 100,
    sample_times: int = 1,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    greedy = sample_times <= 1

    all_scores: List[np.ndarray] = []
    total_time = 0.0
    total_inst = 0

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
            state = env.reset_state()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            done = False
            while not done:
                inp = build_graph_inputs(env, device=device)
                logp, _ = model(inp, compute_value=False)
                probs = logp.float().exp()
                act = probs.argmax(dim=-1) if greedy else Categorical(probs=probs).sample()
                M = inp["action_mask"].shape[2]
                state, _, done = env.step(flat_to_env_action(act, M))

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            total_time += time.perf_counter() - t0
            group_scores.append(state.finish_time.max(axis=1).max(axis=1))
            ep += bs

        raw = np.concatenate(group_scores, axis=0)
        if sample_times > 1:
            raw = raw.reshape(inst_num, sample_times).min(axis=1)
        all_scores.append(raw)
        total_inst += inst_num

    scores = np.concatenate(all_scores, axis=0)
    gap = float(((scores / baseline - 1.0) * 100.0).mean()) if baseline is not None else None
    return {
        "makespan": float(scores.mean()),
        "gap": gap,
        "sec_per_inst": total_time / max(total_inst, 1),
    }


def run_train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    is_sd1 = args.dataset.upper() == "SD1"
    max_pt = 20 if is_sd1 else 99

    env = make_fjsp_env(num_jobs=args.num_jobs, num_machines=args.num_machines, sd1=is_sd1, max_processing_time=max_pt)
    env_val = make_fjsp_env(num_jobs=args.num_jobs, num_machines=args.num_machines, sd1=is_sd1, max_processing_time=max_pt)

    val_path = args.val_path
    if val_path is None:
        val_path = (
            f"data/FJSP/TNNLS/data_train_vali/SD1/{args.num_jobs}x{args.num_machines}"
            if is_sd1
            else f"data/FJSP/TNNLS/data_train_vali/SD2/{args.num_jobs}x{args.num_machines}+mix"
        )
    val_data, val_ref = load_fjsp_dataset_and_baseline(val_path)

    model_cfg = {
        "arch": args.arch,
        "gnn_dim": args.gnn_dim,
        "mcga_dim": args.mcga_dim,
        "num_layers": args.num_layers,
        "mcga_k": args.mcga_k,
        "mcga_codewords": args.mcga_codewords,
        "num_experts": args.num_experts,
        "expert_depth": args.expert_depth,
        "actor_hidden": args.actor_hidden,
    }
    model = build_model(args.arch, model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.iters, 1), eta_min=args.lr_min)
    amp_on = (not args.no_bf16) and device.type == "cuda"

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")

    print(
        f"Training {args.arch.upper()} ({n_params:,} params) on {device} | "
        f"dataset={args.dataset}({args.num_jobs}x{args.num_machines}, pt<={max_pt}) | "
        f"val={val_path} | iters={args.iters}, ep={args.episodes_per_iter}, bs={args.batch_size}, lr={args.lr}->{args.lr_min}"
    )

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        chunks, mk = rollout_graph_episodes(
            model=model,
            env=env,
            num_episodes=args.episodes_per_iter,
            batch_size=args.batch_size,
            device=device,
            use_bf16=not args.no_bf16,
        )

        model.train()
        pg_s, vf_s, ent_s, n_mb = 0.0, 0.0, 0.0, 0
        for _ in range(args.k_epochs):
            for mb in iter_graph_minibatches(chunks, args.minibatch_size, device=device):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    loss, pg_v, vf_v, ent_v = ppo_loss_step(model, mb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                pg_s += pg_v
                vf_s += vf_v
                ent_s += ent_v
                n_mb += 1

        sched.step()
        dt = time.perf_counter() - t0
        if it % args.log_every == 0 or it == 1:
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            cur_lr = opt.param_groups[0]["lr"]
            d_n = max(n_mb, 1)
            print(
                f"Iter {it:4d}/{args.iters} | mk={mk.mean():.2f} | lr={cur_lr:.2e} | "
                f"pg={pg_s/d_n:.4f} vf={vf_s/d_n:.4f} ent={ent_s/d_n:.3f} | dt={dt:.2f}s peak={peak_mb:.0f}MB"
            )

        if it % args.val_every == 0 or it == args.iters:
            res = evaluate_journal_model(model, env_val, val_data, val_ref, batch_size=args.val_batch_size, sample_times=1, device=device)
            gap_s = f"{res['gap']:.2f}%" if res["gap"] is not None else "N/A"
            print(f"  [VAL @ iter {it}] avg_mk={res['makespan']:.3f} | gap={gap_s} | time/inst={res['sec_per_inst']*1000:.2f}ms")
            score = res["gap"] if res["gap"] is not None else res["makespan"]
            if score < best_score:
                best_score = score
                torch.save({"model": model.state_dict(), "cfg": model_cfg, "iter": it}, save_dir / "best.pt")

    torch.save({"model": model.state_dict(), "cfg": model_cfg, "iter": args.iters}, save_dir / "last.pt")

    if args.eval_datasets:
        best_ckpt = torch.load(save_dir / "best.pt", map_location=device)
        model.load_state_dict(best_ckpt["model"])
        print(f">>> [{args.arch.upper()} {args.dataset} {args.num_jobs}x{args.num_machines} | best_iter={best_ckpt['iter']}] Greedy Eval...")
        for dpath in args.eval_datasets:
            ds, bl = load_fjsp_dataset_and_baseline(dpath)
            r = evaluate_journal_model(model, env_val, ds, bl, batch_size=args.val_batch_size, sample_times=1, device=device)
            gap_s = f"{r['gap']:.3f}%" if r["gap"] is not None else "N/A"
            print(f"{dpath} [{args.arch.upper()}|Greedy] | mk={r['makespan']:.3f} | gap={gap_s} | ms/inst={r['sec_per_inst']*1000:.3f}")


def run_eval_only(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt["cfg"]
    arch = cfg["arch"]
    model = build_model(arch, cfg).to(device)
    model.load_state_dict(ckpt["model"])
    env = make_fjsp_env()
    tag = "Greedy" if args.sample_times <= 1 else f"S{args.sample_times}"
    for dpath in args.eval_datasets:
        ds, bl = load_fjsp_dataset_and_baseline(dpath)
        r = evaluate_journal_model(model, env, ds, bl, batch_size=args.val_batch_size, sample_times=args.sample_times, device=device)
        gap_s = f"{r['gap']:.3f}%" if r["gap"] is not None else "N/A"
        print(f"{dpath} [{arch.upper()}|{tag}] | mk={r['makespan']:.3f} | gap={gap_s} | ms/inst={r['sec_per_inst']*1000:.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval"], default="train")
    p.add_argument("--arch", choices=["mcga", "megnn"], default="mcga")
    p.add_argument("--dataset", choices=["SD1", "SD2"], default="SD1")
    p.add_argument("--num_jobs", type=int, default=10)
    p.add_argument("--num_machines", type=int, default=5)
    p.add_argument("--gnn_dim", type=int, default=64)
    p.add_argument("--mcga_dim", type=int, default=32)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--mcga_k", type=int, default=120)
    p.add_argument("--mcga_codewords", type=int, default=4)
    p.add_argument("--num_experts", type=int, default=2)
    p.add_argument("--expert_depth", type=int, default=2)
    p.add_argument("--actor_hidden", type=int, default=64)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--episodes_per_iter", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--minibatch_size", type=int, default=256)
    p.add_argument("--k_epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr_min", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--val_path", type=str, default=None)
    p.add_argument("--val_batch_size", type=int, default=100)
    p.add_argument("--val_every", type=int, default=25)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--save_dir", type=str, default="baselines/mcga_megnn/checkpoints/run")
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--sample_times", type=int, default=1)
    p.add_argument("--eval_datasets", nargs="+", default=None)
    return p.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.mode == "eval":
        run_eval_only(cli_args)
    else:
        run_train(cli_args)
