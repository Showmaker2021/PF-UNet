"""Multi-width ReSched control: apply nested widths (16, 32, 64) + inner prefix KD to ReSched's backbone."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

MATSCHED_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MATSCHED_DIR.parent
if str(MATSCHED_DIR) not in sys.path:
    sys.path.insert(0, str(MATSCHED_DIR))

from configs.matsched_fjsp import (
    DEFAULT_CONFIG,
    ensure_resched_on_path,
    load_fjsp_dataset_and_baseline,
    make_fjsp_env,
)
from nested import NLinear, NRMSNorm
from rollout import compute_gae
from train_ppo import _ppo_pg_loss, masked_entropy, masked_kl_div, set_seed

ensure_resched_on_path()
from SchedulingModel import (  # noqa: E402
    build_model_input,
    multi_head_attention,
    multi_head_attention_with_edge,
    nonzero_averaging,
    reshape_by_heads,
)


class NestedReSchedBlock(nn.Module):
    """ReSched CrossAttentionBlock with nested prefix slicing."""

    def __init__(self, dmax: int = 64, head_dim: int = 8, ff_mult: int = 4) -> None:
        super().__init__()
        self.dmax = dmax
        self.head_dim = head_dim
        self.Wq = nn.ModuleList([NLinear(dmax, dmax, bias=False) for _ in range(2)])
        self.Wk = nn.ModuleList([NLinear(dmax, dmax, bias=False) for _ in range(2)])
        self.Wv = nn.ModuleList([NLinear(dmax, dmax, bias=False) for _ in range(2)])
        self.comb = nn.ModuleList([NLinear(dmax, dmax) for _ in range(2)])
        self.norms = nn.ModuleList([NRMSNorm(dmax) for _ in range(4)])
        self.ff1 = nn.ModuleList([NLinear(dmax, ff_mult * dmax) for _ in range(2)])
        self.ff2 = nn.ModuleList([NLinear(ff_mult * dmax, dmax) for _ in range(2)])
        self.ff_mult = ff_mult

    def _attn(self, xq, xkv, idx: int, mask, d: int, pos=None, edge=None, self_flag=False):
        nh = d // self.head_dim
        q = reshape_by_heads(self.Wq[idx](xq, d, d), head_num=nh)
        k = reshape_by_heads(self.Wk[idx](xkv, d, d), head_num=nh)
        v = reshape_by_heads(self.Wv[idx](xkv, d, d), head_num=nh)
        if edge is not None:
            e = reshape_by_heads(edge, head_num=nh)
            out_c = multi_head_attention_with_edge(q, k, v, mask, e, self_flag=self_flag, edge_in_qk=True, edge_in_v=True)
        else:
            out_c = multi_head_attention(q, k, v, mask, pos)
        mh_out = self.comb[idx](out_c, d, d)
        inv = mask.sum(dim=-1, keepdim=True) == 0
        mh_out = torch.where(inv.expand_as(mh_out), xq, mh_out)
        out1 = self.norms[idx * 2](xq + mh_out, d)
        ff = self.ff2[idx](F.relu(self.ff1[idx](out1, d, self.ff_mult * d)), self.ff_mult * d, d)
        out2 = self.norms[idx * 2 + 1](out1 + ff, d)
        return torch.where(inv.expand_as(out2), xq, out2)

    def forward(self, op, mac, dep_o, dep_m, edge, rev_pos, d: int):
        ope = self._attn(op, op, idx=1, mask=dep_o, d=d, pos=rev_pos)
        m_out = self._attn(mac, op, idx=0, mask=dep_m.transpose(1, 2), d=d, edge=edge.transpose(1, 2), self_flag=True)
        return ope, m_out


class MultiWidthReSched(nn.Module):
    """Nested-width (16, 32, 64) ReSched model."""

    def __init__(self, dmax: int = 64, head_dim: int = 8, num_layers: int = 2) -> None:
        super().__init__()
        self.dmax = dmax
        self.level_widths = {1: dmax // 4, 2: dmax // 2, 3: dmax}
        self.oat_emb = NLinear(1, dmax)
        self.mat_emb = NLinear(1, dmax)
        self.dur_emb = NLinear(1, dmax)
        self.layers = nn.ModuleList([NestedReSchedBlock(dmax, head_dim) for _ in range(num_layers)])
        self.heads = nn.ModuleDict(
            {
                str(lv): nn.Sequential(
                    nn.Linear(3 * w, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, 1),
                )
                for lv, w in self.level_widths.items()
            }
        )
        self.critic = nn.Sequential(nn.Linear(2 * dmax, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, st_tensors: Tuple[torch.Tensor, ...], level: int = 3):
        d = self.level_widths[level]
        min_dur, dur, o_at, m_at, dep_o, dep_m, amask, rev_pos = st_tensors
        pending = amask.sum(dim=-1) > 0
        op = self.dur_emb(min_dur.unsqueeze(-1), 1, d)
        op[pending] = op[pending] + self.oat_emb(o_at.unsqueeze(-1), 1, d)[pending]
        mac = self.mat_emb(m_at.unsqueeze(-1), 1, d)
        edge = self.dur_emb(dur.unsqueeze(-1), 1, d)

        for lyr in self.layers:
            op, mac = lyr(op, mac, dep_o, dep_m, edge, rev_pos, d)

        B, N, M = amask.shape
        op_exp = op.unsqueeze(2).expand(B, N, M, d)
        mac_exp = mac.unsqueeze(1).expand(B, N, M, d)
        pair = torch.cat([op_exp, mac_exp, edge], dim=-1)
        scores = torch.full((B, N, M), float("-inf"), dtype=op.dtype, device=op.device)
        scores[amask] = self.heads[str(level)](pair[amask]).squeeze(-1)
        logp = F.log_softmax(scores.view(B, -1), dim=-1)

        value = None
        if level == 3:
            g = torch.cat([nonzero_averaging(op), nonzero_averaging(mac)], dim=-1)
            value = self.critic(g).squeeze(-1)
        return logp, value


@torch.no_grad()
def eval_mw_resched(model: MultiWidthReSched, env, dataset, baseline, batch_size: int, level: int, device):
    model.eval()
    all_scores: List[np.ndarray] = []
    t_tot, n_inst = 0.0, 0
    for inst_num, j_arr, o_arr, d_arr, dep_arr, conn_arr in zip(*dataset):
        ep = 0
        while ep < inst_num:
            bs = min(batch_size, inst_num - ep)
            env.load_data(bs, j_arr[ep : ep + bs], o_arr[ep : ep + bs], d_arr[ep : ep + bs], dep_arr[ep : ep + bs], conn_arr[ep : ep + bs])
            state = env.reset_state()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            done = False
            while not done:
                st = tuple(x.to(device) for x in build_model_input(state, env)[0])
                logp, _ = model(st, level=level)
                act = logp.argmax(dim=-1)
                M = st[6].shape[2]
                state, _, done = env.step(((act // M).cpu().numpy(), (act % M).cpu().numpy()))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_tot += time.perf_counter() - t0
            all_scores.append(state.finish_time.max(axis=1).max(axis=1))
            n_inst += bs
            ep += bs
    scores = np.concatenate(all_scores, axis=0)
    gap = float(((scores / baseline - 1.0) * 100.0).mean()) if baseline is not None else None
    return {"makespan": float(scores.mean()), "gap": gap, "ms_per_inst": (t_tot / max(n_inst, 1)) * 1000.0}


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    env = make_fjsp_env(num_jobs=10, num_machines=5, sd1=True, max_processing_time=20)
    env_val = make_fjsp_env(num_jobs=10, num_machines=5, sd1=True, max_processing_time=20)
    val_data, val_ref = load_fjsp_dataset_and_baseline(args.val_path)

    model = MultiWidthReSched(dmax=64, head_dim=8, num_layers=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=6e-4, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=1e-4)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_mk = float("inf")

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        model.eval()
        env.generate_data(args.batch_size)
        state = env.reset_state()
        st_list, act_list, lp_list, val_list, rew_list = [], [], [], [], []
        done = False
        with torch.no_grad():
            while not done:
                st_raw, scaler = build_model_input(state, env)
                st = tuple(x.to(device) for x in st_raw)
                logp, val = model(st, level=3)
                act = Categorical(probs=logp.exp()).sample()
                M = st[6].shape[2]
                state, rew, done = env.step(((act // M).cpu().numpy(), (act % M).cpu().numpy()))
                st_list.append(tuple(x.cpu() for x in st_raw))
                act_list.append(act.cpu())
                lp_list.append(logp.gather(1, act.unsqueeze(1)).squeeze(1).cpu())
                val_list.append(val.cpu())
                rew_list.append(torch.as_tensor(rew / scaler, dtype=torch.float32))

        mk = state.finish_time.max(axis=1).max(axis=1).mean()
        adv_bt, ret_bt = compute_gae(torch.stack(rew_list, 1), torch.stack(val_list, 1), gamma=1.0, lam=0.98)
        adv_bt = (adv_bt - adv_bt.mean()) / (adv_bt.std() + 1e-8)

        model.train()
        kd_on = it >= 100
        for _ in range(4):
            for t in range(len(st_list)):
                opt.zero_grad(set_to_none=True)
                st = tuple(x.to(device) for x in st_list[t])
                elig = st[6].flatten(1)
                lp3, v3 = model(st, level=3)
                pg = _ppo_pg_loss(lp3, act_list[t].to(device), lp_list[t].to(device), adv_bt[:, t].to(device), 0.2)
                vf = F.mse_loss(v3, ret_bt[:, t].to(device))
                ent = masked_entropy(lp3, elig)
                loss = pg + 0.5 * vf - 0.01 * ent
                if kd_on:
                    teacher = lp3.detach()
                    for lv, beta in ((1, 0.015), (2, 0.02)):
                        lpk, _ = model(st, level=lv)
                        loss = loss + beta * masked_kl_div(teacher, lpk, elig)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sched.step()

        if it % 25 == 0 or it == 1:
            print(f"Iter {it:4d}/{args.iters} | mk={mk:.2f} | dt={time.perf_counter()-t0:.2f}s")
        if it % 25 == 0 or it == args.iters:
            r1 = eval_mw_resched(model, env_val, val_data, val_ref, 100, 1, device)
            r2 = eval_mw_resched(model, env_val, val_data, val_ref, 100, 2, device)
            r3 = eval_mw_resched(model, env_val, val_data, val_ref, 100, 3, device)
            print(f"  [VAL @ iter {it}] mk L1={r1['makespan']:.3f} L2={r2['makespan']:.3f} L3={r3['makespan']:.3f}")
            if it > 100 and r3["makespan"] < best_mk:
                best_mk = r3["makespan"]
                torch.save({"model": model.state_dict(), "iter": it}, save_dir / "best.pt")

    torch.save({"model": model.state_dict(), "iter": args.iters}, save_dir / "last.pt")

    best_ckpt = torch.load(save_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    for dpath in ("data/FJSP/TNNLS/SD1/10x5", "data/FJSP/TNNLS/SD1/30x10", "data/FJSP/TNNLS/SD1/40x10", "data/FJSP/TNNLS/BenchData/Brandimarte"):
        ds, bl = load_fjsp_dataset_and_baseline(dpath)
        for lv in (1, 2, 3):
            res = eval_mw_resched(model, env_val, ds, bl, 100, lv, device)
            print(f"{dpath} [MW-ReSched L{lv}|Greedy] | mk={res['makespan']:.3f} | gap={res['gap']:.3f}% | ms/inst={res['ms_per_inst']:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--val_path", type=str, default="data/FJSP/TNNLS/data_train_vali/SD1/10x5")
    p.add_argument("--save_dir", type=str, default="MatSched/checkpoints/exp_v5/ctrl_mw_resched_10x5")
    train(p.parse_args())
