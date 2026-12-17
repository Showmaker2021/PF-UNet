"""Disjunctive-graph state adapter for MCGA-PPO (Huang et al., 2025) and ME-GNN (Huang et al., 2024).

Extracts the exact state representation specified in Section 3 of both papers from `FJSPEnv`:
  - Operation features (6-dim): earliest start time, ready status, compatible machine count,
    mean processing time, remaining operations in job, estimated job completion time.
  - Machine features (3-dim): available time, compatible operation ratio, utilization/load rate.
  - Operation-machine edge features (2-dim): processing time, estimated completion time.
  - Three adjacency matrices:
      1) `adj_om`   (B, N, M): operation-machine compatibility
      2) `adj_pred` (B, N, N): immediate operation-predecessor relation (+ self-loop)
      3) `adj_cum`  (B, N, N): cumulative job-path operation relation
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F


@torch.no_grad()
def build_graph_inputs(env, device: torch.device | str | None = None) -> Dict[str, torch.Tensor]:
    """Convert `FJSPEnv.state` into disjunctive-graph tensors on `device`."""
    st = env.state
    if device is None:
        device = torch.device("cpu")
    dev = torch.device(device)

    dur = torch.as_tensor(st.duration, dtype=torch.float32, device=dev)          # (B, N, M)
    o_at = torch.as_tensor(st.o_AT, dtype=torch.float32, device=dev)             # (B, N)
    m_at = torch.as_tensor(st.m_AT, dtype=torch.float32, device=dev)             # (B, M)
    amask = torch.as_tensor(st.action_mask, dtype=torch.bool, device=dev)        # (B, N, M)
    adj_om = torch.as_tensor(st.o2m_mask, dtype=torch.bool, device=dev)          # (B, N, M)
    dep = torch.as_tensor(st.dependency, dtype=torch.bool, device=dev)           # (B, N, N) from -> to
    adj_cum = torch.as_tensor(st.o2o_mask, dtype=torch.bool, device=dev)         # (B, N, N)
    job = torch.as_tensor(st.job_idx, dtype=torch.long, device=dev)              # (B, N)
    est_ft = torch.as_tensor(st.est_finish_time, dtype=torch.float32, device=dev)  # (B, N)

    prob_dur = torch.as_tensor(env.problem.duration, dtype=torch.float32, device=dev)
    scaler = prob_dur.amax(dim=(1, 2)).clamp_min(1.0)  # (B,)
    sc2 = scaler[:, None]
    sc3 = scaler[:, None, None]

    B, N, M = dur.shape
    J = int(env.problem.job_idx.max()) + 1

    # Reference horizon (shift invariant)
    is_head = amask.any(dim=-1)  # (B, N)
    inf = torch.tensor(float("inf"), dtype=torch.float32, device=dev)
    min_o = torch.where(is_head, o_at, inf).amin(dim=1)
    active_m = adj_om.any(dim=1)
    min_m = torch.where(active_m, m_at, inf).amin(dim=1)
    t_ref = torch.minimum(min_o, min_m)
    t_ref = torch.where(torch.isfinite(t_ref), t_ref, torch.zeros_like(t_ref))
    tr2 = t_ref[:, None]
    tr3 = t_ref[:, None, None]

    # Operation features (Section 3.2 of MCGA / Section 3 of ME-GNN)
    n_compat_m = adj_om.sum(dim=-1).float()  # |N(O_ij)|, (B, N)
    mean_p = dur.sum(dim=-1) / n_compat_m.clamp_min(1.0)  # (B, N)

    job_counts = torch.zeros((B, J), dtype=torch.float32, device=dev).scatter_add_(
        1, job, torch.ones((B, N), dtype=torch.float32, device=dev)
    )
    rem_ops_in_job = job_counts.gather(1, job)  # (B, N)
    max_rem = job_counts.amax(dim=1, keepdim=True).clamp_min(1.0)

    # Estimated job completion time for each operation's job
    job_est_end = torch.zeros((B, J), dtype=torch.float32, device=dev).scatter_reduce_(
        1, job, est_ft, reduce="amax", include_self=True
    )
    op_job_end = job_est_end.gather(1, job)

    op_feat = torch.stack(
        [
            (o_at - tr2) / sc2,
            is_head.float(),
            n_compat_m / float(max(M, 1)),
            mean_p / sc2,
            rem_ops_in_job / max_rem,
            (op_job_end - tr2) / sc2,
        ],
        dim=-1,
    )  # (B, N, 6)

    # Machine features: available time, |N(M_k)| / N, utilization rate
    n_compat_o = adj_om.sum(dim=1).float()  # (B, M)
    max_mat = m_at.amax(dim=1, keepdim=True).clamp_min(1.0)
    util_rate = torch.where(m_at.amax(dim=1, keepdim=True) > 0, m_at / max_mat, torch.zeros_like(m_at))
    mach_feat = torch.stack(
        [
            (m_at - tr2) / sc2,
            n_compat_o / float(max(N, 1)),
            util_rate,
        ],
        dim=-1,
    )  # (B, M, 3)

    # Edge features: processing time P_ijk and estimated finish S_ijk + P_ijk
    start_om = torch.maximum(o_at[:, :, None], m_at[:, None, :])
    edge_feat = torch.stack(
        [
            dur / sc3,
            (start_om + dur - tr3) / sc3,
        ],
        dim=-1,
    ) * adj_om[..., None].float()  # (B, N, M, 2)

    eye = torch.eye(N, dtype=torch.bool, device=dev).unsqueeze(0)
    adj_pred = dep.transpose(1, 2) | eye  # target op attends to its immediate predecessor + self
    adj_cum_self = adj_cum | adj_cum.transpose(1, 2) | eye

    return {
        "op_feat": op_feat,
        "mach_feat": mach_feat,
        "edge_feat": edge_feat,
        "adj_om": adj_om,
        "adj_pred": adj_pred,
        "adj_cum": adj_cum_self,
        "action_mask": amask,
        "op_valid": torch.ones((B, N), dtype=torch.bool, device=dev),
        "scaler": scaler,
    }


def flat_to_env_action(act_flat: torch.Tensor, num_machines: int) -> Tuple:
    """Convert flat index in [0, N*M) into FJSPEnv action tuple `(op_seq_idx, machine_idx)`."""
    op_idx = (act_flat // num_machines).detach().cpu().numpy()
    m_idx = (act_flat % num_machines).detach().cpu().numpy()
    return op_idx, m_idx


def move_graph_to(inp: Dict[str, torch.Tensor], device: torch.device | str) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in inp.items()}


def select_graph_rows(inp: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in inp.items()}


def collate_graph_inputs(
    items: Sequence[Dict[str, torch.Tensor]],
    device: torch.device | str | None = None,
) -> Dict[str, torch.Tensor]:
    """Collate variable-N disjunctive-graph dicts along batch dim 0 with safe zero/False padding."""
    max_n = max(int(it["op_feat"].shape[1]) for it in items)
    padded: Dict[str, list] = {k: [] for k in items[0].keys()}

    for it in items:
        n = int(it["op_feat"].shape[1])
        pad_n = max_n - n
        if pad_n == 0:
            for k, v in it.items():
                padded[k].append(v)
        else:
            padded["op_feat"].append(F.pad(it["op_feat"], (0, 0, 0, pad_n), value=0.0))
            padded["mach_feat"].append(it["mach_feat"])
            padded["edge_feat"].append(F.pad(it["edge_feat"], (0, 0, 0, 0, 0, pad_n), value=0.0))
            padded["adj_om"].append(F.pad(it["adj_om"], (0, 0, 0, pad_n), value=False))
            padded["adj_pred"].append(F.pad(it["adj_pred"], (0, pad_n, 0, pad_n), value=False))
            padded["adj_cum"].append(F.pad(it["adj_cum"], (0, pad_n, 0, pad_n), value=False))
            padded["action_mask"].append(F.pad(it["action_mask"], (0, 0, 0, pad_n), value=False))
            padded["op_valid"].append(F.pad(it["op_valid"], (0, pad_n), value=False))
            padded["scaler"].append(it["scaler"])

    out: Dict[str, torch.Tensor] = {}
    for k, tensors in padded.items():
        cat = torch.cat(tensors, dim=0)
        out[k] = cat.to(device) if device is not None else cat
    return out
