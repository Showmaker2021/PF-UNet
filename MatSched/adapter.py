"""State adapter transforming scheduling env state into job/machine/pair tensors."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _gather_rows(x: torch.Tensor, row_idx: torch.Tensor) -> torch.Tensor:
    """Gather rows along dim=1 safely when invalid indices are -1."""
    safe_idx = row_idx.clamp_min(0)
    if x.ndim == 2:
        return x.gather(1, safe_idx)
    if x.ndim == 3:
        return x.gather(1, safe_idx[..., None].expand(-1, -1, x.shape[-1]))
    raise ValueError(f"Unsupported tensor rank for _gather_rows: {x.ndim}")


@torch.no_grad()
def build_inputs(env, K: int = 2, device: torch.device | str | None = None) -> Dict[str, object]:
    """Convert env.state into compact job/machine/pair tensors for MatSchedNet."""
    del K  # kept for call-site compatibility; only rank==1 lookahead is used for d_next
    st = env.state
    if device is None:
        device = torch.device("cpu")

    dur = torch.as_tensor(st.duration, dtype=torch.float32, device=device)
    o_at = torch.as_tensor(st.o_AT, dtype=torch.float32, device=device)
    m_at = torch.as_tensor(st.m_AT, dtype=torch.float32, device=device)
    amask = torch.as_tensor(st.action_mask, dtype=torch.bool, device=device)
    job = torch.as_tensor(st.job_idx, dtype=torch.long, device=device)

    prob_dur = torch.as_tensor(env.problem.duration, dtype=torch.float32, device=device)
    scaler = prob_dur.amax(dim=(1, 2), keepdim=False).unsqueeze(-1).clamp_min(1.0)  # (B, 1)

    B, N, M = dur.shape
    J = int(np.max(env.problem.job_idx)) + 1

    inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=device)
    mind = torch.where(dur > 0, dur, inf_val).amin(dim=-1)  # (B, N)

    is_head = amask.any(dim=-1)  # (B, N)
    oh = F.one_hot(job, num_classes=J).to(torch.long)  # (B, N, J)
    rank = (oh.cumsum(dim=1) * oh).sum(dim=-1) - 1  # (B, N)
    if not torch.equal(is_head, rank == 0):
        raise AssertionError(
            "Operation ordering assumption violated: is_head != (rank == 0). "
            "Remaining operations in a job must be ordered by precedence."
        )

    ar = torch.arange(N, dtype=torch.long, device=device).unsqueeze(0).expand(B, N)
    hr_buf = torch.full((B, J + 1), -1, dtype=torch.long, device=device)
    hr_idx = torch.where(is_head, job, J)
    hr_val = torch.where(is_head, ar, -1)
    hr = hr_buf.scatter_(1, hr_idx, hr_val)[:, :J]  # (B, J)
    jvalid = hr >= 0  # (B, J)

    # Immediate next operation (rank == 1) per job for d_next(j, k)
    is_next = rank == 1
    nr_buf = torch.full((B, J + 1), -1, dtype=torch.long, device=device)
    nr_idx = torch.where(is_next, job, J)
    nr_val = torch.where(is_next, ar, -1)
    nr = nr_buf.scatter_(1, nr_idx, nr_val)[:, :J]  # (B, J)
    next_valid = nr >= 0  # (B, J)

    jv_f = jvalid.float()
    d_head = _gather_rows(dur, hr) * jv_f[..., None]  # (B, J, M)
    elig = (d_head > 0) & jvalid[..., None]  # (B, J, M)
    o_head = _gather_rows(o_at, hr) * jv_f  # (B, J)
    mind_head = _gather_rows(mind, hr) * jv_f  # (B, J)

    active_o = torch.where(jvalid, o_head, inf_val).amin(dim=1, keepdim=True)
    active_mach = (dur > 0).any(dim=1)  # (B, M)
    active_m = torch.where(active_mach, m_at, inf_val).amin(dim=1, keepdim=True)
    t_ref = torch.minimum(active_o, active_m)
    t_ref = torch.where(torch.isfinite(t_ref), t_ref, torch.zeros_like(t_ref))

    start = torch.maximum(m_at[:, None, :], o_head[..., None])  # (B, J, M)
    scaler_3d = scaler[..., None]  # (B, 1, 1)
    t_ref_3d = t_ref[..., None]  # (B, 1, 1)

    d_next = _gather_rows(dur, nr) * next_valid[..., None].float()  # (B, J, M)
    pair_f = torch.stack(
        [
            d_head / scaler_3d,
            mind_head[..., None] / d_head.clamp_min(1e-6),
            (start - t_ref_3d) / scaler_3d,
            (start + d_head - t_ref_3d) / scaler_3d,
            (m_at[:, None, :] - o_head[..., None]) / scaler_3d,
            d_next / scaler_3d,
        ],
        dim=-1,
    ) * elig[..., None].float()  # (B, J, M, 6)

    n_el = (dur > 0).sum(dim=-1).clamp_min(1).float()  # (B, N)
    rem_elig = (dur > 0) & (rank >= 1)[..., None]  # (B, N, M)
    fl = rem_elig.float() * dur / n_el[..., None]
    fl_bn = (rem_elig & (n_el[..., None] <= 2)).float() * dur / n_el[..., None]
    mach_f = torch.stack(
        [
            (m_at - t_ref) / scaler,
            elig.sum(dim=1).float() / float(J),
            fl.sum(dim=1) / (scaler * float(J)),
            fl_bn.sum(dim=1) / (scaler * float(J)),
        ],
        dim=-1,
    )  # (B, M, 4)

    cnt = torch.zeros((B, J), dtype=torch.float32, device=device).scatter_add_(
        1, job, torch.ones((B, N), dtype=torch.float32, device=device)
    )
    work = torch.zeros((B, J), dtype=torch.float32, device=device).scatter_add_(1, job, mind)
    max_cnt = cnt.amax(dim=1, keepdim=True).clamp_min(1.0)

    core_f = (
        torch.stack(
            [
                (o_head - t_ref) / scaler,
                mind_head / scaler,
                cnt / max_cnt,
                torch.log1p(work / scaler),
            ],
            dim=-1,
        )
        * jv_f[..., None]
    )  # (B, J, 4)

    return {
        "core_f": core_f,
        "mach_f": mach_f,
        "pair_f": pair_f,
        "elig": elig,
        "jvalid": jvalid,
        "head_row": hr,
        "scaler": scaler.squeeze(-1),
    }


def to_env_action(
    sel_job: torch.Tensor, sel_mach: torch.Tensor, head_row: torch.Tensor
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert selected (job, machine) indices into env action tuple (seq_idx, machine_idx)."""
    seq = head_row.gather(1, sel_job.unsqueeze(1)).squeeze(1)
    return seq.detach().cpu().numpy(), sel_mach.detach().cpu().numpy()


def select_rows(inp: Dict[str, object], idx: torch.Tensor) -> Dict[str, object]:
    """Slice batch dimension by index tensor `idx`."""
    return {k: v[idx] for k, v in inp.items()}


def move_inputs_to(inp: Dict[str, object], device: torch.device | str) -> Dict[str, object]:
    """Move an input dict to `device`."""
    return {k: v.to(device) for k, v in inp.items()}


def collate_inputs(items: Sequence[Dict[str, object]], device: torch.device | str | None = None) -> Dict[str, object]:
    """Collate batched input dicts along batch dimension."""
    keys = ("core_f", "mach_f", "pair_f", "elig", "jvalid", "head_row", "scaler")
    out: Dict[str, object] = {}
    for k in keys:
        cat_t = torch.cat([it[k] for it in items], dim=0)
        out[k] = cat_t.to(device) if device is not None else cat_t
    return out
