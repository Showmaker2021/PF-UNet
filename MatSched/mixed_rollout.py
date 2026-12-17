"""Mixed-capacity rollout helper for the B_mix (DAgger) distillation buffer. Training only.

At every step the narrowest level whose policy is confident enough (by `metric` and its threshold
in `tau`) picks the action; otherwise the decision falls through to the next wider level, and level 3
always accepts. Rolling out this mixture visits the states the narrow students reach at test time, and
the KD loss on those states (weighted by ``--dagger_weight``) reduces their covariate shift.

Evaluation never uses this: at test time a single fixed level q in {1, 2, 3} decodes the whole episode.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.distributions import Categorical

from adapter import select_rows


def _compute_accept_mask(
    logp: torch.Tensor,
    p: torch.Tensor,
    elig_flat: torch.Tensor,
    threshold: float,
    metric: str,
) -> torch.Tensor:
    """Compute boolean acceptance mask at narrower level < 3 during mixed-capacity training rollouts."""
    if metric == "margin":
        k2 = min(2, p.shape[-1])
        top2 = p.topk(k2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1] if k2 == 2 else top2[:, 0]
        return margin >= threshold

    if metric == "norm_entropy":
        lp = logp.float()
        pf = p.float()
        safe_lp = torch.where(elig_flat, lp, torch.zeros_like(lp))
        safe_p = torch.where(elig_flat, pf, torch.zeros_like(pf))
        ent = -(safe_p * safe_lp).sum(dim=-1)
        n_valid = elig_flat.sum(dim=-1).clamp_min(2).float()
        norm_ent = ent / torch.log(n_valid)
        one_valid = elig_flat.sum(dim=-1) <= 1
        return (norm_ent <= threshold) | one_valid

    if metric == "top1":
        return p.amax(dim=-1) >= threshold

    raise ValueError(f"Unknown mixed-rollout metric: {metric}")


@torch.no_grad()
def act_mixed_from_inputs(
    model,
    inp: Dict[str, object],
    tau: Tuple[float, float] = (0.45, 0.45),
    greedy: bool = False,
    metric: str = "norm_entropy",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run entropy-based mixed-capacity selection on prebuilt `inp` dict (training only)."""
    elig = inp["elig"]
    B = elig.shape[0]
    device = elig.device

    chosen = torch.full((B,), -1, dtype=torch.long, device=device)
    chosen_logp = torch.zeros((B,), dtype=torch.float32, device=device)
    level_used = torch.zeros((B,), dtype=torch.long, device=device)
    todo = torch.arange(B, dtype=torch.long, device=device)

    for lv in (1, 2, 3):
        sub_inp = select_rows(inp, todo) if len(todo) < B else inp
        logp, _ = model(sub_inp, level=lv)
        p = logp.exp()

        if lv < 3:
            sub_elig_flat = sub_inp["elig"].flatten(1)
            accept = _compute_accept_mask(logp, p, sub_elig_flat, tau[lv - 1], metric)
        else:
            accept = torch.ones((len(todo),), dtype=torch.bool, device=device)

        if accept.any():
            pick = p[accept].argmax(dim=-1) if greedy else Categorical(probs=p[accept]).sample()
            acc_idx = todo[accept]
            chosen[acc_idx] = pick
            chosen_logp[acc_idx] = logp[accept].gather(1, pick.unsqueeze(1)).squeeze(1).float()
            level_used[acc_idx] = lv

        todo = todo[~accept]
        if len(todo) == 0:
            break

    return chosen, chosen_logp, level_used
