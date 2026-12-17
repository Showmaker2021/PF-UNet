"""ME-GNN model (Huang et al., Computers & Industrial Engineering 2024, DOI: 10.1016/j.cie.2024.110768).

Implements:
  - DisjunctiveHGNNBackbone
  - Lossless Gated Expert Layer combining nonlinear ReLU(G(x)) and linear Q(x) branches via
    complementary gate T(x) and C(x) = 1 - T(x) (Section 4.2.1, Eqs. 6-9)
  - Cooperative Multi-Expert module with `num_experts=2` and fixed equal weights `1/n = 0.5`
    (Section 4.2.2 Eq. 12, Section 5.2 & Section 5.3)
  - 2-layer MLP Actor & Critic trained with PPO
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hgnn_backbone import DisjunctiveHGNNBackbone


class LosslessGatedExpertLayer(nn.Module):
    """Single internal layer of an expert (Eqs. 6-9): y = ReLU(G(x))*T(x) + Q(x)*(1 - T(x))."""

    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.G = nn.Linear(d, d)
        self.Q = nn.Linear(d, d)
        self.T = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1_g = F.relu(self.G(x))
        y1_q = self.Q(x)
        gate_t = torch.sigmoid(self.T(x))
        return y1_g * gate_t + y1_q * (1.0 - gate_t)


class ExpertTower(nn.Module):
    """Multi-layer lossless expert tower."""

    def __init__(self, d: int = 64, depth: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([LosslessGatedExpertLayer(d) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lyr in self.layers:
            h = lyr(h)
        return h


class CooperativeMultiExpert(nn.Module):
    """Cooperative equal-weight Multi-Expert module (Eq. 12: y_o = (1/n) sum_{e=1}^n y_e)."""

    def __init__(self, d: int = 64, num_experts: int = 2, expert_depth: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([ExpertTower(d=d, depth=expert_depth) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor, node_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = sum(exp(x) for exp in self.experts) / float(self.num_experts)
        if node_valid is not None:
            out = out * node_valid.unsqueeze(-1).to(x.dtype)
        return out


class MEGNNPPOModel(nn.Module):
    """Full ME-GNN Policy & Value Network (`num_experts=2`, fixed equal weight 0.5)."""

    def __init__(
        self,
        gnn_dim: int = 64,
        num_gnn_layers: int = 2,
        num_experts: int = 2,
        expert_depth: int = 2,
        actor_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.gnn = DisjunctiveHGNNBackbone(d=gnn_dim, num_layers=num_gnn_layers)
        self.me_op = CooperativeMultiExpert(d=gnn_dim, num_experts=num_experts, expert_depth=expert_depth)
        self.me_mach = CooperativeMultiExpert(d=gnn_dim, num_experts=num_experts, expert_depth=expert_depth)

        self.actor = nn.Sequential(
            nn.Linear(5 * gnn_dim, actor_hidden),
            nn.Tanh(),
            nn.Linear(actor_hidden, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(2 * gnn_dim, actor_hidden),
            nn.Tanh(),
            nn.Linear(actor_hidden, 1),
        )

    def forward(self, inp: Dict[str, torch.Tensor], compute_value: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h_o, h_m, h_e = self.gnn(inp)
        op_valid = inp["op_valid"]
        amask = inp["action_mask"]

        f_o = self.me_op(h_o, node_valid=op_valid)
        f_m = self.me_mach(h_m, node_valid=None)

        ov_f = op_valid.unsqueeze(-1).to(f_o.dtype)
        o_pool = (f_o * ov_f).sum(dim=1) / ov_f.sum(dim=1).clamp_min(1.0)
        m_pool = f_m.mean(dim=1)

        B, N, M, C = h_e.shape
        o_exp = f_o.unsqueeze(2).expand(B, N, M, C)
        m_exp = f_m.unsqueeze(1).expand(B, N, M, C)
        og_exp = o_pool[:, None, None, :].expand(B, N, M, C)
        mg_exp = m_pool[:, None, None, :].expand(B, N, M, C)
        pair_cat = torch.cat([o_exp[amask], m_exp[amask], h_e[amask], og_exp[amask], mg_exp[amask]], dim=-1)

        scores = torch.full((B, N, M), float("-inf"), dtype=torch.float32, device=f_o.device)
        scores[amask] = self.actor(pair_cat).squeeze(-1).float()
        logp = F.log_softmax(scores.view(B, N * M), dim=-1)

        value = None
        if compute_value:
            value = self.critic(torch.cat([o_pool, m_pool], dim=-1)).squeeze(-1)
        return logp, value
