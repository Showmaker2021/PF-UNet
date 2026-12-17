"""MCGA-PPO model (Huang et al., Applied Soft Computing 2025, DOI: 10.1016/j.asoc.2025.113128).

Implements:
  - DisjunctiveHGNNBackbone -> dense MLP projection
  - Channel Graph Attention (CGA) codebook encoding layer (Eqs. 7-8)
  - Mean Multichannel Graph Attention (MCGA) expanding to `k=120` independent CGA channels
    and averaging them (Eq. 9), vectorized across all `k` channels on GPU
  - 2-layer MLP Actor & 2-layer MLP Critic (Table 1 & Appendix A)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hgnn_backbone import DisjunctiveHGNNBackbone


class VectorizedMCGA(nn.Module):
    """Vectorized Mean Multichannel Graph Attention across `k` independent CGA branches (Eqs. 7-9)."""

    def __init__(self, c_dim: int = 32, num_channels: int = 120, num_codewords: int = 4) -> None:
        super().__init__()
        self.c_dim = c_dim
        self.k = num_channels
        self.T = num_codewords

        # Independent codebooks D in R^{k x T x C} and positive smoothing factors c in R_+^{k x T}
        self.codebooks = nn.Parameter(torch.randn(num_channels, num_codewords, c_dim) * 0.1)
        self.raw_smooth = nn.Parameter(torch.zeros(num_channels, num_codewords))

        # Per-channel normalization + ReLU (phi in Eq. 8)
        self.bn_scale = nn.Parameter(torch.ones(num_channels, c_dim))
        self.bn_bias = nn.Parameter(torch.zeros(num_channels, c_dim))

        # Independent FC layer W^{(m)} in R^{C x C} + b^{(m)} per channel m=1..k
        self.fc_w = nn.Parameter(torch.randn(num_channels, c_dim, c_dim) * (c_dim ** -0.5))
        self.fc_b = nn.Parameter(torch.zeros(num_channels, c_dim))

    def forward(self, f_g: torch.Tensor, node_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply k-channel CGA encoding and mean aggregation.

        Args:
            f_g: (B, N, C) node embeddings
            node_valid: optional (B, N) boolean mask so padded nodes contribute zero
        Returns:
            Y: (B, N, C) mean-gated features
        """
        fg = f_g.float()
        D = self.codebooks.float()
        smooth = F.softplus(self.raw_smooth.float())  # (k, T) > 0

        # ||f_i - d_{m,t}||^2 = ||f_i||^2 + ||d_{m,t}||^2 - 2 <f_i, d_{m,t}>
        f_norm2 = (fg * fg).sum(dim=-1)               # (B, N)
        d_norm2 = (D * D).sum(dim=-1)                 # (k, T)
        dot = torch.einsum("bnc,mtc->bnmt", fg, D)    # (B, N, k, T)
        dist2 = (f_norm2[:, :, None, None] + d_norm2[None, None, :, :] - 2.0 * dot).clamp_min(0.0)

        # Eq. 7: soft assignment across T codewords
        w = F.softmax(-smooth[None, None, :, :] * dist2, dim=-1)  # (B, N, k, T)
        if node_valid is not None:
            w = w * node_valid[:, :, None, None].float()

        # Eq. 8: sum_{i=1}^N w_{i,t} (f_i - d_t) = (sum_i w_{i,t} f_i) - (sum_i w_{i,t}) d_t
        wf_sum = torch.einsum("bnmt,bnc->bmtc", w, fg)            # (B, k, T, C)
        w_sum = w.sum(dim=1).unsqueeze(-1)                        # (B, k, T, 1)
        agg_res = wf_sum - w_sum * D.unsqueeze(0)                 # (B, k, T, C)

        # phi = Normalization + ReLU, summed over T codewords
        mean_r = agg_res.mean(dim=-1, keepdim=True)
        var_r = agg_res.var(dim=-1, unbiased=False, keepdim=True)
        norm_r = (agg_res - mean_r) / torch.sqrt(var_r + 1e-5)
        norm_r = norm_r * self.bn_scale[None, :, None, :] + self.bn_bias[None, :, None, :]
        f_enc = F.relu(norm_r).sum(dim=2)                         # (B, k, C)

        # Per-channel FC + Sigmoid -> mean across k channels (Eq. 9)
        logits_fc = torch.einsum("bkc,kdc->bkd", f_enc, self.fc_w.float()) + self.fc_b.float().unsqueeze(0)
        gate_mean = torch.sigmoid(logits_fc).mean(dim=1).to(f_g.dtype)  # (B, C)

        out = f_g * gate_mean.unsqueeze(1)
        if node_valid is not None:
            out = out * node_valid.unsqueeze(-1).to(f_g.dtype)
        return out


class MCGAPPOModel(nn.Module):
    """Full MCGA-PPO Policy & Value Network (~330k parameters with d=64, c_mcga=32, k=120)."""

    def __init__(
        self,
        gnn_dim: int = 64,
        mcga_dim: int = 32,
        num_layers: int = 2,
        num_channels: int = 120,
        num_codewords: int = 4,
        actor_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.gnn = DisjunctiveHGNNBackbone(d=gnn_dim, num_layers=num_layers)

        # Dense MLP before MCGA (Fig. 5 & Fig. 6)
        self.op_pre = nn.Sequential(nn.Linear(gnn_dim, mcga_dim), nn.ELU())
        self.mach_pre = nn.Sequential(nn.Linear(gnn_dim, mcga_dim), nn.ELU())
        self.edge_pre = nn.Sequential(nn.Linear(gnn_dim, mcga_dim), nn.ELU())

        self.mcga_op = VectorizedMCGA(c_dim=mcga_dim, num_channels=num_channels, num_codewords=num_codewords)
        self.mcga_mach = VectorizedMCGA(c_dim=mcga_dim, num_channels=num_channels, num_codewords=num_codewords)

        # 2-layer MLP Actor & Critic (Section 5.2.1 & Table A.1)
        self.actor = nn.Sequential(
            nn.Linear(5 * mcga_dim, actor_hidden),
            nn.Tanh(),
            nn.Linear(actor_hidden, 1),
        )
        self.critic = nn.Sequential(
            nn.Linear(2 * mcga_dim, actor_hidden),
            nn.Tanh(),
            nn.Linear(actor_hidden, 1),
        )

    def forward(self, inp: Dict[str, torch.Tensor], compute_value: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h_o, h_m, h_e = self.gnn(inp)
        op_valid = inp["op_valid"]
        amask = inp["action_mask"]  # (B, N, M)

        f_o = self.mcga_op(self.op_pre(h_o), node_valid=op_valid)
        f_m = self.mcga_mach(self.mach_pre(h_m), node_valid=None)
        f_e = self.edge_pre(h_e)

        ov_f = op_valid.unsqueeze(-1).to(f_o.dtype)
        o_pool = (f_o * ov_f).sum(dim=1) / ov_f.sum(dim=1).clamp_min(1.0)
        m_pool = f_m.mean(dim=1)

        B, N, M, C = f_e.shape
        # Evaluate actor only on feasible (operation, machine) pairs for speed and memory efficiency
        o_exp = f_o.unsqueeze(2).expand(B, N, M, C)
        m_exp = f_m.unsqueeze(1).expand(B, N, M, C)
        og_exp = o_pool[:, None, None, :].expand(B, N, M, C)
        mg_exp = m_pool[:, None, None, :].expand(B, N, M, C)
        pair_cat = torch.cat([o_exp[amask], m_exp[amask], f_e[amask], og_exp[amask], mg_exp[amask]], dim=-1)

        scores = torch.full((B, N, M), float("-inf"), dtype=torch.float32, device=f_o.device)
        scores[amask] = self.actor(pair_cat).squeeze(-1).float()
        logp = F.log_softmax(scores.view(B, N * M), dim=-1)

        value = None
        if compute_value:
            value = self.critic(torch.cat([o_pool, m_pool], dim=-1)).squeeze(-1)
        return logp, value
