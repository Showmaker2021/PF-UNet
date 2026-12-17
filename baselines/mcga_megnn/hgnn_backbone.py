"""Heterogeneous disjunctive-graph GNN backbone shared by MCGA-PPO and ME-GNN.

Follows Song et al. (2023) HGNN + the three adjacency matrices specified in Section 3 of
Huang et al. (2024, 2025): operation-machine, operation-predecessor, and cumulative job-path.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DisjunctiveHGNNLayer(nn.Module):
    """One heterogeneous message-passing layer over operations, machines, and O-M edges."""

    def __init__(self, d: int = 64) -> None:
        super().__init__()
        # Machine update: attention over compatible operations + edge features
        self.m_q = nn.Linear(d, d, bias=False)
        self.m_o = nn.Linear(d, d, bias=False)
        self.m_e = nn.Linear(d, d, bias=False)
        self.m_att = nn.Linear(d, 1, bias=False)
        self.m_upd = nn.Linear(2 * d, d)
        self.m_norm = nn.LayerNorm(d)

        # Operation update: aggregates predecessor ops, cumulative job ops, and compatible machines
        self.o_pred = nn.Linear(d, d, bias=False)
        self.o_cum = nn.Linear(d, d, bias=False)
        self.o_m = nn.Linear(d, d, bias=False)
        self.o_e = nn.Linear(d, d, bias=False)
        self.o_upd = nn.Linear(4 * d, d)
        self.o_norm = nn.LayerNorm(d)

    def forward(
        self,
        h_o: torch.Tensor,
        h_m: torch.Tensor,
        h_e: torch.Tensor,
        adj_om: torch.Tensor,
        adj_pred: torch.Tensor,
        adj_cum: torch.Tensor,
        op_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ov_f = op_valid.unsqueeze(-1).to(h_o.dtype)
        om_f = adj_om.to(h_o.dtype)  # (B, N, M)

        # 1. Machine node update from compatible operations N(M_k)
        # h_pair: (B, N, M, d)
        m_proj = self.m_q(h_m)[:, None, :, :]
        o_proj = self.m_o(h_o)[:, :, None, :]
        e_proj = self.m_e(h_e)
        pair_msg = F.leaky_relu(m_proj + o_proj + e_proj, negative_slope=0.2)
        att_logits = self.m_att(pair_msg).squeeze(-1)  # (B, N, M)
        has_any_op = adj_om.any(dim=1, keepdim=True)   # (B, 1, M)
        att_logits = att_logits.masked_fill(~adj_om, -1e9)
        att_w = torch.where(has_any_op, F.softmax(att_logits, dim=1), torch.zeros_like(att_logits))
        agg_m = torch.einsum("bnm,bnmd->bmd", att_w, o_proj + e_proj)
        h_m_new = self.m_norm(h_m + F.elu(self.m_upd(torch.cat([h_m, agg_m], dim=-1))))

        # 2. Operation node update across the 3 adjacency matrices
        pred_deg = adj_pred.sum(dim=-1, keepdim=True).clamp_min(1).to(h_o.dtype)
        agg_pred = torch.bmm(adj_pred.to(h_o.dtype) / pred_deg, self.o_pred(h_o))

        cum_deg = adj_cum.sum(dim=-1, keepdim=True).clamp_min(1).to(h_o.dtype)
        agg_cum = torch.bmm(adj_cum.to(h_o.dtype) / cum_deg, self.o_cum(h_o))

        om_deg = om_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_for_o = self.o_m(h_m_new)[:, None, :, :] + self.o_e(h_e)  # (B, N, M, d)
        agg_om = (m_for_o * om_f.unsqueeze(-1)).sum(dim=2) / om_deg

        h_o_cat = torch.cat([h_o, agg_pred, agg_cum, agg_om], dim=-1)
        h_o_new = self.o_norm(h_o + F.elu(self.o_upd(h_o_cat))) * ov_f
        return h_o_new, h_m_new


class DisjunctiveHGNNBackbone(nn.Module):
    """2-layer heterogeneous disjunctive-graph GNN encoder."""

    def __init__(self, d: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.d = d
        self.emb_o = nn.Linear(6, d)
        self.emb_m = nn.Linear(3, d)
        self.emb_e = nn.Linear(2, d)
        self.layers = nn.ModuleList([DisjunctiveHGNNLayer(d) for _ in range(num_layers)])

    def forward(self, inp: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ov_f = inp["op_valid"].unsqueeze(-1).to(inp["op_feat"].dtype)
        om_f = inp["adj_om"].unsqueeze(-1).to(inp["op_feat"].dtype)
        h_o = F.elu(self.emb_o(inp["op_feat"])) * ov_f
        h_m = F.elu(self.emb_m(inp["mach_feat"]))
        h_e = F.elu(self.emb_e(inp["edge_feat"])) * om_f

        for lyr in self.layers:
            h_o, h_m = lyr(
                h_o, h_m, h_e,
                inp["adj_om"], inp["adj_pred"], inp["adj_cum"], inp["op_valid"],
            )
        return h_o, h_m, h_e
