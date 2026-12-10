"""MatSched-Net: Shared Matryoshka Policy & Critic Network for FJSP and JSSP."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nested import NAttn, NFFN, NLinear, NRMSNorm, NTriLinear


class PairMLP(nn.Module):
    """Prefix-safe residual MLP over (core_j, mach_k, pair_jk)."""

    def __init__(self, dmax: int = 64) -> None:
        super().__init__()
        self.tri = NTriLinear(dmax, dmax)
        self.out = NLinear(dmax, dmax)

    def forward(self, core: torch.Tensor, mach: torch.Tensor, pair: torch.Tensor, d: int) -> torch.Tensor:
        return self.out(F.gelu(self.tri(core, mach, pair, d, d)), d, d)


class PairPolicyHead(nn.Module):
    """Prefix-safe scoring head over (core_j, mach_k, pair_jk) -> scalar logit."""

    def __init__(self, dmax: int = 64) -> None:
        super().__init__()
        self.tri = NTriLinear(dmax, dmax)
        self.out = NLinear(dmax, 1)

    def forward(self, core: torch.Tensor, mach: torch.Tensor, pair: torch.Tensor, d: int) -> torch.Tensor:
        return self.out(F.gelu(self.tri(core, mach, pair, d, d)), d, 1).squeeze(-1)


class MatSchedBlock(nn.Module):
    """One bidirectional attention block of MatSched-Net (PairUpdate -> O2C -> M2O -> C2C -> FFN)."""

    def __init__(
        self,
        dmax: int = 64,
        head_dim: int = 8,
        ff_mult: int = 2,
        use_m2o: bool = True,
        use_cc: bool = True,
    ) -> None:
        super().__init__()
        self.use_m2o = use_m2o
        self.use_cc = use_cc

        self.norm_core_p = NRMSNorm(dmax)
        self.norm_mach_p = NRMSNorm(dmax)
        self.norm_pair_p = NRMSNorm(dmax)
        self.pair_mlp = PairMLP(dmax)

        self.norm_core_c2p = NRMSNorm(dmax)
        self.norm_pair_c2p = NRMSNorm(dmax)
        self.att_c2p = NAttn(dmax, head_dim)

        if use_m2o:
            self.norm_mach_m2p = NRMSNorm(dmax)
            self.norm_pair_m2p = NRMSNorm(dmax)
            self.att_m2p = NAttn(dmax, head_dim)

        if use_cc:
            self.norm_core_cc = NRMSNorm(dmax)
            self.att_cc = NAttn(dmax, head_dim)

        self.norm_core_ff = NRMSNorm(dmax)
        self.ffn_core = NFFN(dmax, ff_mult)
        self.norm_mach_ff = NRMSNorm(dmax)
        self.ffn_mach = NFFN(dmax, ff_mult)

    def forward(
        self,
        core: torch.Tensor,
        mach: torch.Tensor,
        pair: torch.Tensor,
        jv: torch.Tensor,
        el: torch.Tensor,
        d: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        jv_f = jv.unsqueeze(-1).to(core.dtype)
        el_f = el.unsqueeze(-1).to(pair.dtype)

        pair = pair + self.pair_mlp(
            self.norm_core_p(core, d),
            self.norm_mach_p(mach, d),
            self.norm_pair_p(pair, d),
            d,
        ) * el_f

        core = core + self.att_c2p(
            self.norm_core_c2p(core, d).unsqueeze(2),
            self.norm_pair_c2p(pair, d),
            mask=el.unsqueeze(2),
            d=d,
            null=True,
        ).squeeze(2) * jv_f

        if self.use_m2o:
            q_m2p = self.norm_mach_m2p(mach, d).unsqueeze(2)
            kv_m2p = torch.cat([self.norm_pair_m2p(pair, d).transpose(1, 2), q_m2p], dim=2)
            m_self = torch.ones((el.shape[0], el.shape[2], 1), dtype=torch.bool, device=el.device)
            m_m2p = torch.cat([el.transpose(1, 2), m_self], dim=-1).unsqueeze(2)
            mach = mach + self.att_m2p(
                q_m2p,
                kv_m2p,
                mask=m_m2p,
                d=d,
                null=False,
            ).squeeze(2)

        if self.use_cc:
            cc_mask = jv.unsqueeze(-1) & jv.unsqueeze(-2)
            core = core + self.att_cc(
                self.norm_core_cc(core, d),
                self.norm_core_cc(core, d),
                mask=cc_mask,
                d=d,
                null=True,
            ) * jv_f

        core = (core + self.ffn_core(self.norm_core_ff(core, d), d)) * jv_f
        mach = mach + self.ffn_mach(self.norm_mach_ff(mach, d), d)
        return core, mach, pair


class MatSchedNet(nn.Module):
    """MatSched-Net with nested prefix levels 1 (dmax/4), 2 (dmax/2), 3 (dmax)."""

    def __init__(
        self,
        dmax: int = 64,
        num_layers: int = 2,
        head_dim: int = 8,
        ff_mult: int = 2,
        use_m2o: bool = True,
        use_cc: bool = True,
        shared_head: bool = False,
        fixed_width: Optional[int] = None,
    ) -> None:
        super().__init__()
        if dmax % 4 != 0:
            raise ValueError(f"dmax={dmax} must be divisible by 4 for 3 nested levels")
        self.dmax = dmax
        self.level_widths = {1: dmax // 4, 2: dmax // 2, 3: dmax}
        self.num_layers = num_layers
        self.ff_mult = ff_mult
        self.shared_head = shared_head
        self.fixed_width = fixed_width

        self.embed_core = NLinear(4, dmax)
        self.embed_mach = NLinear(4, dmax)
        self.embed_pair = NLinear(6, dmax)

        self.layers = nn.ModuleList(
            [
                MatSchedBlock(
                    dmax=dmax,
                    head_dim=head_dim,
                    ff_mult=ff_mult,
                    use_m2o=use_m2o,
                    use_cc=use_cc,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm_core_out = NRMSNorm(dmax)
        self.norm_mach_out = NRMSNorm(dmax)
        self.norm_pair_out = NRMSNorm(dmax)

        if shared_head:
            self.head = PairPolicyHead(dmax)
        else:
            self.heads = nn.ModuleDict(
                {
                    "1": PairPolicyHead(self.level_widths[1] if fixed_width is None else fixed_width),
                    "2": PairPolicyHead(self.level_widths[2] if fixed_width is None else fixed_width),
                    "3": PairPolicyHead(dmax),
                }
            )

        # Value head used only by PPO at level 3
        self.critic_c = NLinear(dmax, dmax, bias=True)
        self.critic_m = NLinear(dmax, dmax, bias=False)
        self.critic_out = NLinear(dmax, 1)

    def _level_dim(self, level: int) -> int:
        if self.fixed_width is not None:
            return self.fixed_width
        return self.level_widths[level]

    def forward(self, inp: Dict[str, object], level: int = 3) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        d = self._level_dim(level)
        core_f = inp["core_f"]
        mach_f = inp["mach_f"]
        pair_f = inp["pair_f"]
        elig = inp["elig"]
        jvalid = inp["jvalid"]

        jv_f = jvalid.unsqueeze(-1).to(core_f.dtype)
        el_f = elig.unsqueeze(-1).to(core_f.dtype)

        core = self.embed_core(core_f, 4, d) * jv_f
        mach = self.embed_mach(mach_f, 4, d)
        pair = self.embed_pair(pair_f, 6, d) * el_f

        for layer in self.layers:
            core, mach, pair = layer(core, mach, pair, jvalid, elig, d)

        c_out = self.norm_core_out(core, d) * jv_f
        m_out = self.norm_mach_out(mach, d)
        p_out = self.norm_pair_out(pair, d) * el_f

        head = self.head if self.shared_head else self.heads[str(level)]
        logits = head(c_out, m_out, p_out, d)
        logits_flat = logits.flatten(1).masked_fill(~elig.flatten(1), -1e9)
        logp = F.log_softmax(logits_flat, dim=-1)

        value = None
        if level == 3 and (self.fixed_width is None or self.fixed_width == self.dmax):
            c_mean = c_out.sum(dim=1) / jv_f.sum(dim=1).clamp_min(1.0)
            m_mean = m_out.mean(dim=1)
            v_h = F.gelu(self.critic_c(c_mean, d, d) + self.critic_m(m_mean, d, d))
            value = self.critic_out(v_h, d, 1).squeeze(-1)

        return logp, value
