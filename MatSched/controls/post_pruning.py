"""Post-training structured L1 channel pruning control: pure_l3 (d=64) -> d=16, d=32."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import torch

MATSCHED_DIR = Path(__file__).resolve().parents[1]
if str(MATSCHED_DIR) not in sys.path:
    sys.path.insert(0, str(MATSCHED_DIR))

from configs.matsched_fjsp import load_fjsp_dataset_and_baseline, make_fjsp_env
from evaluate import evaluate_matsched
from model import MatSchedNet


def _select_top_head_channels(src: MatSchedNet, target_d: int, head_dim: int = 8) -> torch.Tensor:
    """Rank contiguous head-sized channel groups (size=head_dim) by L1 norm across the residual stream."""
    dmax = src.dmax
    n_groups = dmax // head_dim
    keep_groups = target_d // head_dim

    scores = torch.zeros(dmax, dtype=torch.float32)
    scores += src.embed_core.weight[:dmax].abs().sum(dim=1).cpu()
    scores += src.embed_mach.weight[:dmax].abs().sum(dim=1).cpu()
    scores += src.embed_pair.weight[:dmax].abs().sum(dim=1).cpu()
    scores += src.norm_core_out.weight[:dmax].abs().cpu()
    scores += src.norm_mach_out.weight[:dmax].abs().cpu()
    scores += src.norm_pair_out.weight[:dmax].abs().cpu()
    for lyr in src.layers:
        scores += lyr.att_c2p.o.weight[:dmax, :dmax].abs().sum(dim=1).cpu()
        scores += lyr.ffn_core.fc2.weight[:dmax, :].abs().sum(dim=1).cpu()
        scores += lyr.ffn_mach.fc2.weight[:dmax, :].abs().sum(dim=1).cpu()

    group_scores = scores.view(n_groups, head_dim).sum(dim=1)
    top_groups = torch.topk(group_scores, k=keep_groups, largest=True).indices.sort().values
    idx = torch.cat([torch.arange(g * head_dim, (g + 1) * head_dim) for g in top_groups.tolist()])
    return idx


def prune_matsched(src: MatSchedNet, target_d: int, head_dim: int = 8, ff_mult: int = 2) -> MatSchedNet:
    """Create a structured-pruned MatSchedNet of width `target_d` from `src`."""
    idx = _select_top_head_channels(src, target_d=target_d, head_dim=head_dim)
    dst = MatSchedNet(
        dmax=target_d,
        num_layers=src.num_layers,
        head_dim=head_dim,
        ff_mult=ff_mult,
        use_m2o=src.layers[0].use_m2o,
        use_cc=src.layers[0].use_cc,
        use_mid_out=False,
        shared_head=src.shared_head,
        fixed_width=target_d,
    )

    with torch.no_grad():
        # Embeddings
        for name in ("embed_core", "embed_mach", "embed_pair"):
            s_m, d_m = getattr(src, name), getattr(dst, name)
            d_m.weight.copy_(s_m.weight[idx])
            if d_m.bias is not None and s_m.bias is not None:
                d_m.bias.copy_(s_m.bias[idx])

        # Output norms
        for name in ("norm_core_out", "norm_mach_out", "norm_pair_out"):
            getattr(dst, name).weight.copy_(getattr(src, name).weight[idx])

        # Blocks
        for s_lyr, d_lyr in zip(src.layers, dst.layers):
            for nname in ("norm_core_p", "norm_mach_p", "norm_pair_p", "norm_core_c2p", "norm_pair_c2p", "norm_core_ff", "norm_mach_ff"):
                getattr(d_lyr, nname).weight.copy_(getattr(s_lyr, nname).weight[idx])
            if s_lyr.use_m2o:
                d_lyr.norm_mach_m2p.weight.copy_(s_lyr.norm_mach_m2p.weight[idx])
                d_lyr.norm_pair_m2p.weight.copy_(s_lyr.norm_pair_m2p.weight[idx])
            if s_lyr.use_cc:
                d_lyr.norm_core_cc.weight.copy_(s_lyr.norm_core_cc.weight[idx])

            # PairMLP
            for pname in ("p_core", "p_mach", "p_pair"):
                s_p, d_p = getattr(s_lyr.pair_mlp.tri, pname), getattr(d_lyr.pair_mlp.tri, pname)
                d_p.weight.copy_(s_p.weight[idx][:, idx])
                if d_p.bias is not None and s_p.bias is not None:
                    d_p.bias.copy_(s_p.bias[idx])
            d_lyr.pair_mlp.out.weight.copy_(s_lyr.pair_mlp.out.weight[idx][:, idx])
            d_lyr.pair_mlp.out.bias.copy_(s_lyr.pair_mlp.out.bias[idx])

            # Attention modules
            attn_names = ["att_c2p"]
            if s_lyr.use_m2o:
                attn_names.append("att_m2p")
            if s_lyr.use_cc:
                attn_names.append("att_cc")
            for aname in attn_names:
                s_a, d_a = getattr(s_lyr, aname), getattr(d_lyr, aname)
                for proj in ("q", "k", "v", "o"):
                    sp, dp = getattr(s_a, proj), getattr(d_a, proj)
                    dp.weight.copy_(sp.weight[idx][:, idx])
                    if dp.bias is not None and sp.bias is not None:
                        dp.bias.copy_(sp.bias[idx])
                d_a.null_k.copy_(s_a.null_k[idx])
                d_a.null_v.copy_(s_a.null_v[idx])

            # FFNs: keep top ff_mult * target_d hidden neurons by L1 norm
            for fname in ("ffn_core", "ffn_mach"):
                s_f, d_f = getattr(s_lyr, fname), getattr(d_lyr, fname)
                h_scores = s_f.fc1.weight[:, idx].abs().sum(dim=1) + s_f.fc2.weight[idx, :].abs().sum(dim=0)
                h_idx = torch.topk(h_scores, k=d_f.fc1.weight.shape[0], largest=True).indices.sort().values
                d_f.fc1.weight.copy_(s_f.fc1.weight[h_idx][:, idx])
                d_f.fc1.bias.copy_(s_f.fc1.bias[h_idx])
                d_f.fc2.weight.copy_(s_f.fc2.weight[idx][:, h_idx])
                d_f.fc2.bias.copy_(s_f.fc2.bias[idx])

        # Policy head (level 3)
        s_head = src.head if src.shared_head else src.heads["3"]
        d_head = dst.head if dst.shared_head else dst.heads["3"]
        for pname in ("p_core", "p_mach", "p_pair"):
            s_p, d_p = getattr(s_head.tri, pname), getattr(d_head.tri, pname)
            d_p.weight.copy_(s_p.weight[idx][:, idx])
            if d_p.bias is not None and s_p.bias is not None:
                d_p.bias.copy_(s_p.bias[idx])
        d_head.out.weight.copy_(s_head.out.weight[:, idx])
        d_head.out.bias.copy_(s_head.out.bias)

    return dst


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True, help="Trained d=64 pure_l3 checkpoint")
    p.add_argument("--widths", nargs="+", type=int, default=[16, 32])
    p.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "data/FJSP/TNNLS/SD1/10x5",
            "data/FJSP/TNNLS/SD1/30x10",
            "data/FJSP/TNNLS/SD1/40x10",
            "data/FJSP/TNNLS/BenchData/Brandimarte",
        ],
    )
    p.add_argument("--batch_size", type=int, default=100)
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg_m = dict(ckpt["cfg"]["model"])
    src = MatSchedNet(**cfg_m)
    src.load_state_dict(ckpt["model"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_fjsp_env()

    for w in args.widths:
        pruned = prune_matsched(src, target_d=w, head_dim=cfg_m.get("head_dim", 8), ff_mult=cfg_m.get("ff_mult", 2)).to(device)
        for dpath in args.datasets:
            ds, bl = load_fjsp_dataset_and_baseline(dpath)
            res = evaluate_matsched(pruned, env, ds, bl, batch_size=args.batch_size, level=3, K=cfg_m.get("K", 2), device=device)
            gap_s = f"{res['gap']:.3f}%" if res["gap"] is not None else "N/A"
            print(f"{dpath} [PostPrune d={w}|Greedy] | mk={res['makespan']:.3f} | gap={gap_s} | ms/inst={res['sec_per_inst']*1000:.3f}")


if __name__ == "__main__":
    main()
