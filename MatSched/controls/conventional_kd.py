"""Conventional knowledge distillation control: frozen pure_l3 (d=64) -> independent student (d=16 or d=32)."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

MATSCHED_DIR = Path(__file__).resolve().parents[1]
if str(MATSCHED_DIR) not in sys.path:
    sys.path.insert(0, str(MATSCHED_DIR))

from configs.matsched_fjsp import DEFAULT_CONFIG, load_fjsp_dataset_and_baseline, make_fjsp_env
from evaluate import evaluate_matsched
from model import MatSchedNet
from rollout import iter_minibatches, rollout_episodes, sample_level_policy
from train_ppo import masked_kl_div, set_seed


def train_student(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu")
    t_cfg = dict(t_ckpt["cfg"]["model"])
    teacher = MatSchedNet(**t_cfg).to(device)
    teacher.load_state_dict(t_ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    s_cfg = dict(t_cfg)
    s_cfg["dmax"] = args.student_width
    s_cfg["fixed_width"] = args.student_width
    student = MatSchedNet(**s_cfg).to(device)

    env = make_fjsp_env(num_jobs=args.num_jobs, num_machines=args.num_machines, sd1=(args.dataset == "SD1"), max_processing_time=20 if args.dataset == "SD1" else 99)
    env_val = make_fjsp_env(num_jobs=args.num_jobs, num_machines=args.num_machines, sd1=(args.dataset == "SD1"), max_processing_time=20 if args.dataset == "SD1" else 99)
    val_data, val_ref = load_fjsp_dataset_and_baseline(args.val_path)

    opt = torch.optim.Adam(student.parameters(), lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.iters, 1), eta_min=args.lr_min)
    amp_enabled = device.type == "cuda"

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")

    print(f"Conventional KD: teacher(d={t_cfg['dmax']}) -> independent student(d={args.student_width}), iters={args.iters}")

    for it in range(1, args.iters + 1):
        t0 = time.perf_counter()
        # Collect on-policy teacher states + student DAgger states (50 + 8 episodes, matching MatSched KD)
        buf_t, mk_t = rollout_episodes(
            model=teacher,
            env=env,
            num_episodes=50,
            batch_size=args.batch_size,
            policy_fn=lambda inp: sample_level_policy(teacher, inp, level=3, greedy=False),
            K=t_cfg.get("K", 2),
            device=device,
            use_bf16=amp_enabled,
        )
        buf_s, _ = rollout_episodes(
            model=student,
            env=env,
            num_episodes=8,
            batch_size=args.batch_size,
            policy_fn=lambda inp: sample_level_policy(student, inp, level=3, greedy=False),
            K=s_cfg.get("K", 2),
            device=device,
            use_bf16=amp_enabled,
        )

        student.train()
        kl_sum, n_mb = 0.0, 0
        for _ in range(4):
            for buf, w in ((buf_t, 1.0), (buf_s, 0.1)):
                for mb in iter_minibatches(buf, 1024, shuffle=True, device=device):
                    opt.zero_grad(set_to_none=True)
                    inp = mb["inp"]
                    elig_flat = inp["elig"].flatten(1)
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                            t_logp, _ = teacher(inp, level=3)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        s_logp, _ = student(inp, level=3)
                        loss = w * masked_kl_div(t_logp, s_logp, elig_flat)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()
                    kl_sum += float(loss.item())
                    n_mb += 1

        sched.step()
        if it % 25 == 0 or it == 1:
            print(f"Iter {it:4d}/{args.iters} | teacher_mk={mk_t.mean():.2f} | kl={kl_sum/max(n_mb,1):.4f} | dt={time.perf_counter()-t0:.2f}s")
        if it % 25 == 0 or it == args.iters:
            res = evaluate_matsched(student, env_val, val_data, val_ref, batch_size=100, level=3, K=s_cfg.get("K", 2), device=device)
            score = res["gap"] if res["gap"] is not None else res["makespan"]
            print(f"  [VAL @ iter {it}] avg_mk={res['makespan']:.3f}")
            if score < best_score:
                best_score = score
                cfg_save = {"env": dict(DEFAULT_CONFIG["env"]), "model": s_cfg}
                torch.save({"model": student.state_dict(), "cfg": cfg_save, "iter": it}, save_dir / "best.pt")

    cfg_save = {"env": dict(DEFAULT_CONFIG["env"]), "model": s_cfg}
    torch.save({"model": student.state_dict(), "cfg": cfg_save, "iter": args.iters}, save_dir / "last.pt")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_ckpt", type=str, required=True)
    p.add_argument("--student_width", type=int, required=True, choices=[16, 32])
    p.add_argument("--dataset", choices=["SD1", "SD2"], default="SD1")
    p.add_argument("--num_jobs", type=int, default=10)
    p.add_argument("--num_machines", type=int, default=5)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lr_min", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--val_path", type=str, default="data/FJSP/TNNLS/data_train_vali/SD1/10x5")
    p.add_argument("--save_dir", type=str, required=True)
    train_student(p.parse_args())


if __name__ == "__main__":
    main()
