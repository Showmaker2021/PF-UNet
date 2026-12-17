"""Train original PGMPO (DANIEL + Bit-Conditioned Policies + PGMPO Loss) with configurable trajectory budget."""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam as Optimizer
from tqdm import tqdm

PGMPO_DIR = Path(__file__).resolve().parent
REPO_ROOT = PGMPO_DIR.parents[1]
if str(PGMPO_DIR) not in sys.path:
    sys.path.insert(0, str(PGMPO_DIR))

from common_utils import sample_action, setup_seed, strToSuffix
from data_utils import CaseGenerator, SD2_instance_generator, load_data_from_files
from fjsp_env_various_op_nums import FJSPEnvForVariousOpNums
from model.main_model import DANIEL as Model
from params import configs


def load_or_baseline(data_source: str, data_name: str) -> np.ndarray | None:
    or_path = REPO_ROOT / "data" / "FJSP" / "TNNLS" / "or_solution" / data_source / f"solution_{data_name}.npy"
    if or_path.exists():
        return np.load(or_path)[:, 0]
    return None


@torch.no_grad()
def evaluate_on_val(model, env, val_data, val_ref, bit_vectors, sample_times: int = 20, max_inst: int = 20, device: torch.device = torch.device("cuda")) -> tuple[float, float | None]:
    model.eval()
    num = bit_vectors.size(0)
    idx = torch.randperm(num, device=device)[:sample_times] if sample_times <= num else torch.randint(num, (sample_times,), device=device)
    z_eval = bit_vectors[idx]

    n_eval = min(max_inst, len(val_data[0]))
    scores = []
    for j_len, op_pt in zip(val_data[0][:n_eval], val_data[1][:n_eval]):
        j_rep = [j_len for _ in range(sample_times)]
        op_rep = [op_pt for _ in range(sample_times)]
        state = env.set_initial_data(j_rep, op_rep)
        while True:
            pi = model(
                fea_j=state.fea_j_tensor,
                op_mask=state.op_mask_tensor,
                candidate=state.candidate_tensor,
                fea_m=state.fea_m_tensor,
                mch_mask=state.mch_mask_tensor,
                comp_idx=state.comp_idx_tensor,
                dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                fea_pairs=state.fea_pairs_tensor,
                bit_vector=z_eval,
            )
            action_envs, _ = sample_action(pi)
            state, _, done = env.step(actions=action_envs.cpu().numpy())
            if done.all():
                break
        scores.append(float(np.min(env.current_makespan)))

    scores_arr = np.array(scores)
    ref_slice = val_ref[:n_eval] if val_ref is not None else None
    gap = float(np.mean((scores_arr / ref_slice - 1.0) * 100.0)) if ref_slice is not None else None
    return float(scores_arr.mean()), gap


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
    device = torch.device(configs.device if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.set_default_tensor_type("torch.cuda.FloatTensor")
    else:
        torch.set_default_tensor_type("torch.FloatTensor")

    setup_seed(configs.seed_train)

    n_j = configs.n_j
    n_m = configs.n_m
    op_min = int(0.8 * n_m)
    op_max = int(1.2 * n_m)
    data_source = configs.data_source
    data_name = f"{n_j}x{n_m}" if data_source == "SD1" else f"{n_j}x{n_m}{strToSuffix(configs.data_suffix)}"

    save_dir = PGMPO_DIR / "trained_network" / data_source
    save_dir.mkdir(parents=True, exist_ok=True)
    model_name = f"{data_name}{strToSuffix(configs.model_suffix)}"

    num_envs = configs.num_envs
    bit_dim = configs.bit_dim
    acc_step = configs.accmulation_step
    num_problems = max(1, configs.num_problems // acc_step)
    total_batch = num_problems * num_envs
    total_traj = configs.max_updates * total_batch

    val_path = REPO_ROOT / "data" / "FJSP" / "TNNLS" / data_source / data_name
    val_data = load_data_from_files(str(val_path))
    val_ref = load_or_baseline(data_source, data_name)

    env = FJSPEnvForVariousOpNums(n_j, n_m)
    env_val = FJSPEnvForVariousOpNums(n_j, n_m)
    model = Model(configs).to(device)
    optimizer = Optimizer(model.parameters(), configs.lr)

    bit_seed = torch.arange(2 ** bit_dim, device=device)
    bit_vectors = ((bit_seed.unsqueeze(1) >> torch.arange(bit_dim - 1, -1, -1, device=device)) & 1).float()
    bit_vectors_expanded = bit_vectors.repeat(num_problems, 1)

    print(
        f"Training PGMPO (DAN backbone) on {device} | {data_source} {data_name} | "
        f"C={num_envs} (bit_dim={bit_dim}), problems/update={num_problems}, acc={acc_step} -> "
        f"{total_batch} traj/update, updates={configs.max_updates} (total={total_traj:,} traj)"
    )

    best_score = float("inf")
    t_start = time.time()

    for i_update in tqdm(range(configs.max_updates), file=sys.stdout, desc="PGMPO"):
        dataset_job_length, dataset_op_pt = [], []
        for _ in range(num_problems):
            if data_source == "SD1":
                prep = [random.randint(op_min, op_max) for _ in range(n_j)]
                case = CaseGenerator(n_j, n_m, op_min, op_max, nums_ope=prep, path=str(PGMPO_DIR), flag_doc=False)
                jl, opt, _ = case.get_case()
            else:
                jl, opt, _ = SD2_instance_generator(configs)
            for _ in range(num_envs):
                dataset_job_length.append(jl)
                dataset_op_pt.append(opt)

        model.train()
        state = env.set_initial_data(dataset_job_length, dataset_op_pt)
        max_steps = int(env.max_number_of_ops)
        log_prob_buffer = torch.zeros(total_batch, max_steps, device=device)
        step_idx = 0

        while True:
            batch_idx = torch.from_numpy(~env.done_flag).to(device)
            incomplete_indices = batch_idx.nonzero(as_tuple=True)[0]
            pi_envs = model(
                fea_j=state.fea_j_tensor[batch_idx],
                op_mask=state.op_mask_tensor[batch_idx],
                candidate=state.candidate_tensor[batch_idx],
                fea_m=state.fea_m_tensor[batch_idx],
                mch_mask=state.mch_mask_tensor[batch_idx],
                comp_idx=state.comp_idx_tensor[batch_idx],
                dynamic_pair_mask=state.dynamic_pair_mask_tensor[batch_idx],
                fea_pairs=state.fea_pairs_tensor[batch_idx],
                bit_vector=bit_vectors_expanded[batch_idx],
            )
            action_envs, action_logprob_envs = sample_action(pi_envs)
            log_prob_buffer[incomplete_indices, step_idx] = action_logprob_envs
            step_idx += 1
            state, _, done = env.step(actions=action_envs.cpu().numpy())
            if done.all():
                break

        prob_list = log_prob_buffer[:, :step_idx]
        makespan = torch.from_numpy(env.current_makespan).to(device)
        makespan_2d = makespan.view(num_problems, num_envs)
        prob_list_3d = prob_list.view(num_problems, num_envs, -1)
        log_prob = prob_list_3d.sum(dim=2) / prob_list_3d.size(2)

        reward_2d = -makespan_2d
        best_idx = reward_2d.argmax(dim=1)
        anchor = reward_2d.gather(1, best_idx.unsqueeze(1))
        anchor_log_prob = log_prob.gather(1, best_idx.unsqueeze(1))
        preference = anchor > reward_2d

        eps = 1e-8
        reward_ratio = (reward_2d + eps) / anchor
        log_prob_pair = anchor_log_prob - log_prob
        pf_log = torch.log(torch.sigmoid(reward_ratio * log_prob_pair) + eps)

        mask = torch.ones_like(preference, dtype=torch.bool)
        mask.scatter_(1, best_idx.unsqueeze(1), False)
        loss_mean = -torch.mean(pf_log[mask] * preference[mask].float())

        loss = loss_mean / acc_step
        loss.backward()

        if (i_update + 1) % acc_step == 0:
            optimizer.step()
            optimizer.zero_grad()

        if (i_update + 1) % configs.save_timestep == 0 or (i_update + 1) == configs.max_updates:
            val_mk, val_gap = evaluate_on_val(
                model, env_val, val_data, val_ref, bit_vectors, sample_times=min(20, num_envs), max_inst=20, device=device
            )
            gap_s = f"{val_gap:.3f}%" if val_gap is not None else "N/A"
            tqdm.write(f"  [Update {i_update + 1}/{configs.max_updates} | traj={(i_update + 1)*total_batch:,}] loss={loss_mean.item():.4f} | val_mk={val_mk:.3f} | val_gap={gap_s}")
            metric = val_gap if val_gap is not None else val_mk
            if metric < best_score:
                best_score = metric
                torch.save(model.state_dict(), save_dir / f"{model_name}_best.pth")

    torch.save(model.state_dict(), save_dir / f"{model_name}_last.pth")
    print(f"Done in {time.time() - t_start:.1f}s. Best checkpoint saved to {save_dir / f'{model_name}_best.pth'}")


if __name__ == "__main__":
    main()
