"""Synchronous batched rollout and GAE/REINFORCE buffer for MatSched-Net."""

from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.distributions import Categorical

from adapter import build_inputs, collate_inputs, move_inputs_to, select_rows, to_env_action


def sample_level_policy(model, inp: Dict[str, object], level: int = 3, greedy: bool = False):
    """Sample or greedily select an action at a fixed MatSched-Net level."""
    logp, value = model(inp, level=level)
    probs = logp.exp()
    if greedy:
        action_flat = probs.argmax(dim=-1)
    else:
        action_flat = Categorical(probs=probs).sample()
    action_logp = logp.gather(1, action_flat.unsqueeze(1)).squeeze(1)
    return action_flat, action_logp, value


@torch.no_grad()
def rollout_episodes(
    model,
    env,
    num_episodes: int,
    batch_size: int,
    policy_fn: Callable[[Dict[str, object]], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    device: Optional[torch.device | str] = None,
    use_bf16: bool = True,
    algo: str = "ppo",
    gamma: float = 1.0,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Run `num_episodes` generated episodes synchronously and return flattened transition dict."""
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    model.eval()

    all_inp_chunks: List[Dict[str, object]] = []
    all_actions: List[torch.Tensor] = []
    all_logps: List[torch.Tensor] = []
    all_vals: List[torch.Tensor] = []
    all_advs: List[torch.Tensor] = []
    all_rets: List[torch.Tensor] = []
    all_makespans: List[np.ndarray] = []

    amp_enabled = use_bf16 and device.type == "cuda"

    done_eps = 0
    while done_eps < num_episodes:
        bs = min(batch_size, num_episodes - done_eps)
        env.generate_data(bs)
        env.reset_state()

        step_inps: List[Dict[str, object]] = []
        step_actions: List[torch.Tensor] = []
        step_logps: List[torch.Tensor] = []
        step_values: List[torch.Tensor] = []
        step_rewards: List[torch.Tensor] = []

        done = False
        while not done:
            inp_gpu = build_inputs(env, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                act_flat, logp, value = policy_fn(inp_gpu)

            M = inp_gpu["elig"].shape[2]
            sel_job = act_flat // M
            sel_mach = act_flat % M
            env_action = to_env_action(sel_job, sel_mach, inp_gpu["head_row"])

            state, reward, done = env.step(env_action)
            scaler_np = inp_gpu["scaler"].detach().cpu().numpy()
            reward_scaled = torch.as_tensor(reward / scaler_np, dtype=torch.float32)

            step_inps.append(move_inputs_to(inp_gpu, "cpu"))
            step_actions.append(act_flat.detach().cpu())
            step_logps.append(logp.detach().float().cpu())
            step_values.append(
                value.detach().float().cpu() if value is not None else torch.zeros(bs, dtype=torch.float32)
            )
            step_rewards.append(reward_scaled)

        makespans = state.finish_time.max(axis=1).max(axis=1)
        all_makespans.append(makespans)

        rewards_bt = torch.stack(step_rewards, dim=1)
        values_bt = torch.stack(step_values, dim=1)
        if algo == "reinforce":
            ret_bt = compute_discounted_returns(rewards_bt, gamma=gamma)
            adv_bt = ret_bt - ret_bt.mean(dim=0, keepdim=True)
        else:
            adv_bt, ret_bt = compute_gae(rewards_bt, values_bt, gamma=gamma, lam=0.98)

        for t in range(len(step_inps)):
            all_inp_chunks.append(step_inps[t])
            all_actions.append(step_actions[t])
            all_logps.append(step_logps[t])
            all_vals.append(values_bt[:, t])
            all_advs.append(adv_bt[:, t])
            all_rets.append(ret_bt[:, t])

        done_eps += bs

    merged_inp = collate_inputs(all_inp_chunks)
    flat_adv = torch.cat(all_advs, dim=0)
    if algo != "reinforce":
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

    buffer = {
        "inp": merged_inp,
        "action": torch.cat(all_actions, dim=0),
        "old_logp": torch.cat(all_logps, dim=0),
        "old_val": torch.cat(all_vals, dim=0),
        "adv": flat_adv,
        "ret": torch.cat(all_rets, dim=0),
    }
    return buffer, np.concatenate(all_makespans, axis=0)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.98,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation on (B, T) tensors."""
    B, T = rewards.shape
    next_vals = torch.cat([values[:, 1:], torch.zeros((B, 1), dtype=values.dtype)], dim=1)
    deltas = rewards + gamma * next_vals - values

    advantages = torch.zeros_like(rewards)
    gae = torch.zeros((B,), dtype=rewards.dtype)
    for t in reversed(range(T)):
        gae = deltas[:, t] + gamma * lam * gae
        advantages[:, t] = gae

    return advantages, advantages + values


def compute_discounted_returns(rewards: torch.Tensor, gamma: float = 0.99) -> torch.Tensor:
    """Compute discounted returns on (B, T) tensor."""
    returns = torch.zeros_like(rewards)
    g = torch.zeros((rewards.shape[0],), dtype=rewards.dtype)
    for t in reversed(range(rewards.shape[1])):
        g = rewards[:, t] + gamma * g
        returns[:, t] = g
    return returns


def iter_minibatches(
    buffer: Dict[str, object],
    minibatch_size: int,
    shuffle: bool = True,
    device: Optional[torch.device | str] = None,
) -> Iterator[Dict[str, object]]:
    """Yield shuffled minibatches moved to `device`."""
    n = buffer["action"].shape[0]
    perm = torch.randperm(n) if shuffle else torch.arange(n)
    for start in range(0, n, minibatch_size):
        idx = perm[start : start + minibatch_size]
        inp_mb = select_rows(buffer["inp"], idx)
        if device is not None:
            inp_mb = move_inputs_to(inp_mb, device)
        yield {
            "inp": inp_mb,
            "action": buffer["action"][idx].to(device) if device else buffer["action"][idx],
            "old_logp": buffer["old_logp"][idx].to(device) if device else buffer["old_logp"][idx],
            "old_val": buffer["old_val"][idx].to(device) if device else buffer["old_val"][idx],
            "adv": buffer["adv"][idx].to(device) if device else buffer["adv"][idx],
            "ret": buffer["ret"][idx].to(device) if device else buffer["ret"][idx],
        }
