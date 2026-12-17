"""Environments, dataset loaders and default hyper-parameters for MatSched-Net.

Everything here is self-contained: the FJSP / JSSP / FFSP simulators come from the shared
``envs/`` package at the repository root, and the dataset parsers live in this file, so
MatSched-Net does not depend on the ReSched baseline code under ``baselines/``.

Paths passed to the loaders may be absolute or relative to the repository root
(e.g. ``data/FJSP/TNNLS/SD1/10x5``); the current working directory does not matter.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ENVS_DIR = REPO_ROOT / "envs"
RESCHED_PPO_DIR = REPO_ROOT / "baselines" / "resched_ppo"
RESCHED_REINFORCE_DIR = REPO_ROOT / "baselines" / "resched_reinforce"


def _ensure_envs_on_path() -> None:
    envs_str = str(ENVS_DIR)
    if envs_str not in sys.path:
        sys.path.insert(0, envs_str)


def ensure_resched_on_path() -> None:
    """Make the ReSched baseline modules (``SchedulingModel`` etc.) importable.

    Only needed by code that compares against ReSched (``evaluate.py --mode resched`` and
    ``controls/multiwidth_resched.py``). ``envs/`` stays first on ``sys.path`` so the shared
    simulator is used for both models.
    """
    _ensure_envs_on_path()
    ppo_str = str(RESCHED_PPO_DIR)
    if ppo_str not in sys.path:
        sys.path.append(ppo_str)


# ----------------------------------------------------------------------------------------------
# Environments
# ----------------------------------------------------------------------------------------------
def make_fjsp_env(num_jobs: int = 10, num_machines: int = 5, sd1: bool = True, max_processing_time: int = 20):
    """Instantiate the FJSP environment."""
    _ensure_envs_on_path()
    from SchedulingEnvironment import FJSPEnv

    gen_params = {
        "num_jobs": num_jobs,
        "num_machines": num_machines,
        "max_processing_time": max_processing_time,
    }
    return FJSPEnv(generator_params=gen_params, sd1=sd1)


def make_jssp_env(
    num_jobs: int = 10,
    num_machines: int = 10,
    min_processing_time: int = 1,
    max_processing_time: int = 99,
):
    """Instantiate the JSSP environment."""
    _ensure_envs_on_path()
    from SchedulingEnvironment import JSSPEnv

    gen_params = {
        "num_jobs": num_jobs,
        "num_machines": num_machines,
        "min_processing_time": min_processing_time,
        "max_processing_time": max_processing_time,
    }
    return JSSPEnv(generator_params=gen_params)


def make_ffsp_env(
    num_jobs: int = 20,
    num_machines: int = 12,
    num_stages: int = 3,
    min_processing_time: int = 2,
    max_processing_time: int = 9,
):
    """Instantiate the FFSP environment (MatNet-style 3 stages x 4 machines)."""
    _ensure_envs_on_path()
    from SchedulingEnvironment import FFSPEnv

    gen_params = {
        "num_jobs": num_jobs,
        "num_machines": num_machines,
        "num_stages": num_stages,
        "min_processing_time": min_processing_time,
        "max_processing_time": max_processing_time,
        "resource_flexibility": True,
        "machine_cnt_list": [4, 4, 4],
        "machine_flexibility": False,
    }
    return FFSPEnv(generator_params=gen_params)


# ----------------------------------------------------------------------------------------------
# Dataset loaders. Each returns (dataset, baseline): `dataset` is the tuple of per-shape-group
# lists (instance_num, job_idx, operation_idx, duration, dependency_on, dependency_oj) that
# `env.load_data` consumes, and `baseline` the per-instance reference makespans (or None).
# ----------------------------------------------------------------------------------------------

def _text_to_matrix(text):
    n_j = int(re.findall(r"\d+\.?\d*", text[0])[0])
    n_m = int(re.findall(r"\d+\.?\d*", text[0])[1])
    job_length = np.zeros(n_j, dtype="int32")
    op_pt = []
    for i in range(n_j):
        content = np.array([int(s) for s in re.findall(r"\d+\.?\d*", text[i + 1])])
        job_length[i] = content[0]
        idx = 1
        for _ in range(content[0]):
            op_pt_row = np.zeros(n_m, dtype="int32")
            mch_num = content[idx]
            next_idx = idx + 2 * mch_num + 1
            for k in range(mch_num):
                mch_idx = content[idx + 2 * k + 1]
                pt = content[idx + 2 * k + 2]
                op_pt_row[mch_idx - 1] = pt
            idx = next_idx
            op_pt.append(op_pt_row)
    return job_length, np.array(op_pt)


def _load_data_from_sd_files(directory: str):
    if not os.path.exists(directory):
        return [], []
    dataset_job_length = []
    dataset_op_pt = []
    for root, _, files in os.walk(directory):
        files.sort(key=lambda s: int(re.findall(r"\d+", s)[0]))
        files.sort(key=lambda s: int(re.findall(r"\d+", s)[-1]))
        for f in files:
            with open(os.path.join(root, f), "r") as fh:
                job_length, op_pt = _text_to_matrix(fh.readlines())
            dataset_job_length.append(job_length)
            dataset_op_pt.append(op_pt)
    return dataset_job_length, dataset_op_pt


def _assign_group_ids(array_list):
    shape_to_id = {}
    group_ids = []
    current_id = 0
    for arr in array_list:
        shape = arr.shape
        if shape not in shape_to_id:
            shape_to_id[shape] = current_id
            current_id += 1
        group_ids.append(shape_to_id[shape])
    return group_ids


def _group_and_batch_by_idx(group_idx, *lists):
    grouped = [defaultdict(list) for _ in lists]
    for i, gid in enumerate(group_idx):
        for var_list, grouped_dict in zip(lists, grouped):
            grouped_dict[gid].append(var_list[i])
    batched_result = []
    for g in grouped:
        batched_result.append([np.stack(g[gid], axis=0) for gid in sorted(g.keys())])
    return batched_result


def _load_data_from_sd(data_path: str):
    data1, data2 = _load_data_from_sd_files(data_path)
    temp_job_idx, temp_operation_idx, temp_duration, temp_dependency, temp_connection = [], [], [], [], []
    for num_op_per_job, pt in zip(data1, data2):
        job_id = np.concatenate([np.full(value, idx) for idx, value in enumerate(num_op_per_job)])
        operation_id = np.concatenate([np.arange(value) for value in num_op_per_job])
        n_ops = sum(num_op_per_job)
        dep_on = np.zeros((n_ops, n_ops), dtype=np.bool_)
        dep_oj = np.zeros((n_ops, n_ops), dtype=np.bool_)
        job_count = -1
        for idx in range(len(operation_id)):
            if operation_id[idx] != 0:
                dep_from = idx - 1
                dep_to = idx
                dep_on[dep_from, dep_to] = True
                num2end = num_op_per_job[job_count] - operation_id[idx]
                dep_oj[dep_from, dep_to : (dep_to + num2end)] = True
            else:
                job_count += 1
        temp_job_idx.append(job_id)
        temp_operation_idx.append(operation_id)
        temp_duration.append(pt)
        temp_dependency.append(dep_on)
        temp_connection.append(dep_oj)

    group_idx = _assign_group_ids(temp_duration)
    job_idx, operation_idx, duration, dependency_on, dependency_oj = _group_and_batch_by_idx(
        group_idx, temp_job_idx, temp_operation_idx, temp_duration, temp_dependency, temp_connection
    )
    instance_size = [len(job) for job in job_idx]
    return instance_size, job_idx, operation_idx, duration, dependency_on, dependency_oj


def _get_fjsp_benchmark_name(d_path: str) -> str | None:
    for name in ("Brandimarte", "Hurink_rdata", "Hurink_edata", "Hurink_vdata"):
        if name in d_path:
            return name
    return None


def load_fjsp_dataset_and_baseline(rel_data_path: str) -> tuple[Any, Any]:
    """Load FJSP dataset and OR-Tools/UB baseline relative to REPO_ROOT."""
    abs_path = Path(rel_data_path) if os.path.isabs(rel_data_path) else (REPO_ROOT / rel_data_path).resolve()
    dataset = _load_data_from_sd(str(abs_path))

    rel_str = str(abs_path)
    if "BenchData" in rel_str:
        bname = _get_fjsp_benchmark_name(rel_str)
        sol_csv = REPO_ROOT / "data" / "FJSP" / "TNNLS" / "BenchData" / "BenchDataSolution.csv"
        if bname and sol_csv.exists():
            bench_data = pd.read_csv(sol_csv)
            baseline = bench_data.loc[bench_data["benchname"] == bname, "ub"].values
        else:
            baseline = None
    elif "data_train_vali" in rel_str:
        baseline = None
    else:
        source, data_name = abs_path.parent.name, abs_path.name
        or_path = REPO_ROOT / "data" / "FJSP" / "TNNLS" / "or_solution" / source / f"solution_{data_name}.npy"
        baseline = np.load(or_path)[:, 0] if or_path.exists() else None

    return dataset, baseline


_JSSP_BENCHMARK_MAKESPANS = {
    "tai15x15": [1231, 1244, 1218, 1175, 1224, 1238, 1227, 1217, 1274, 1241],
    "tai20x15": [1357, 1367, 1342, 1345, 1339, 1360, 1462, 1396, 1332, 1348],
    "tai20x20": [1642, 1600, 1557, 1644, 1595, 1645, 1680, 1603, 1625, 1584],
    "tai30x15": [1764, 1784, 1791, 1828, 2007, 1819, 1771, 1673, 1795, 1670],
    "tai30x20": [2006, 1939, 1846, 1979, 2000, 2006, 1889, 1937, 1960, 1923],
    "tai50x15": [2760, 2756, 2717, 2839, 2679, 2781, 2943, 2885, 2655, 2723],
    "tai50x20": [2868, 2869, 2755, 2702, 2725, 2845, 2825, 2784, 3071, 2995],
    "tai100x20": [5464, 5181, 5568, 5339, 5392, 5342, 5436, 5394, 5358, 5183],
    "dmu20x15": [2563, 2706, 2731, 2669, 2749, 3248, 3390, 3441, 3475, 3266],
    "dmu20x20": [3244, 3046, 3188, 3092, 2984, 4035, 3939, 3763, 3706, 3729],
    "dmu30x15": [3430, 3492, 3681, 3394, 3343, 4156, 4297, 4378, 4361, 4258],
    "dmu30x20": [3750, 3812, 3844, 3764, 3699, 4939, 4647, 4701, 4607, 4721],
    "dmu40x15": [4380, 4725, 4668, 4648, 4164, 5169, 5247, 5312, 5226, 5173],
    "dmu40x20": [4647, 4848, 4692, 4691, 4732, 5701, 5779, 5763, 5688, 5868],
    "dmu50x15": [5640, 5927, 5728, 5385, 5635, 6207, 6463, 6136, 6196, 6189],
    "dmu50x20": [5621, 5851, 5713, 5747, 5577, 6718, 6747, 6755, 6910, 6634],
}


def load_jssp_dataset_and_baseline(rel_data_path: str) -> tuple[Any, Any]:
    """Load JSSP dataset (.npy) and UB baseline."""
    abs_path = Path(rel_data_path) if os.path.isabs(rel_data_path) else (REPO_ROOT / rel_data_path).resolve()
    ori_data = np.load(abs_path)
    instance_size = ori_data.shape[0]
    num_job = ori_data.shape[2]
    num_operation = ori_data.shape[3]
    num_machine = num_operation

    duration_value = ori_data[:, 0, :, :].reshape(instance_size, -1)
    machine_connection = ori_data[:, 1, :, :].reshape(instance_size, -1) - 1
    duration = np.zeros((instance_size, num_job * num_operation, num_machine), dtype=np.float32)
    duration[np.arange(instance_size)[:, None], np.arange(num_job * num_operation)[None, :], machine_connection] = (
        duration_value
    )

    job_id = np.repeat(np.arange(num_job), num_operation)
    operation_id = np.tile(np.arange(num_operation), num_job)
    n_ops = num_job * num_operation
    dep_on = np.zeros((n_ops, n_ops), dtype=bool)
    dep_oj = np.zeros((n_ops, n_ops), dtype=bool)
    for idx in range(n_ops):
        if operation_id[idx] != 0:
            dep_from = idx - 1
            dep_to = idx
            dep_on[dep_from, dep_to] = True
            num2end = num_operation - operation_id[idx]
            dep_oj[dep_from, dep_to : (dep_to + num2end)] = True

    job_idx = job_id[None, :].repeat(instance_size, axis=0)
    operation_idx = operation_id[None, :].repeat(instance_size, axis=0)
    dependency_on = dep_on[None, :, :].repeat(instance_size, axis=0)
    dependency_oj = dep_oj[None, :, :].repeat(instance_size, axis=0)
    dataset = ([instance_size], [job_idx], [operation_idx], [duration], [dependency_on], [dependency_oj])

    arr = _JSSP_BENCHMARK_MAKESPANS.get(abs_path.stem)
    baseline = np.array(arr, dtype=np.int64) if arr is not None else None
    return dataset, baseline


def load_ffsp_dataset_and_baseline(rel_data_path: str, instance_num: int = 1000) -> tuple[Any, Any]:
    """Load an FFSP test set (MatNet ``.pt`` format). No reference makespans are stored for it."""
    rf_ffsp_path = RESCHED_REINFORCE_DIR / "configs" / "ffsp.py"
    spec = importlib.util.spec_from_file_location("_resched_reinforce_configs_ffsp", str(rf_ffsp_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    abs_path = Path(rel_data_path) if os.path.isabs(rel_data_path) else (REPO_ROOT / rel_data_path).resolve()
    dataset = mod.load_data_from_Matnet_files(str(abs_path), instance_num=instance_num)
    return dataset, None


# ----------------------------------------------------------------------------------------------
# Default hyper-parameters (CLI flags in train_ppo.py override these)
# ----------------------------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "env": {
        "num_jobs": 10,
        "num_machines": 5,
        "sd1": True,
        "max_processing_time": 20,
    },
    "model": {
        "dmax": 128,
        "num_layers": 3,
        "K": 2,
        "head_dim": 16,
        "ff_mult": 2,
        "use_m2o": True,
        "use_mid_out": True,
        "use_cc": True,
        "use_pair_ffn": False,
        "use_out_ffn": False,
        "shared_head": False,
        "fixed_width": None,
    },
    "ppo": {
        "gamma": 1.0,
        "gae_lambda": 0.98,
        "clip_range": 0.2,
        "vf_coef": 0.5,
        "entropy_coef": 0.01,
        "k_epochs": 4,
        "lr": 6e-4,
        "lr_min": 1e-4,
        "weight_decay": 1e-6,
        "grad_clip": 1.0,
        "episodes_per_iter": 32,
        "rollout_batch_size": 32,
        "minibatch_size": 1024,
        "use_bf16": True,
    },
    "kd": {
        "enabled": False,
        "mode": "kl",             # 'kl', 'pg', or 'both' (Ablation A6)
        "beta1": 0.015,
        "beta2": 0.02,
        "start_iter": 100,
        "dagger_weight": 0.10,
        "dagger_episodes": 8,
        "router_metric": "norm_entropy",
        "tau_range": (0.20, 0.70),  # (0.20, 0.70) for norm_entropy; (0.02, 0.25) for margin
    },
}
