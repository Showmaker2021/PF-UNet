# MatSched-Net Architecture

MatSched-Net is a shared multi-capacity dispatching policy network for **FJSP** and **JSSP** (`227,172` parameters). It encodes each scheduling state using compact **job**, **machine**, and **feasible-pair** tokens, processes them through a two-layer bidirectional attention backbone, and derives three nested policies $\pi^{(1)}, \pi^{(2)}, \pi^{(3)}$ from a single checkpoint.

---

## 1. Compact State Representation (`MatSched/adapter.py`)

Timing features are measured relative to $t_{\mathrm{ref}} = \min(\min_j \rho_j, \min_k a_k)$ and normalized by $p_{\max}$ (`scaler`):

- **Job tokens** $\mathbf{c}_j \in \mathbb{R}^4$:
  1. Normalized head operation release time $(\rho_j - t_{\mathrm{ref}}) / p_{\max}$
  2. Normalized minimum processing time of head operation $\min_{k \in \mathcal{M}_j} p_{jk} / p_{\max}$
  3. Remaining operation ratio $n_j / \max_{j'} n_{j'}$
  4. Log-scaled remaining workload $\log(1 + W_j / p_{\max})$
- **Machine tokens** $\mathbf{u}_k \in \mathbb{R}^4$:
  1. Normalized machine availability $(a_k - t_{\mathrm{ref}}) / p_{\max}$
  2. Active head eligibility ratio $|\mathcal{J}_k| / J$
  3. Expected remaining future load $\mathrm{fl}_k / (p_{\max} J)$
  4. Expected bottleneck future load $\mathrm{fl}_{\mathrm{bn},k} / (p_{\max} J)$ (from operations with $\le 2$ eligible machines)
- **Pair tokens** $\mathbf{e}_{jk} \in \mathbb{R}^6$ for each feasible $(j, k) \in \mathcal{A}_t$:
  1. Normalized duration $p_{jk} / p_{\max}$
  2. Relative machine efficiency $(\min_{k'} p_{jk'}) / p_{jk}$
  3. Normalized earliest start time $(\max(\rho_j, a_k) - t_{\mathrm{ref}}) / p_{\max}$
  4. Normalized earliest finish time $(\max(\rho_j, a_k) + p_{jk} - t_{\mathrm{ref}}) / p_{\max}$
  5. Normalized machine-minus-job slack $(a_k - \rho_j) / p_{\max}$
  6. Next-operation lookahead duration on the same machine $d_{\mathrm{next}}(j, k) / p_{\max}$

---

## 2. Nested Prefix Parameterization (`MatSched/nested.py`)

Three capacity levels $q \in \{1, 2, 3\}$ share one set of weights stored at $d_3 = d_{\max} = 64$:
- **Widths:** $(d_1, d_2, d_3) = (16, 32, 64)$
- **Attention:** fixed `head_dim = 8`, giving $(H_1, H_2, H_3) = (2, 4, 8)$ heads
- **Feed-forward width:** $2 d_q$ (GELU)
- **Prefix slicing:** every linear map at level $q$ uses the leading block $\mathbf{W}_{[1..d_q],[1..d_q]}$ and $\mathbf{b}_{[1..d_q]}$, yielding $\theta_{[d_1]} \subset \theta_{[d_2]} \subset \theta_{[d_3]}$ and an approximate compute ratio of $1 : 4 : 16$.
- **Prefix-safe tri-linear fusion (`NTriLinear`):** projects job, machine, and pair streams separately and sums them ($\mathbf{W}_c^{(q)}\mathbf{c}_j + \mathbf{W}_u^{(q)}\mathbf{u}_k + \mathbf{W}_e^{(q)}\mathbf{e}_{jk} + \mathbf{b}^{(q)}$) instead of concatenating, keeping channel offsets aligned across widths.

---

## 3. Bidirectional Attention Backbone (`MatSched/model.py`)

Each token type is embedded to $d_q$ channels, followed by $L = 2$ `MatSchedBlock` layers with separate weights, pre-RMSNorm, and residual connections:

1. **Pair Update (`PairMLP`):** $\widetilde{\mathbf{e}}_{jk} = \mathbf{e}_{jk} + \mathrm{PairMLP}^{(q)}(\mathbf{c}_j, \mathbf{u}_k, \mathbf{e}_{jk})$
2. **Pair $\rightarrow$ Job (`O2C`):** each active job attends over its eligible pairs $\{\widetilde{\mathbf{e}}_{jk} : k \in \mathcal{M}_j\}$ (with learnable null KV).
3. **Pair $\rightarrow$ Machine (`M2O`):** each machine attends over its incident pairs $\{\widetilde{\mathbf{e}}_{jk} : j \in \mathcal{J}_k\}$ plus itself $\{\mathbf{u}_k\}$.
4. **Job $\leftrightarrow$ Job (`C2C`):** active jobs attend to each other to model global contention.
5. **FFN Refinement:** two-layer GELU FFN (`hidden = 2 d_q`) refines job and machine representations.

After $L=2$ layers, each level $q$ uses its own `PairPolicyHead` (`NTriLinear -> GELU -> Linear(d_q, 1)`) followed by masked `log_softmax` over $\mathcal{A}_t$. A level-3 value head reads mean job and machine tokens during PPO training only.

---

## 4. Training & Evaluation (`MatSched/train_ppo.py`, `MatSched/evaluate.py`)

- **RL optimization on $\pi^{(3)}$:** PPO (`gamma = 1.0`) for FJSP; REINFORCE (`gamma = 0.99`) or PPO for JSSP.
- **Inner-model prefix distillation (from iteration $T_{\mathrm{kd}}$):**
  - On-policy KL distillation $\sum_{q=1}^{2} \beta_q D_{\mathrm{KL}}(\mathrm{sg}[\pi^{(3)}] \,\|\, \pi^{(q)})$ on $\mathcal{B}_3$ ($\beta_1 = 0.015, \beta_2 = 0.02$).
  - Auxiliary mixed-capacity rollout states $\mathcal{B}_{\mathrm{mix}}$ (`mixed_rollout.py`, $\alpha_{\mathrm{dag}} = 0.1$) expose narrower prefixes to states beyond $\pi^{(3)}$'s own trajectories.
- **Evaluation:** fixed-capacity greedy (or best-of-$N$ sampling) decoding at a chosen `--level` $\in \{1, 2, 3\}$ throughout the episode, with no evaluation-time router.

---

## 5. Configuration Switches (constructor arguments, stored in every checkpoint's `cfg["model"]`)

The numbers above describe the **exp_v5** configuration (`--dmax 64 --head_dim 8 --num_layers 2 --no_mid_out`).
`MatSchedNet(**cfg["model"])` rebuilds any checkpoint, so these switches must stay accepted even when unused:

| Argument | exp_v5 value | Meaning |
| :--- | :---: | :--- |
| `dmax` | 64 | Width of $\pi^{(3)}$; levels use $d_{\max}/4,\ d_{\max}/2,\ d_{\max}$ |
| `head_dim` | 8 | Attention head size |
| `num_layers` | 2 | Backbone depth (`abl_layer1/3` ablations change it) |
| `K` | 2 | Next operations per job the adapter encodes |
| `use_mid_out` | `False` | `True` enables the earlier 3-ring encoder (middle ring + DeepSets tail); see `archive/docs/ARCHITECTURE_3RING_v1.md` |
| `use_m2o`, `use_cc` | `True` | Machine-to-operation and job-job attention (`--no_m2o`, `--no_cc` ablations) |
| `shared_head` | `False` | One policy head for all levels (slimmable control) |
| `fixed_width` | `None` | Train one standalone width (independent-model baselines) |
| `use_concat_fusion` | `False` | Concat fusion instead of `NTriLinear` (`--slimmable_concat` control) |
| `use_pair_ffn`, `use_out_ffn` | `False` | Extra FFNs (not used in exp_v5) |

Probing (analysis A1) can run the encoder at any prefix width with
`model(inp, level=3, width_override=d, head_level=h)`.
