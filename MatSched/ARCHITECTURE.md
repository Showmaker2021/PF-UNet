# MatSched-Net Architecture Overview (For Figure 1 Illustration)

> **Scope:** Clean, Router-free **Multi-Capacity Matryoshka Policy** ($\pi^{(1)}, \pi^{(2)}, \pi^{(3)}$) matching the exact implementation in `MatSched/model.py`, `MatSched/nested.py`, and `MatSched/adapter.py`.

---

## High-Level Story (3 Panels for Figure 1)

Figure 1 should tell a clean, 3-part visual story from left to right (or top-to-bottom):
1. **Panel (a) — Layered 3-Ring State Representation:** How an FJSP dispatching state $s_t$ is organized around the current decision.
2. **Panel (b) — Shared Nested Backbone & Bidirectional Core ($L = 2$ Layers):** How information flows inward from Outer/Middle rings to the Core, and exchanges bidirectionally between Jobs, Machines, and Pairs, while all weights are nested as prefixes ($d_1=32 \prec d_2=64 \prec d_3=128$).
3. **Panel (c) — Joint Training & Multi-Capacity Deployment:** How $\pi^{(3)}$ is trained with RL (PPO / REINFORCE) while teaching $\pi^{(1)}, \pi^{(2)}$ via Inner-Model Prefix Distillation, and how a single checkpoint deploys any fixed tier $q \in \{1, 2, 3\}$ at test time.

---

## Panel (a): Layered 3-Ring State Representation

At decision step $t$, each active job $j \in \mathcal{J}_t$ has an ordered sequence of remaining operations $o_j^{(0)}, o_j^{(1)}, \dots$:

| Ring | What is inside | Token Count | Max Channel Width $\omega_\varrho$ | Active in Levels |
| :--- | :--- | :---: | :---: | :---: |
| **Core Ring** | • **Job tokens** $c_j$ (head op $o_j^{(0)}$)<br>• **Machine tokens** $u_k$<br>• **Feasible Pair tokens** $e_{jk}$ for $(o_j^{(0)}, M_k)$ | $J_t$ jobs<br>$m$ machines<br>$\le J_t m$ pairs | $\omega_{\text{core}} = 128$ | Level 1, 2, 3 |
| **Middle Ring** | • **Near-future ops** $o_j^{(1)}, \dots, o_j^{(K)}$ ($K=2$) | $J_t \times K$ | $\omega_{\text{mid}} = 64$ | Level 2, 3 *(absent in Level 1)* |
| **Outer Ring** | • **Compressed tail** $w_j$ summarizing $T_j = \{o_j^{(\ell)} : \ell > K\}$ | $J_t$ (1 per job) | $\omega_{\text{out}} = 32$ | Level 1, 2, 3 |

### Outer Ring Set Encoder (DeepSets)
All distant operations $o \in T_j$ of job $j$ are compressed into **one permutation-invariant vector** $w_j$ using mean + max pooling:
$$w_j = W_{\text{sum}}\!\left(\frac{1}{|T_j|}\sum_{o \in T_j}\phi(x_o)\right) + W_{\text{max}}\!\left(\max_{o \in T_j}\phi(x_o)\right)$$
*(If $T_j = \emptyset$, $w_j = \mathbf{0}$.)*

---

## Panel (b): Shared Nested Backbone & Layer Flow ($L = 2$ Layers)

### 1. Nested Prefix Parameterization (Matryoshka Dolls)
One single weight checkpoint stores parameters at $d_{\max} = 128$. Three sub-networks share weights by taking leading channel prefixes:

| Policy | Level $q$ | Width $d_q$ | Attention Heads $H_q$ (`head_dim = 16`) | FFN Hidden Width ($2 d_q$) | Rings Used | Action Head |
| :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| $\pi^{(1)}$ | $q=1$ | **32** | $2$ | $64$ | Core ($32$), Outer ($32$) | $\text{Head}^{(1)}$ |
| $\pi^{(2)}$ | $q=2$ | **64** | $4$ | $128$ | Core ($64$), Middle ($64$), Outer ($32$) | $\text{Head}^{(2)}$ |
| $\pi^{(3)}$ | $q=3$ | **128** | $8$ | $256$ | Core ($128$), Middle ($64$), Outer ($32$) | $\text{Head}^{(3)}$ |

> **Visual cue for drawing:** Draw 3 nested concentric boxes/dolls ($32 \subset 64 \subset 128$) inside the backbone, plus a **Ring Channel Mask** showing that Middle is capped at 64 ch and Outer is capped at 32 ch (zero-padded above $\omega_\varrho$ when interacting with Core).

### 2. Inside Each Block ($L = 2$ Layers, Pre-RMSNorm + Residual)
Each layer executes in **two stages**:

**Stage 1 — Inward Flow (Outer $\rightarrow$ Middle $\rightarrow$ Core):**
- **If $q \ge 2$ (Levels 2 & 3):**
  1. Middle tokens of job $j$ attend locally to $\{g_{j\ell'}, w_j, c_j\}$ (at width $\min(d_q, 64)$).
  2. Job core token $c_j$ aggregates from its Middle & Outer tokens:
     $$c_j \leftarrow c_j + \text{Att}\big(c_j;\; \{g_{j\ell}\}_{\ell=1}^K \cup \{w_j\}\big)$$
- **If $q = 1$ (Level 1, no Middle ring):**
  - Outer token $w_j$ is projected linearly into $c_j$:
    $$c_j \leftarrow c_j + W_{\text{out}} w_j$$

**Stage 2 — Bidirectional Core (Job $\leftrightarrow$ Pair $\leftrightarrow$ Machine):**
1. **Job & Machine $\rightarrow$ Pair:**
   $$e_{jk} \leftarrow e_{jk} + \text{PairMLP}([c_j \,\|\, u_k \,\|\, e_{jk}])$$
2. **Pair $\rightarrow$ Job (Core):**
   $$c_j \leftarrow c_j + \text{Att}\big(c_j;\; \{e_{jk}\}_{k \in \mathcal{M}_{o_j^{(0)}}}\big)$$
3. **Pair $\rightarrow$ Machine (M2O Feedback):**
   $$u_k \leftarrow u_k + \text{Att}\big(u_k;\; \{e_{jk}\}_{j \in \mathcal{J}_k} \cup \{u_k\}\big)$$
4. **Job–Job Context + Stream FFNs:**
   - Optional Job self-attention: $c_j \leftarrow c_j + \text{Att}(c_j; \{c_{j'}\}_{j' \in \mathcal{J}_t})$.
   - Per-stream FFN (`ff_mult = 2`, GELU) + strict ring channel mask.

*(Note: Attention layers include a learnable **null key–value pair** so softmax stays well-defined when a job finishes or a machine has no eligible head operation.)*

### 3. Level-Specific Policy Head & Critic
- **Action Score (at chosen level $q$):**
  $$z_{jk}^{(q)} = \text{Head}^{(q)}([c_j \,\|\, u_k \,\|\, e_{jk}]), \qquad \pi^{(q)}(j, k \mid s_t) = \text{softmax}_{(j',k')\in \mathcal{A}_t}\!\big(z_{j'k'}^{(q)}\big)$$
- **Value Head (Training only, $\pi^{(3)}$ only):** Mean-pools active $c_j$ and $u_k$ to output scalar $V(s_t)$.

---

## Panel (c): Training & Multi-Capacity Deployment

### Training (Joint RL + Inner-Model Prefix Distillation)
1. **Rollout:** Only the full-capacity policy $\pi^{(3)}$ interacts with the environment to collect trajectories.
2. **Objective on every minibatch:**
   $$\mathcal{L}(\theta) = \mathcal{L}_{\text{RL}}\!\big(\pi^{(3)}\big) + \mathbb{I}[i \ge T_{\text{kd}}] \sum_{q=1}^{2} \beta_q \, \mathbb{E}_s\!\Big[\mathrm{KL}\big(\mathrm{sg}[\pi^{(3)}(\cdot \mid s)] \;\|\; \pi^{(q)}(\cdot \mid s)\big)\Big]$$
   - $\mathcal{L}_{\text{RL}}$: PPO (FJSP / FFSP) or REINFORCE (JSSP).
   - Warm-up: $T_{\text{kd}} = 100$ iterations; distillation weights $\beta_1 = 0.015$, $\beta_2 = 0.02$.
   - **Key takeaway:** $\pi^{(3)}$ teaches $\pi^{(1)}$ and $\pi^{(2)}$ inside the **same shared weights** — no separate teacher checkpoint, and prefix sharing acts as structural regularization that boosts $\pi^{(3)}$'s own OOD generalization.

### Inference (Fixed-Capacity Multi-Tier Deployment)
- **No dynamic router / no per-step switching.**
- Before running an episode, the user picks a single tier $q \in \{1, 2, 3\}$ from the **single saved checkpoint** according to their compute/quality budget:
  - $q=1$ ($d=32$): Ultra-compact / edge tier
  - $q=2$ ($d=64$): Balanced tier
  - $q=3$ ($d=128$): Maximum-quality SOTA tier

---

## Structural Diagram Reference (Mermaid)

```mermaid
flowchart LR
    subgraph State["(a) Layered 3-Ring State s_t"]
        OR["Outer Ring (w <= 32)<br/>DeepSets Tail: Mean + Max Pool"]
        MR["Middle Ring (w <= 64)<br/>Next K=2 Ops per Job (q >= 2)"]
        CR["Core Ring (w <= 128)<br/>Head Job c_j, Machine u_k, Pair e_jk"]
        OR -->|"Inward (q=1 direct / q>=2 via Mid)"| MR --> CR
    end

    subgraph Core["(b) Bidirectional Core x L=2 Layers (Nested d = 32 / 64 / 128)"]
        P["Pair MLP<br/>[c_j || u_k || e_jk] -> e_jk"]
        C["Job Update<br/>c_j <- Att(c_j; {e_jk})"]
        M["Machine Update (M2O)<br/>u_k <- Att(u_k; {e_jk}, u_k)"]
        P --> C
        P --> M
        C -->|"Next Layer"| P
        M -->|"Next Layer"| P
    end

    subgraph Head["(c) Prefix Heads & Training"]
        H1["Head (1): d=32 -> pi^(1)"]
        H2["Head (2): d=64 -> pi^(2)"]
        H3["Head (3): d=128 -> pi^(3) + Value V(s_t)"]
        KD["Inner-Model Prefix Distillation<br/>sg[pi^(3)] --KL--> pi^(1), pi^(2)"]
        H3 -.-> KD
        KD -.-> H1
        KD -.-> H2
    end

    CR --> P
    Core --> H1
    Core --> H2
    Core --> H3
```
