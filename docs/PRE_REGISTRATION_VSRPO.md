# Pre-Registration: V-SRPO (Perplexity-Gated Value-Aware Pre-Query State Routing for VLA On-Policy Distillation)

> **Locked Timestamp**: `2026-12-23 09:25:00+08:00` (strictly BEFORE any Stage-1 GPU run is launched)  
> **Repository**: `https://github.com/Nana1mi/vla-srpo`  
> **Scope**: Stage-1 Tight-Budget Causal Pilot (`Task 2`, `seed = 42`, `B = 30%`, `val [30..39]`) and subsequent Stage-2 Cross-Task Generalization (`{T2, T3, T6, T9}`) & Stage-3 Multi-Seed Confirmation (`[40..49]` single-shot unlock).

---

## 1. Data Split Redline & Historical Zero-Touch Audit

All LIBERO-Long (`libero_10`) tasks have 50 official initial states `[0..49]`:
- **Training split**: `[0..29]` (30 inits)
- **Validation / Pilot / Model-Development split**: `[30..39]` (10 inits; primary evaluation `n = 40`: `T = 0.0 × 10` + `T = 1.6 × 30` + shared 640-state validation bank)
- **Locked Confirmatory Test split**: **`[40..49]`** (10 inits; **strictly 0 evaluations** until Stage-3 final frozen checkpoints are unlocked ONCE)

### Historical Touch Audit Result (Completed `2026-12-23`, Local + S17 + 5090 + LB18)
- Scanned all `config.json`, `eval.csv`, `metrics.jsonl`, and diagnostic JSONs across local repo (`vla-srpo`), local audit archives, S17 (`v2/runs/`), Company 5090 (`runs/`), and LB18 (`runs/`).
- **Finding**:
  - Legacy v1 `phase2a_t5_v1` (Task 5 only) used `eval_inits = "30-49"` — **Task 5 `[40..49]` is therefore EXCLUDED from the untouched confirmatory test suite** (retained only as an exploratory/development task if needed).
  - All v2 runs (`phase2_diag0`, `diag1`, `diag2`, `diag3`, `diag4`) strictly used `eval_inits = "30-39"` and `test_inits = ""`, with **`0` `test_final` rows** across all three servers.
  - Confirmed **strictly 0 historical touches on `[40..49]`** for our 4-task confirmatory matrix:
    - **`T2`**: `turn on the stove and put the moka pot on it` (high initial start, known baselines)
    - **`T3`**: `put the black bowl in the bottom drawer and close it` (articulated drawer, mid-low start)
    - **`T6`**: `put the white mug on the plate and put the chocolate pudding to the right of the plate` (dual-object sequential bottlenecks; tests limits of single-cutoff temporal heuristics)
    - **`T9`**: `put the yellow and white mug in the microwave and close it` (extreme 0% cold start; tests all-fail regime where Outcome-SRPO saves 0% queries)
  - *Note*: Initial student/teacher baselines across `{T2, T3, T6, T9}` will be re-measured under one unified protocol before formal Stage-2/Stage-3 comparisons.

---

## 2. Locked Method Specification (`V-SRPO`)

### 2.1 Proxy Distillation Value Target
For any chunk $s_t$ queried from the frozen teacher $\pi_T$ (using the cached rollout student distribution $P_t = \pi_{\text{old}}(\cdot \mid s_t)$ at `T = 1.6` and valid action mask):
$$D_{\mathrm{RKL}}(s_t) = \frac{1}{|M_t|} \sum_{(k,d) \in M_t} D_{\mathrm{KL}}\!\big(P_{t,k,d} \,\|\, Q_{t,k,d}\big), \qquad H_T(s_t) = \frac{1}{|M_t|} \sum_{(k,d) \in M_t} H(Q_{t,k,d})$$
$$v(s_t) = D_{\mathrm{RKL}}(s_t) \cdot \exp\!\big(-H_T(s_t)\big) = \frac{D_{\mathrm{RKL}}(s_t)}{\mathrm{PPL}(Q_t)}$$
- Fixed inverse-perplexity confidence gate ($\beta = 1.0$, no extra tuning of gate exponent).
- **Explicit scientific boundary**: $v(s_t)$ is treated strictly as a *proxy for state distillation value*, NOT equated a priori with physical teacher takeover gain $\Delta V$; its causal validity for closed-loop distillation is directly tested by **H1 (`Oracle` vs `Anti-Oracle`)**.

### 2.2 Dual-Head Online Asymmetric-Decay Closed-Form Ridge Router
- **Input features (0% extra student forward FLOPs, strictly detached)**:
  - $h_t \in \mathbb{R}^{4096}$: mean-pooled detached pre-`lm_head` action hidden state cached during rollout (`fp16`).
  - $z_t \in \mathbb{R}^{14}$: per-dimension student entropy (`7-d`) and per-dimension student max probability (`7-d`) from rollout `lp_all`.
  - **Strictly excluded**: trajectory outcome $R$, normalized time $u_t$, and any validation/640-bank data. Router initializes **from scratch (empty buffer)** at Round 1 and trains **exclusively** on within-budget queried training states.
- **Asymmetric-decay weighted closed-form Ridge** ($\lambda_{\text{ridge}} = 5000.0$, FIFO buffer cap $M_{\max} = 4096$, weighted column standardization fitted only on buffer, exact dual Woodbury solve):
  - **Head 1 (`H_T` head)**: target $y_H = H_T(s_t)$, round recency decay $\eta_H = 0.92$.
  - **Head 2 (`log1p(RKL)` head)**: target $y_D = \log(1 + D_{\mathrm{RKL}}(s_t))$, round recency decay $\eta_D = 0.75$.
  - **Pre-query score**:
    $$\hat{v}(s_t) = \max\!\big(0,\; \exp(\mathrm{clip}(\hat{y}_D, -1.0, 5.0)) - 1\big) \cdot \exp\!\big(-\mathrm{clip}(\hat{H}_T, 0.0, \ln 256)\big)$$

### 2.3 Explore-First Unbiased Budget Allocation (`B = 0.30`)
Let $N_r$ be total rollout chunks in round $r$ and $K_r = \mathrm{round}(B \cdot N_r)$ be the exact training OPD budget:
- **Warmup rounds ($r \in \{1, 2\}$)**: sample all $K_r$ chunks uniformly without replacement (exact budget $B$).
- **Active rounds ($r \ge 3$)**:
  1. **Explore FIRST (unbiased over ALL $N_r$ chunks)**: uniformly draw $K_{\text{exp}} = \max(1, \mathrm{round}(0.15 \cdot K_r))$ chunks without replacement.
  2. **Exploit SECOND (from remaining $N_r - K_{\text{exp}}$ chunks)**: select top $K_{\text{top}} = K_r - K_{\text{exp}}$ chunks by pre-query $\hat{v}(s_t)$.
  3. **Pre-Update Manipulation Check**: evaluate $\hat{v}, \hat{H}_T, \hat{y}_D$ against true teacher labels on the unbiased $K_{\text{exp}}$ probe **before** updating the router with round $r$'s labels.

### 2.4 Locked Optimization & Loss Configuration (Identical Across All 5 Stage-1 Arms)
- Student: `Haozhan72/Openvla-oft-SFT-libero10-traj1` + official `peft==0.11.1` LoRA (`r=32, alpha=16, all-linear, gaussian`, 439 modules).
- Teacher: Frozen `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`.
- Loss: `exact_rkl` (256-bin full categorical Reverse-KL, `lam_opd=1.0`) + Success-Only Group-Standardized GRPO (`agg_mode=round_token_mean`, `clip=[0.8, 1.28]`).
- Schedule: `rounds=30`, `groups_per_round=8`, `group_size=4`, `rollout_sub_batch=4`, `micro_batch_size=4`, `train_temp=1.6`, `teacher_temp=1.6`, `lr=5e-6`, `weight_decay=0.01`, `grad_clip=1.0`, `kl_stop=0.0`, `eval_temps=0.0,1.6`, `eval_every=3`, `eval_inits=30-39`, `test_inits=""`.

---

## 3. Stage-1 Five-Arm Causal Pilot Matrix (`Task 2`, `seed = 42`, `30 rounds`)

| GPU | Arm | Actual Teacher Query Cost | OPD Training Budget | Purpose |
|---|---|---:|---:|---|
| S17 4090-4 | **`V-SRPO`** (`v_srpo`) | **30%** | **30%** | Primary proposed pre-query method |
| S17 4090-1 | **`Random`** (`state_random`) | **30%** | **30%** | Same-machine (4090) matched-budget baseline |
| 5090-1 | **`Oracle`** (`oracle_value`) | **100%** | **30% (Top)** | Value-function validity upper reference (true $v_t$) |
| 5090-3 | **`Anti-Oracle`** (`anti_oracle`) | **100%** | **30% (Bottom)** | Same-machine (5090) symmetric causal falsification control |
| LB18 H20-1 | **`Temporal`** (`state_temporal`) → chain **`V-SRPO No-GRPO`** (`v_srpo_nogrpo`) | **30%** | **30%** | Hand-crafted temporal heuristic & GRPO branch ablation (later paired with same-machine H20 V-SRPO if needed) |

- **Unified Evaluation Protocol**: Upon completion, evaluate ALL 5 final checkpoints (`R30`, plus `R15` milestone) on **one single RTX 4090** (`val [30..39]`, `n = 40`: `T=0.0 × 10` + `T=1.6 × 30` + shared 640-state bank) to eliminate cross-hardware evaluation bias.
- **No prior assumption on `Random-30%`**: We do NOT assume `Random-30%` must collapse; all positive and negative outcomes are recorded verbatim.

---

## 4. Pre-Registered Hypotheses & Decision Table (Strictly on `val [30..39]`)

### Primary Hypotheses
- **H1 (Value-Function Causal Validity)**: $\mathrm{SR}_{\mathrm{Oracle}} > \mathrm{SR}_{\mathrm{AntiOracle}}$ (primary check: $\ge +15\text{ pp}$ on `n = 40` Val `[30..39]`).
- **H2 (Online Predictability / Manipulation Check)**: On the unbiased `15%` Explore probe across rounds `3–30`, mean $\rho(\hat{v}, v) \ge 0.55$, mean $\rho(\hat{H}_T, H_T) \ge 0.70$, mean Top-30% value capture $\ge 80\%$ of oracle, and mean realized $\bar{v}_{\text{exploit}} / \bar{v}_{\text{explore}} \ge 1.4\times$.
- **H3 (Closed-Loop Pre-Query Routing Gain)**: $\mathrm{SR}_{\mathrm{V-SRPO}} > \mathrm{SR}_{\mathrm{Random}}$ on `n = 40` Val `[30..39]` (and improves over legacy `Outcome-SRPO ~62%` while cutting teacher calls by `70%`).

### Pre-Committed Interpretation & Action Branches

| Observed Pattern (`Oracle` / `Anti-Oracle` / `Random` / `V-SRPO`) | Interpretation | Committed Next Action |
|---|---|---|
| **Branch A**: H1 ✓, H2 ✓, H3 ✓ (e.g. `Oracle ≈ V-SRPO > Random >> Anti-Oracle`) | Core hypothesis and online router both validated | **Freeze algorithm & hyperparams**; advance directly to Stage-2 (`{T3, T6, T9}`) & Stage-3 (3 seeds + unlock `[40..49]`) |
| **Branch B**: H1 ✓, H2 ✗ or H3 ✗ (e.g. `Oracle > Random ≈ V-SRPO >> Anti-Oracle`) | Value function works, but online router underperforms (drift / regularization / target calibration) | Allow **at most ONE targeted router revision** on `val [30..39]` (e.g., Ridge $\lambda$ / recency decay / feature norm); keep `[40..49]` sealed |
| **Branch C**: H1 ✓, `Oracle ≈ Random >> Anti-Oracle` | Low-value states are harmful, but at `B = 30%` on high-start T2 random sampling already gets enough good states | Test tighter budget (`B = 15%` on T2) AND test low-start `T3/T6/T9` where random wastes 60%–75% budget on OOD fails |
| **Branch D**: H1 ✗ (`Oracle ≈ Anti-Oracle` or `Anti-Oracle > Oracle`) | Current proxy $v(s_t) = D_{\mathrm{RKL}} e^{-H_T}$ does not separate distillation utility | Report negative finding transparently; diagnose via 6-stratum & physical sub-task metrics before proposing any revised proxy |

---

## 5. Required Logged Telemetry (Every Round, `metrics.jsonl` + `eval.csv`)
1. `teacher_query_chunks` & `cum_teacher_chunks` (actual teacher forward calls) vs `train_opd_chunks` & `cum_train_opd_chunks` (actual OPD training chunks)
2. `teacher_gpu_sec`, `cum_teacher_gpu_sec`, `rollout_sec`, `train_gpu_sec`, `router_predict_sec`, `router_fit_sec`, `round_wall_sec`, `cum_e2e_wall_sec`
3. Unbiased Explore-probe `router_diag`: `probe_spearman_v`, `probe_pearson_v`, `probe_spearman_ht`, `probe_r2_ht`, `probe_spearman_log_rkl`, `probe_r2_log_rkl`, `probe_topB_capture_pct`, `probe_topB_lift_vs_rand`, `exploit_mean_v`, `explore_mean_v`, `exploit_vs_explore_v_ratio`, `buffer_size`
4. 6-stratum distributions: `q_strata` (all queried chunks) and `train_strata` (chunks entering OPD loss)
5. `step0_ratio_max_err` (strictly audited `0.00000`), dual-branch grad norms & cosines, and shared 640-state validation RKL (`eval_diag_strata.jsonl`)
