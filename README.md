# VLA-SRPO: Sample-Routed On-Policy Distillation & GRPO for Vision-Language-Action Models

> **核心思路与研究演进（VLA-SRPO → 选择性在线策略蒸馏）**：项目起点是在长程机器人操作任务（LIBERO-Long / `libero_10`）上探索按轨迹结果分流的样本路由（成功走 GRPO、失败走 Reverse-KL OPD）；经系统审计与跨任务实验后，进一步聚焦到**预算受限状态级在线策略蒸馏（30% 教师查询 / Exact 256-bin Reverse-KL / No-GRPO）**，系统研究：**哪些状态值得查询教师、学生隐藏状态能否跨任务线性事前预测教师监督价值、以及高价值状态集合的梯度冗余与价值函数偏差问题**。

### 当前阶段核心结论一览（截至 2026-12-24 23:45 CST，测试集 `[40..49]` 始终 `0` 次触碰）

1. **已证实的正向机制与最新突破（已转向 RePop-OPD：可恢复性引导并行种群重采样蒸馏）**：
   - **Exact 256-bin Reverse-KL 是长程 VLA 在线蒸馏的关键底座**：相比 Sampled RKL，利用 OpenVLA-OFT 并行 56-token、256 桶离散空间直接优化全分布 Exact RKL，首次在 `T2` 上将学生闭环成功率从 `60.0%` 推至 **`90.0%`**（追平冻结教师），且无需额外教师前向。
   - **去掉 GRPO 的纯选择性在线蒸馏更强且不依赖环境成败奖励**：在同机 S17 4090 `T2` 上，**`V-SRPO No-GRPO-30%`** 达 **`87.5%` (35/40)**（省 70% 查询，超过同机 `+GRPO 77.5%` 与同机 `Temporal 82.5%`，逼近 `Full-100% 90.0%`；同机 `T2 Random No-GRPO` 严格对照已跑至 R24/30）。
   - **跨任务线性可解码的教师监督代理信号（LOTO 探针）**：冻结初始学生 `Student R0`，仅在 3 个任务训练闭式 Ridge，零样本预测第 4 个未见任务（`val [30..39]`）的教师熵 $H_T$ 与代理价值 $v = D_{\mathrm{RKL}} e^{-H_T}$，4 任务 Macro 达 **`spH=0.843 / spV=0.762`**，控阶段与成败后的同层内相关性 **`+0.519`**，显著优于时间基线（`+0.127`）与学生输出标量统计（`+0.269`）。
   - **【NEW】仿真器全状态快照修复（3 任务抓持态 `0.0000 m` 零误差）与 Gate-1 Part A 严格同初态同时刻审计通过**：定位并修复 `PandaGripper.format_action` 的 `gripper.current_action` 重置致抓持物体下坠 `6–8 cm` 的根因（[`src/libero_state_snapshot.py`](src/libero_state_snapshot.py)）。进一步修正时钟基线为公平的**绝对步数 `t0_step`**（撤回此前基于相对进度 `rel_pos` 的“比时钟高 33 pp”表述），在 `{T2, T6, T9}` 严格 `val [30..39]` 上用标准化 `[h, s14] -> log1p(H_T)`（5 折跨初态 CV，训练折内 GroupKFold 选 `alpha`，OOF 预测已入库 [`repop_gate1_partA_oof.json`](results/repop_probes/repop_gate1_partA_oof.json)）完成 Gate-1 Part A 审计：
     - **核心指标（同初态、`|\Delta t_0| \le 40`、`V_T^{300}>0`，三任务合并 `n=65` 对 / 15 初态簇）**：预测 $-\hat{H}_T$ 配对准确率 **`72.31%`**（95% CI `[63.24%, 83.33%]`，仅隐态 $h$ `73.85%`），超过 `>= 65%` 门槛，且在同一批配对上显著高于绝对步数基线 **`55.38%`**（`+16.92 pp`, 95% CI `[+3.73, +29.45] pp`, `P(delta>0)=0.9915`；真值 $-H_T$ 上界 `78.46%`）。
     - **全态 5 折 `AUC_rem`（含绝对步数对照）**：`T2: 0.9555 vs 0.9547`、`T6: 0.7926 vs 0.7540`、`T9: 0.8936 vs 0.8692`；在有效触发窗 `step 128–320` 内（`V_T^{300}>0`），`AUC` 达 `T2 0.868 / T6 0.765 / T9 0.886`，`Ĥ_T > 2` 误杀率为 `16.7% / 0.0% / 0.0%`。
2. **已诚实暴露并证伪的瓶颈（为何从「状态选点」转向「改变访问状态分布」RePop-OPD）**：
   - **代理价值预测准 ≠ 4 任务闭环成功率稳定领先随机**：在 `{T2, T3, T6, T9}` 完整 4 任务同机 `+GRPO n=40` 评测下，**`V-SRPO Top-K (41.9%)`** 略低于 `Random-30% (42.5%)` 与 `Temporal-30% (43.8%)`（`Full-100% = 50.6%`）。`T6` 独立种子 `s101 Top-K No-GRPO` 在 `T=1.6 n=200` 也仅达 **`17.5%` (35/200)**。
   - **仅靠 Value-Weighted Facility Location 恢复梯度多样性未能转化为 `T6` 闭环涨点**：在 Batch-2 `T6 s42 (No-GRPO)` 上，`Value-Weighted FL` 如期将在线精确 Logit-RKL 梯度有效秩从 `51.4%` 拉升至 **`62.0%`（`+10.6 pp`）**、近邻梯度余弦压降 `-27.4%`（每轮开销仅 `61 ms`），但在闭环评测中 `n=40` 打平（`20.0% vs 20.0%`），配对 `T=1.6 n=200` 反而降至 **`16.5% (33/200)`**（低于 `Top-K No-GRPO 22.0%` 与 `Random+GRPO 25.5%`, `p2=0.013`）。
   - **核心根因与战略转向**：在 `T6 / T9` 上连 `Full-100%` 均受限于学生 rollout 大量停留在**不可恢复失败中后段**（修复夹爪后实测：`T2/T6/T9` `fail_mid/late` 真实教师接管成功率仅 **`0%–14.3%`**，而 `succ` / `fail_early` 达 **`35.6%–100%`**）。因此已终止 `V-FL` 训练，转向 **RePop-OPD**：利用学生免费隐态 $\Phi(h)$ 在线检测不可恢复轨迹并在并行 $G=4$ rollout 中将其仿真器全状态重采样至健康同伴，将环境步数与蒸馏预算真正转移到高可恢复后段状态。

本仓库完整归档了自确立该路线以来的全部实验代码、原始日志数据、数值与机制审计记录及阶段性科学发现（完整中文实验报告见 [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md)）。

---

## 1. 解耦方法框架与引擎演进

最新生产引擎 [`src/libero10_srpo_opd_v2.py`](src/libero10_srpo_opd_v2.py) 实现了严格解耦的双分支损失（统一 `token_mean` 聚合口径与零额外显存的双分支梯度范数/余弦监控）：

$$\mathcal{L}_{\mathrm{SRPO}} = \mathcal{L}_{\mathrm{GRPO}}^{\mathrm{success}} + \lambda \, \mathcal{L}_{\mathrm{OPD}}^{\mathrm{failure}}$$

```mermaid
flowchart TD
    A["Student Policy (OpenVLA-OFT 1-traj SFT, LoRA r=32/a=16)"] --> B["On-Policy Group Rollout (G=4/8, Fixed B=4, T=1.6)"]
    B --> C["Group-First GRPO Advantage (Before Routing)"]
    C --> D{"Trajectory Outcome"}
    D -- "Success (r = 1)" --> E["PPO-Clipped GRPO Loss (0 Teacher Queries)"]
    D -- "Failure (r = 0)" --> F["Frozen Teacher Scoring (T=1.6, 8-step x 7-dim x 256-bin)"]
    F --> G["OPD Loss: Sampled Native RKL / Exact 256-bin RKL / Exact JS"]
    E --> H["Disjoint Branch Grad Accumulation (Exact ||g_G||, ||g_O||, cos)"]
    G --> H
    H --> I["Optional EMA GradBal + Global grad_clip=1.0 -> AdamW"]
```

### 锁定的师生架构配对（逐 Token 严格对齐）

| 角色 | 模型权重 | 动作空间 & Chunk | 官方 LoRA 配置 (`peft==0.11.1`) | LIBERO-10 10-Task 均分 (200 eps) |
|---|---|---|---|---:|
| **Student** | `Haozhan72/Openvla-oft-SFT-libero10-traj1` | 离散 256-bin (`31744..31999`), 8-step × 7-dim = 56 tokens | `r=32, alpha=16, all-linear, gaussian` (**439 LoRA 模块, 110.8M 可训练参数**) | **18.0%** (36/200) |
| **Teacher** | `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long` | 同构 8-step 双向并行离散 256-bin，完全一致的 `q01/q99/mask` | Frozen（32/48G 卡 CPU-GPU 卸载峰值 25.8–27.9 GB；96G H20 `--no-offload` 同驻 40.9 GB） | **78.0%** (156/200, **+60.0 pp**) |

---

## 2. 最新核心实验结果

### Phase 2-Diag 2（已完成）：Native Sampled Reverse-KL — Full OPD vs 解耦 SRPO vs EMA GradBal（[`results/phase2_diag2_sampled_rkl/`](results/phase2_diag2_sampled_rkl/)）

核对 RLinf 官方源码（`compute_opd_actor_loss` / `compute_opd_advantages` / `libero_10_opd_openvlaoft.yaml`）后，修复了 Phase 2-Diag 1 中的 5 处实现偏差（取消 OPD reward clip 与 `0.25` 缩放、改为原生纯策略梯度、统一师生温度 `T_stu = T_tea = 1.6`、禁用 `kl_stop`、统一 `token_mean` 聚合与 `lr=5e-6, wd=0.01`），在 **Task 2 (`turn on the stove and put the moka pot on it`)** 上完成两颗随机种子（同机同型号 GPU 严格配对）共 **30 轮（960 轨迹 / 120 优化步）** 完整实验，并在 96G H20 上运行 EMA 动态梯度平衡对照（`SRPO-GradBal`，当前快照至 R22/30，`test inits 40–49` 继续严格封存）：

| 实验组（Seed / GPU） | 进度 | Val `T=0.0` (R3..end 均值 / 近3次 / 终轮) | Val `T=1.6` (R3..end 均值 / 近3次 / 终轮) | Rollout SR (`全期` / `R1-10→R11-20→R21-30`) | 固定态 RKL 降幅 & `am` | 累计教师节省 | 双分支 `gn_g / gn_o` & `cos` | `max st0` |
|---|---|---:|---:|---|---|---|---|---:|
| `seed42_4090_full_native_opd` | ✅ 30/30 | `42.0%` / `50.0%` / `50%` | `40.0%` / `43.3%` / `40%` | `53.8%` (`48.4→53.8→59.1%`) | `-0.451` (`50.6→55.4%`) | `0.0%` | `0.000 / 3.519` / — | **`0.00000`** |
| `seed42_4090_srpo_decoupled` | ✅ 30/30 | **`48.0%`** / **`56.7%`** / `40%` (峰`80%`) | **`47.0%`** / `36.7%` / **`50%`** | `53.4%` (`51.3→51.6→57.5%`) | `-0.308` (`50.6→54.0%`) | **34.5%** | `0.288 / 2.817` (**9.8×**) / `-0.012` | **`0.00000`** |
| `seed43_5090_full_native_opd` | ✅ 30/30 | `51.0%` / **`56.7%`** / `50%` | `56.0%` / **`70.0%`** / **`80%`** | `53.4%` (`51.9→51.6→56.9%`) | `-0.285` (`40.6→43.0%`) | `0.0%` | `0.000 / 3.112` / — | **`0.00000`** |
| `seed43_5090_srpo_decoupled` | ✅ 30/30 | `47.0%` / `46.7%` / `50%` | `55.0%` / `50.0%` / `60%` | **`54.2%`** (`55.6→50.3→56.6%`) | `-0.200` (`40.6→41.6%`) | **35.3%** | `0.246 / 2.495` (**10.1×**) / `-0.007` | **`0.00000`** |
| **双 Seed 均值：Full Native OPD** | 30/30 | `46.5%` / **`53.3%`** / `50.0%` | `48.0%` / **`56.7%`** / **`60.0%`** | `53.60%` (`50.2→52.7→58.0%`) | **`-0.368`** (`+3.6 pp`) | `0.0%` | — | **`0.00000`** |
| **双 Seed 均值：Decoupled SRPO** | 30/30 | **`47.5%`** / `51.7%` / `45.0%` | **`51.0%`** / `43.3%` / `55.0%` | **`53.80%`** (`53.4→50.9→57.0%`) | `-0.254` (`+2.2 pp`) | **34.9%** (`-35%` GPU时) | **10.0× 失衡** / `-0.009` | **`0.00000`** |
| `seed42_h20_srpo_gradbal_ema` | ✅ 30/30 | `53.0%` / `60.0%` / `60%` | `45.0%` / `33.3%` / `30%` | `52.5%` | `-0.106` (`41.3→42.5%`) | **34.5%** | raw `0.286/2.755`→w `0.286/0.296`, `lam≈0.11`, `cos=-0.010` | **`0.00000`** |

**关键发现**：
1. **SRPO 省本有效，但 Sampled RKL 整体收敛偏慢**：SRPO 在节省 **34.9%** 累计教师查询与约 35% 教师 GPU 时间的前提下，全程 Rollout SR（`53.80% vs 53.60%`）和全程验证均值（`T=0.0: 47.5% vs 46.5%`, `T=1.6: 51.0% vs 48.0%`）均略优于或持平 Full OPD；但 30 轮后两者 RKL 仅降 `0.25–0.37`，Full OPD 凭借多出的 35% 蒸馏帧在末尾 R24–R30 略有反超。
2. **揭示 VLA 样本路由中的 10× 跨分支梯度失衡与近似正交现象**：两颗 Seed 30 轮均稳定呈现 $\|g_{\mathrm{OPD}}\| \approx 10 \|g_{\mathrm{GRPO}}\|$ 且 $\cos(g_{\mathrm{GRPO}}, g_{\mathrm{OPD}}) \approx -0.009$（强度主导而非方向冲突）。当全成功组增多时（如 s42 R25 成功率 `71.9%`、全成功组占 `50%`），全成功组 GRPO 优势归零反而使失衡扩大至 **15.6×**（H20-1 实测成功 token 占 `36%`，但非零 GRPO 优势 token 仅 `26%`）。
3. **强制 1:1 梯度均衡（EMA GradBal）的权衡**：将 OPD 压至 `~0.11×` 虽实现了精确 1:1 梯度平衡，但在早期显著放慢了教师知识吸收（R21 仅降 `-0.079` RKL），提示**问题的根源首先是 Sampled RKL 的高蒙特卡洛方差，而非单纯损失权重系数**。
4. **工程踩坑记录（Hopper `torch 2.14.1+cu130` 卸载漂移）**：在 H20 上实测发现 `student.to_cpu(); student.to_gpu()` 会导致模型 logprob 漂移 `1.346 nat`（`st0=1.81`）；在大显存卡上启用 `--no-offload` 师生同驻后彻底归零（`st0=0.00000`, `Step 1 approx_kl=0.00000`）。

---

### Phase 2-Diag 3（已完成 30/30）：Exact 256-bin Reverse-KL — Full OPD vs 轨迹结果路由 Outcome-SRPO（[`results/phase2_diag3_exact_rkl/`](results/phase2_diag3_exact_rkl/)）

利用 OpenVLA-OFT 并行双向 8-chunk 内 56 个动作 token **条件独立**与词表仅 **256 桶**的特性，直接优化全分布 **Exact Reverse-KL** $D_{\mathrm{KL}}(P_\theta \| Q) = \sum_{b=1}^{256} P_\theta(b)\log\frac{P_\theta(b)}{Q(b)}$（Sampled RKL 在给定状态下的精确期望，零额外教师前向与 GPU 显存开销），在 `T2` 双种子上完成 30 轮训练（`max st0 = 0.00000`）：

| 实验组（Seed / GPU，30/30 完成） | Val `T=0.0` (`last3 / R30`) | Val `T=1.6` (`last3 / R30`) | Rollout SR (`全期` / `R1-10→R11-20→R21-30`) | 累计教师节省 | S17 4090 同机 `n=40` (`T=0.0` / `T=1.6` / 640态 RKL) |
|---|---:|---:|---|---:|---|
| `seed42_4090_full_exact_rkl` | `80.0% / 90%` | `80.0% / 90%` | `62.7%` (`54.7→59.7→73.8%`) | `0.0%` | `90%` / **`90.0% (27/30)`** / `1.561` |
| `seed43_5090_full_exact_rkl` | `80.0% / 90%` | `86.7% / 90%` | `63.0%` (`56.3→60.3→72.5%`) | `0.0%` | *(见 `results/diag_640/`)* |
| **双 Seed 均值：Full Exact RKL** | **`80.0% / 90.0%`** | **`83.3% / 90.0%`** | **`62.9%` (`R21-30: 73.1%`)** | `0.0%` | 首次稳定追平冻结教师 (`86.7%–90%`) |
| `seed42_4090_srpo_exact_rkl` | `60.0% / 50%` | `56.7% / 60%` | `58.0%` (`51.6→55.6→66.9%`) | **37.8%** | `50%` / `60.0% (18/30)` / `1.817` |
| `seed43_5090_srpo_exact_rkl` | `66.7% / 70%` | `63.3% / 70%` | `56.3%` (`56.9→51.3→60.6%`) | **36.6%** | *(见 `results/diag_640/`)* |
| **双 Seed 均值：Outcome-SRPO Exact** | `63.3% / 60.0%` | `60.0% / 65.0%` | `57.2%` (`R21-30: 63.8%`) | **37.2%** | 落后 Full Exact `-17` 到 `-30 pp` |

---

### Phase 2-Diag 4 & 物理接管/路由器机制审计（已完成，[`results/phase2_diag4_state_routing/`](results/phase2_diag4_state_routing/), [`results/diag_640/`](results/diag_640/)）

为诊断为何轨迹级结果路由（Outcome-SRPO）大幅落后 Full Exact，构建了跨三机共享的 **640 态验证诊断库**（`val 30..39 × 4 rollouts × 16 states`，三机同态 `Student R0 RKL = 2.467 / 2.470 / 2.470`），并在 H20 上完成 **108 态 MuJoCo 物理状态恢复接管实验**（`max_restore_img_diff = 0.91 px`）与 **5 折跨初态 Ridge 路由器可行性验证**（[`probe_takeover_router_T2.json`](results/diag_640/probe_takeover_router_T2.json)）：

1. **机制发现（为何轨迹成败 ≠ 状态蒸馏价值）**：
   - `fail_mid / fail_late` 教师发生严重 OOD 熵崩塌（$H_T = 3.58\text{–}4.58$ nats，有效困惑度 `36–98` 桶），即便额外给 `+300` 步真实教师接管成功率也坍缩至 **`22.2% / 8.3%`**；Outcome-SRPO 在 `fail_late` 上甚至比 Full 更贴近教师（RKL `2.517 vs 2.615`），但闭环成功率却低 30 个百分点。
   - 相反，`succ_early / succ_mid / succ_late / fail_early` 教师分布锐利（$H_T = 0.23\text{–}1.96$），物理接管恢复率高达 **`55.6%–75.0%`**。
2. **65% 预算状态级对照（Diag 4 双种子 30/30，`max st0 = 0.00000`）**：
   - `Random-65%`（双种子均值）：`R21-30 Rollout 71.4%`，`Val T=0.0 last3=76.7% / R30=90.0%`，`Val T=1.6 last3=75.0% / R30=90.0%`，640态 RKL `1.671`（S17 s42 `n=40`: `T=0.0 90.0%`, `T=1.6 86.7%`, 综合 `87.5%`, RKL `1.6543`）。
   - `Temporal-65%`（双种子均值）：`R21-30 Rollout 74.1%`（略超 Full `73.1%`），`Val T=0.0 last3=80.0% / R30=90.0%`（s43 R30 达 `100%`），`Val T=1.6 last3=78.3% / R30=85.0%`，640态 RKL `1.625`（S17 s42 `n=40`: `T=0.0 80.0%`, `T=1.6 80.0%`, 综合 `80.0%`, RKL `1.6135`）。
   - **关键洞见**：65% 预算在 `T2` 上已接近天花板饱和（`Random-65%` 在 s42 S17 同机评测中达 `87.5%`），需进一步下探 **30% 紧预算区（省 70% 教师查询）** 与低起点跨任务矩阵。
3. **事前零额外前向可预测性验证（5 折跨未见初态 CV）**：
   - 仅用学生 rollout 时已算出的免费 4096 维隐态 $h_t$（**零教师查询、无结果标签 $R$、无时间 $u_t$**），闭式 Ridge 预测 $H_T$ 达 **$R^2 = 0.850, \rho = 0.901$**，预测 RKL 达 **$R^2 = 0.711, \rho = 0.847$**。

---

### Stage-1 预注册紧预算因果验证（已完成 5 主分支 30/30，`B = 30%` / 省 `70.0%` 教师查询，`max st0 = 0.00000`，[`docs/PRE_REGISTRATION_VSRPO.md`](docs/PRE_REGISTRATION_VSRPO.md), [`results/stage1_vsrpo_b30/`](results/stage1_vsrpo_b30/)）

在任何 Stage-1 GPU 训练启动前，已锁定预注册文档 [`docs/PRE_REGISTRATION_VSRPO.md`](docs/PRE_REGISTRATION_VSRPO.md)（严格确认 `{T2, T3, T6, T9}` 在锁定测试集 `[40..49]` 上历史触碰为 `0` 次）。所有 5 个主分支在 **Task 2 (`seed = 42`, `30 rounds`, `Exact 256-bin RKL + Success-GRPO`, `val [30..39]`, `test [40..49]` 保持封存)** 上完成训练，并在**同一张 S17 RTX 4090** 上完成统一 `n = 40` 闭环与共享 640 态评测（消融分支 `V-SRPO No-GRPO` 正在 LB18 H20-1 上运行）：

#### 核心同机 S17 RTX 4090 统一评测表（`T2 val [30..39]`, `n = 40 = T0.0×10 + T1.6×30`）

| 方法 | 实际教师查询 | 训练 OPD 预算 | `T=0.0` (10) | `T=1.6` (30) | **汇总 `n=40`** | 抓取 / 高抬 (`T=1.6`) | 640态 RKL ↓ | `AM%` ↑ | `R21-30` 训练 SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Student R0 (Init) | `0.0%` | `0%` | `60.0%` | `60.0%` (18) | `60.0%` (24/40) | `66.7% / 50.0%` | `2.4698` | `50.81%` | — |
| Frozen Teacher | — | — | `100.0%` | `86.7%` (26) | `90.0%` (36/40) | `83.3% / 86.7%` | `0.0018` | `97.69%` | — |
| Full Exact OPD (`s42`, Diag 3) | `100.0%` | `100%` | `90.0%` | `90.0%` (27) | `90.0%` (36/40) | `90.0% / 76.7%` | `1.5608` | `61.00%` | `73.8%` |
| Outcome-SRPO (`s42`, Diag 3) | `~62.2%` | `~62%` | `50.0%` | `60.0%` (18) | `57.5%` (23/40) | `66.7% / 53.3%` | `1.8167` | `57.32%` | `66.9%` |
| Random-65% (`s42`, Diag 4) | `65.0%` | `65%` | `90.0%` | `86.7%` (26) | `87.5%` (35/40) | `90.0% / 73.3%` | `1.6543` | `59.75%` | `73.8%` (236/320) |
| Temporal-65% (`s42`, Diag 4) | `65.0%` | `65%` | `80.0%` | `80.0%` (24) | `80.0%` (32/40) | `80.0% / 70.0%` | `1.6135` | `60.55%` | `75.6%` (242/320) |
| **Oracle-30%** (Top-30% 真 $v_t$) | `100.0%` | `30%` | **`100.0%`** | `73.3%` (22) | **`80.0%` (32/40)** | `70.0% / 70.0%` | `1.7144` | `59.13%` | `72.5%` |
| **V-SRPO No-GRPO-30% (同机 4090 训)** | **`30.0%`** | `30%` | **`90.0%`** | **`86.7%` (26)** | **`87.5%` (35/40)** | — | **`1.7006`** | **`59.23%`** | **`72.2%`** |
| **V-SRPO-30% (+GRPO, 同机 4090 训)** | **`30.0%`** | `30%` | `70.0%` | **`80.0%` (24)** | **`77.5%` (31/40)** | `73.3% / 70.0%` | **`1.7092`** | **`59.23%`** | `71.6%` |
| **Temporal-30%** (同机 4090 训) | `30.0%` | `30%` | `70.0%` | `86.7%` (26) | `82.5%` (33/40) | `80.0% / 76.7%` | `1.7433` | `58.85%` | `70.6%` |
| **Temporal-30%** *(H20 跨机训对照)* | `30.0%` | `30%` | `100.0%` | `86.7%` (26) | `90.0%` (36/40) | `86.7% / 86.7%` | `1.7393` | `58.91%` | `75.3%` |
| **Random-30%** (同机 4090 对照) | `30.0%` | `30%` | `70.0%` | `63.3%` (19) | `65.0%` (26/40) | `63.3% / 53.3%` | `1.8576` | `57.01%` | `63.7%` |
| **Anti-Oracle-30%** (Bottom-30% 真 $v_t$) | `100.0%` | `30%` | **`30.0%`** | **`43.3%` (13)** | **`40.0%` (16/40)** | `60.0% / 43.3%` | **`2.3634`** | **`50.24%`** | `49.4%` |

#### 预注册假设裁决（全部通过 → **Branch A**）与关键机制发现

1. **H1 通过（代理价值函数因果有效性，超门槛 2.67×）**：`Oracle-30%` (`80.0%`) vs `Anti-Oracle-30%` (`40.0%`) 差值 **`+40.0 pp`**（配对 McNemar 双侧 `p = 0.0015`，10 初态聚类配对 Bootstrap 95% CI `[+25.0, +57.5] pp`；`T=0.0` 差 `+70.0 pp` CI `[+40.0, +100.0] pp`，`T=1.6` 差 `+30.0 pp` CI `[+6.7, +53.3] pp`，640 态 RKL `1.714 vs 2.363`）。同时，`Anti-Oracle`（95.4% 落在 `fail_mid+late`）相比初始学生倒退 `-20.0 pp`（聚类 95% CI `[-35.0, -7.5] pp`），表明按低代理价值状态蒸馏会显著劣化闭环性能（是否完全由教师 OOD 主导仍需后续与 OOD/Novelty 优先查询基线直接对照验证）。
2. **H2 通过（28 轮在线无偏 15% Explore 探针操控检验 + 离线层内消融）**：
   - 在线无偏探针均值（R3–R30）：`Spearman(v̂, v) = 0.918`（门槛 `≥ 0.55`），`Spearman(Ĥ_T, H_T) = 0.890`（`R² = 0.919`，门槛 `≥ 0.70`），`Spearman(log(1+RKL)) = 0.850`，**无偏 Explore 探针估计的 Top-30% 价值捕获率 = `94.65%`**（相对随机 `2.24×`，门槛 `≥ 80%`），实际 `Exploit / Explore` 均值价值比 **`2.35×`**（门槛 `≥ 1.4×`）。
   - 离线 5 折跨未见初态特征消融（[`probe_within_stratum_R0.json`](results/stage1_vsrpo_b30/eval_s17/probe_within_stratum_R0.json), [`probe_within_stratum_vsrpo_R30.json`](results/stage1_vsrpo_b30/eval_s17/probe_within_stratum_vsrpo_R30.json)）否定了「仅学会识别粗时间阶段」假说：仅用 `(u_t, R)` 的全局 Top-30% 捕获仅 `48.4%`、层内 Spearman 接近零或为负（`-0.404..+0.212`），而 `hidden4096 + stats14` 在 R0 达 `90.0%`（层内 `0.54..0.85`）、在 R30 仍保持 `86.9%`（关键层内 `0.69..0.75`）。
3. **H3 通过（闭环事前路由收益 + 真实效率闭环）**：在同机 4090 严格配对下，`V-SRPO-30%` 综合达 **`77.5% (31/40)`**，领先 `Random-30%` **`65.0% (26/40)`（`+12.5 pp`**，聚类 95% CI `[+0.0, +25.0] pp`，`T=1.6 +16.7 pp` 聚类 CI `[+6.7, +26.7] pp`，`T=0.0` 持平 `70% vs 70%`，640 态 RKL `1.709 vs 1.858`），反超 `Outcome-SRPO` **`+20.0 pp`**（McNemar 双侧 `p = 0.0386`）且教师查询再减半（`30%` vs `~62%`）；单 seed 统计功效有限，正式显著性结论将在 Stage-2/3 多任务与多种子中检验。6 层 RKL 与 100% 查询的 `Oracle-30%` 几乎逐层重合（`1.709 vs 1.714`），说明对当前代理价值的预测已接近上限；真实端到端耗时 `10,993s` 甚至比 `Random-30%`（`11,193s`）**快 200s**（省 `70.00%` 查询，教师 GPU 耗时 `502.0s`，CPU Ridge 累计 `292.0s` 占 `2.66%`）。
4. **P0 同硬件消混杂与去 GRPO 验证（S17 4090 同机复现 `T2 Temporal-30%` 与 `T2 V-SRPO No-GRPO`）**：
   - 消除 H20 跨机混杂后，同机 S17 4090 训练的 `Temporal-30%` 从 H20 的 `90.0% (T0 100%)` 回落至 **`82.5% (33/40, T0 70.0% / T1.6 86.7%, RKL 1.7433)`**。
   - 去掉 GRPO 的纯选择性在线蒸馏 **`V-SRPO No-GRPO-30%`** 在同机 S17 4090 上达到 **`87.5% (35/40, T0 90.0% / T1.6 86.7%, RKL 1.7006, R21-30 72.2%)`**（且与 H20 独立训练结果 `85.0% / RKL 1.6977` 高度一致），在零环境成败奖励、省 70% 教师查询与更快训练耗时（`9,509s`）下，**显著超越 `Random-30%` `+22.5 pp`（McNemar `p2=0.0117`, 10-init CI `[+7.5, +40.0] pp`）**，并超过同机 `+GRPO (+10.0 pp)` 与同机 `Temporal-30% (+5.0 pp)`，逼近 `Full-100% (90.0%)`。
5. **Hopper `cuDNN SDPA` 漂移根因与永久修复**：在 LB18 H20（`torch 2.14.1+cu130`）上定位并彻底修复了 `no_grad` 与 `with_grad` 的 `1.346 nat` 数值漂移（在引擎 `_import_runtime()` 中显式关闭 `cudnn_sdp`），实现全三机五卡 30 轮 `max step0_ratio_max_err = 0.00000`。

---

### Stage-2 跨任务泛化、P0 留一任务（LOTO）表征迁移与离线覆盖度诊断（`{T2, T3, T6, T9}`，`val [30..39]`，`test [40..49]` 严格封存）

在冻结 V-SRPO 算法与全部超参（并迁移至数值严格等价的 GPU `fp64` Ridge 求解：`4096×4110` 4090 `6.0×` / 5090 `20.8×` 提速，`max|w_gpu-w_cpu|=0.00e+00`, Top-30% 重合率 `100.00%`）后，完成四任务统一 `val [30..39]` `n=40` 初始基准、**`T6 / T9` 四臂同机统一 `n=40` 评测**、**P0 留一任务（LOTO）零样本跨任务表征迁移探针**、以及 **4 任务离线查询覆盖度与 T6 双物体物理子任务拆解**。

#### 1. P0 留一任务（LOTO）跨任务表征迁移探针（[`results/stage2_cross_task/loto_probe/probe_loto_cross_task_results.json`](results/stage2_cross_task/loto_probe/probe_loto_cross_task_results.json)）

冻结初始学生 `Student R0`，**仅在 3 个 LIBERO-10 任务的 `train [0..29]`（2,880 个状态）上训练闭式线性 Ridge，直接预测第 4 个未参与 Router 训练任务的 `val [30..39]`（640 个状态）**，并检验控制粗粒度阶段与成败结果后的同层内（Within-Stratum, `n >= 20` 加权均值）排序能力：

| 特征集合 | 4 任务 Macro `spH` ($H_T$) | 4 任务 Macro `spD` ($\log(1+\mathrm{RKL})$) | 4 任务 Macro `spV` ($v$) | Macro Top-30% 捕获率 | **同层内（控 $R$ 与 $u_t$）Macro `spV` / `spH`** |
|---|---:|---:|---:|---:|---:|
| `time_only` ($u_t, u_t^2$) | `0.647` | `0.226` | `0.530` | `61.4%` (`1.68×`) | `+0.127` / `+0.301` |
| `time_outcome_only` (事后给真值 $R, u_t$) | `0.743` | `0.138` | `0.655` | `62.6%` (`1.72×`) | `+0.115` / `+0.268` |
| `stats14_only` (学生动作输出熵/最大概率) | `0.714` | `0.436` | `0.618` | `64.0%` (`1.75×`) | `+0.269` / `+0.419` |
| **`hidden4096_only` (纯学生隐态)** | **`0.843`** | **`0.548`** | **`0.762`** | **`75.1%` (`2.05×`)** | **`+0.519` / `+0.599`** |
| **`hidden_plus_stats14`** | **`0.847`** | **`0.556`** | **`0.765`** | **`75.4%` (`2.06×`)** | **`+0.522` / `+0.606`** |

各留一未见任务明细（`hidden_plus_stats14`）：**T3** (`spV=0.836`, `cap30=82.3%`, 层内 `spV=+0.590`)、**T6** (`spV=0.831`, `cap30=84.7%`, 层内 `spV=+0.640`)、**T9** (`spV=0.801`, `cap30=84.1%`, 层内 `spV=+0.521`)、**T2** (`spV=0.590`, `cap30=50.7%`, 层内 `spV=+0.338`)。

> **结论与边界说明**：上述结果表明，学生内部隐藏状态中存在一种**跨任务线性可解码的教师监督代理信号**，在控制粗粒度任务阶段与成败结果后仍显著优于时间基线和学生输出统计。需明确三项边界：(1) 留一未见仅指 Router 未见过目标任务，Student 与 Teacher 本身已在 LIBERO-10 上训练过；(2) 四个任务仍位于同一 LIBERO 仿真环境内，不构成跨环境泛化；(3) 当前验证的是教师熵与代理价值 $v(s)$ 的可预测性，尚未证明真实教师恢复能力本身可直接预测。

#### 2. 四任务（`T2 / T3 / T6 / T9`）同硬件统一 `n=40` 闭环评测总表（`val [30..39]`, `seed=42`, `30 rounds`, `max st0 = 0.00000`）

| 任务（同机评测硬件） | 方法 | 教师查询 | `T=0.0` (10) | `T=1.6` (30) | **汇总 `n=40`** | 640态 RKL ↓ | `AM%` ↑ | `R21-30` 训练 SR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **T2** (S17 4090, 炉灶摩卡壶) | Student R0 / Teacher | `0% / —` | `60% / 100%` | `60.0% / 86.7%` | `60.0% / 90.0%` | `2.470 / 0.002` | `50.8 / 97.7%` | — |
| | Full-100% / Random-30% | `100% / 30%` | `90% / 70%` | `90.0% / 63.3%` | **`90.0%`** / `65.0%` | `1.561 / 1.858` | `61.0 / 57.0%` | `73.8% / 63.7%` |
| | Temporal-30% / **V-SRPO (+GRPO)** | `30% / 30%` | `70% / 70%` | `86.7% / 80.0%` | `82.5%` / `77.5%` | `1.743 / 1.709` | `58.9 / 59.2%` | `70.6% / 71.6%` |
| | **V-SRPO No-GRPO-30%** | `30.0%` | **`90.0%`** | **`86.7%` (26)** | **`87.5%` (35)** | **`1.7006`** | **`59.23%`** | **`72.2%`** |
| **T3** (LB18 H20-1, 黑碗进抽屉并关闭) | `[ref S17]` Student R0 / Teacher | `0% / —` | `40% / 70%` | `23.3% / 80.0%` | `27.5% / 77.5%` | `2.320 / 0.002` | `55.1 / 98.0%` | — |
| | **Full-100%** | `100.0%` | **`80.0%`** (8) | `60.0%` (18) | **`65.0%` (26)** | **`1.5894`** | **`65.81%`** | `51.2%` |
| | **Temporal-30%** | `30.0%` | `60.0%` (6) | **`63.3%` (19)** | **`62.5%` (25)** | `1.7828` | `62.87%` | `49.7%` |
| | Random-30% | `30.0%` | `40.0%` (4) | `60.0%` (18) | `55.0%` (22) | `1.8012` | `62.76%` | `39.1%` |
| | **V-SRPO-30%** *(+GRPO)* | `30.0%` | `60.0%` (6) | `50.0%` (15) | **`52.5%` (21)** | `1.7235` | `63.11%` | **`52.8%`** |
| **T6** (S17 4090, 双物体) | Student R0 / Teacher | `0% / —` | `0% / 70%` | `13.3% / 66.7%` | `10.0% / 67.5%` | `2.471 / 0.001` | `53.5 / 97.9%` | — |
| | Full-100% / **Random-30%** | `100% / 30%` | `10% / 10%` | `26.7% / 30.0%` | `22.5%` / **`25.0%`** | `1.910 / 2.069` | `61.9 / 59.2%` | `23.8% / 22.2%` |
| | Temporal-30% / **V-SRPO (+GRPO)** | `30% / 30%` | `20% / 10%` | `13.3% / 6.7%` | `15.0%` / `7.5%` | `2.126 / 2.008` | `59.1 / 60.7%` | `14.4% / 23.4%` |
| **T9** (5090, 弱教师 55%) | Student R0 / Teacher | `0% / —` | `10% / 50%` | `10.0% / 56.7%` | `10.0% / 55.0%` | `2.557 / 0.001` | `48.2 / 97.3%` | — |
| | Full-100% / Random-30% | `100% / 30%` | `30% / 20%` | `23.3% / 26.7%` | `25.0%` / `25.0%` | `1.978 / 2.155` | `56.8 / 54.0%` | `20.6% / 10.6%` |
| | Temporal-30% / **V-SRPO (+GRPO)** | `30% / 30%` | `10% / 20%` | `16.7% / 33.3%` | `15.0%` / **`30.0%`** | `2.172 / 2.160` | `54.6 / 55.2%` | `11.6% / 17.8%` |
| **4 任务 Macro (`+GRPO` 严格配对 `n=40`)** | Student R0 / Teacher | `0% / —` | `27.5 / 72.5%` | `26.7 / 72.5%` | `26.9% / 72.5%` | — | — | — |
| | **Full-100%** / Temporal-30% | `100% / 30%` | — | — | **`50.6%`** / `43.8%` | — | — | — |
| | Random-30% / **V-SRPO-30%** | `30% / 30%` | — | — | **`42.5%`** / `41.9%` | — | — | — |

- **T9 配对统计（同机 5090 `n=40`）**：`V-SRPO-30%` 取得四方法最高分 **`30.0%`（vs Student R0 `+20.0 pp`, McNemar `p2=0.0386`, 10-init CI `[+7.5, +32.5] pp`）**，领先 `Full-100%`（`+5.0 pp`, `T=1.6 +10.0 pp`）、`Random-30%`（`+5.0 pp`, `R21-30` 训练 `17.8% vs 10.6%`）与 `Temporal-30%`（`+15.0 pp`, `Temporal` 将 `99.9%` 预算耗在 `fail_early` 导致关微波炉门子目标仅 `17%` vs `V-SRPO 33%`）。
- **T3 完整终盘与机制拆解（LB18 H20-1 同机四臂 30/30 + 统一 `n=40`，[`diag_report_stage2_h20_T3_all4.json`](results/stage2_cross_task/eval_h20/diag_report_stage2_h20_T3_all4.json)）**：
  - 配对统计：`V-SRPO` vs `Random-30% = -2.5 pp`（`disc 8/9, p2=1.000, CI [-25.0, +20.0] pp`）；vs `Temporal-30% = -10.0 pp`（`p2=0.424`）；vs `Full-100% = -12.5 pp`（`p2=0.267`）。
  - **关键机制定位**：`T3 V-SRPO` 虽在整体 640 态 RKL（`1.7235`）与 `R21-30` 训练成功率（`52.8%`）上全面领先 `Random (1.8012 / 39.1%)`，但在子目标拆解中，「把黑碗放进抽屉」各方法接近（`Full 87.5%`, `Temporal 82.5%`, `V-SRPO 80.0%`, `Random 80.0%`），而**后段子目标「关闭抽屉」`V-SRPO` 跌至全四臂最低（`55.0%` vs `Random 67.5%` / `Temporal 65.0%` / `Full 72.5%`）**；6 层 RKL 精确对应：`V-SRPO` 在 `sE / sM / fE` 大幅领先 `Random`，唯独在 **`sL (1.390 vs 1.322)` 与 `fM (1.825 vs 1.758)` 落后**。
- **T6 双重深度复核（保留原始 `s42 n=40` 负面结果 + 新增 `s42` 扩充 `n=200` 逐帧谓词评测 + 新增独立种子 `s101` 同机 5090 复现）**：
  - **S17 4090 `T6 s42` 扩充评测（`val [30..39] × 20` 共享种子 = `n=200`, `T=1.6`, 逐帧双物体谓词记录，[`diag_report_stage2_s17_T6_expanded_n200.json`](results/stage2_cross_task/eval_s17/diag_report_stage2_s17_T6_expanded_n200.json)）**：
    - `V-SRPO-30%`: **`25.5% (51/200)`** (`FinA/B 40.0/35.0%`, `OnlyA/B 14.5/9.5%`, `EverA/B 49.0/40.5%`, `BrokeA/B 18/11`, `1stA/B 74/48`)
    - `Random-30%`: **`25.5% (51/200)`** (`FinA/B 39.5/33.0%`, `OnlyA/B 14.0/7.5%`, `EverA/B 53.0/37.5%`, `BrokeA/B 27/9`, `1stA/B 92/35`)
    - `Full-100%`: `20.5% (41/200)` (`FinA/B 39.5/26.5%`, `OnlyA/B 19.0/6.0%`, `EverA/B 49.0/32.0%`, `BrokeA/B 19/11`)
    - `Temporal-30%`: `15.0% (30/200)` (`FinA/B 23.5/22.5%`, `Neither 69.0%`)
    - 配对统计（`n=200`）：`V-SRPO` vs `Random` **`+0.0 pp`**（`disc 19/19`, McNemar `p2=1.0000`, 10-init CI `[-7.5, +7.0] pp`）；vs `Full-100%` `+5.0 pp`（`p2=0.1839`）；vs `Temporal-30%` **`+10.5 pp`**（`disc 31/10`, McNemar **`p2=0.0015`**, CI `[+2.5, +20.5] pp`）。说明 `s42 n=40` 中 `-17.5 pp` 存在较大样本方差，但即便扩至 `n=200`，独立 Top-K 选点在 `T6` 上仍未能超越均匀随机采样。
  - **独立种子 `T6 seed=101` 同机 5090 配对复现（30 轮，`max st0 = 0.00000`，[`results/p0_batch1/eval_5090/`](results/p0_batch1/eval_5090/)）**：
    - `T6 V-SRPO-30% (s101)`: `R1-10→R11-20→R21-30 = 15.0% → 21.25% → 21.25%`（`320` 轨训练后段停滞），5090 `n=40`: `T0 = 0.0% (0/10)`, `T1.6 = 20.0% (6/30)`, **汇总 `15.0% (6/40)`**，`640-RKL = 2.0142` (`AM 60.75%`)；双物体谓词 `A=42.5%, B=25.0%, OnlyA=27.5%(11), CondBoth|Any1=28.6%(6/21)`；在线无偏探针 `spV=0.929, spH=0.931 (R²=0.896), cap=94.29%, x/e=2.61×`，实测在线冗余 **`runL=3.32, maxR=21.0` 连续块, `gini=0.2675, nn_red=0.922, stage_lifts={E:1.82×, M:0.84×, L:0.34×}`**。
    - `T6 Random-30% (s101)`: `R1-10→R11-20→R21-30 = 15.0% → 18.44% → 28.44%`（`+7.2 pp`），5090 `n=40`: `T0 = 20.0% (2/10)`, `T1.6 = 33.3% (10/30)`, **汇总 `30.0% (12/40)`**，`640-RKL = 2.0714` (`AM 59.12%`)；双物体谓词 `A=45.0%, B=42.5%, OnlyA=15.0%(6), CondBoth|Any1=52.2%(12/23)`；实测在线冗余 `runL=1.42, maxR=5.8, gini=0.1289, stage_lifts={E:1.00×, M:1.02×, L:0.99×}`。
    - 配对差值（`s101 n=40`）：`V-SRPO` vs `Random` **`-15.0 pp`**（`disc 3/9`, McNemar `p2=0.1460`, 10-init CI `[-32.5, +0.0] pp`），与 `R21-30` 训练后段停滞（`-7.2 pp`）及高时间冗余一致。

#### 3. 离线覆盖度、时间冗余与 T6 双物体物理子任务拆解（[`results/stage2_cross_task/loto_probe/offline_bank_coverage_analysis.json`](results/stage2_cross_task/loto_probe/offline_bank_coverage_analysis.json)）

1. **T6 双物体独立谓词拆解（S17 4090 `n=40` 汇总，`A = 布丁放盘右`, `B = 陶瓷杯放盘上`）**：
   - `Student R0`: 完成 A `22.5%` / B `12.5%` | 仅 A `12.5%` / 仅 B `2.5%` | **双完成 `10.0%` (4/40)** | 均未完成 `75.0%`
   - `Full-100%`: 完成 A `47.5%` / B `32.5%` | 仅 A `25.0%` / 仅 B `10.0%` | **双完成 `22.5%` (9/40)** | 均未完成 `42.5%`
   - `Random-30%`: 完成 A `35.0%` / B `32.5%` | 仅 A `10.0%` / 仅 B `7.5%` | **双完成 `25.0%` (10/40)**（条件双完成率 `10/17 = 58.8%`）
   - `V-SRPO-30%`: 完成 A `22.5%` / B `17.5%` | 仅 A `15.0%` (6) / 仅 B `10.0%` (4) | **双完成 `7.5%` (3/40)**（条件双完成率仅 `3/13 = 23.1%`！）
   - *(注：当前评估日志仅记录终态谓词，未记录逐帧谓词反转「完成 A 后又破坏 A」，将在后续扩充评测中补录。)*
2. **4 任务验证轨迹库（40 轨 × 16 态 = 640 态，`B = 30%`）离线覆盖度与冗余度复盘**：
   - **时间聚类与隐态冗余跨四任务普遍存在**：与 `Random-30%`（相邻查询间距 `2.75–2.78`, 连续区间均长 `1.38–1.41`, 隐态 Facility-Location 覆盖度 `0.852–0.879`, 选中近邻余弦冗余 `0.788–0.825`, 16-簇命中 `99.1%–100%`）相比，`V-SRPO (Explore 15%)` 相邻间距缩至 `1.57–1.80`、连续区间增至 `2.11–2.86`（纯 Top-K 达 `2.37–3.69`）、FL 覆盖度降至 `0.778–0.808`（纯 Top-K `0.716–0.731`）、近邻余弦冗余升至 `0.891–0.900`（纯 Top-K `0.912–0.923`）。
   - **T6 独有的后期预算抽空**：在 4 任务中，`T6` 的轨迹级 Gini（`0.2235`, `Traj>=1Q = 98.6%`，在线 30 轮 `100.0%`）并不极端，但其 **Late 阶段 Selection Lift 为全 4 任务最低**（离线回放 `Explore 15%` 仅 **`0.16×`**，纯 Exploit 仅 **`0.01×`**；在线 30 轮 `s42: E 1.85× / M 0.84× / L 0.31×`，`s101: E 1.82× / M 0.84× / L 0.34×`, `maxR=21.0` 连续块）。

#### 4. 真实 439-LoRA Exact-RKL 梯度相似度、非对称梯度秩坍塌与次模选择器离线基准（[`probe_hidden_vs_opd_grad_sim.json`](results/stage2_cross_task/loto_probe/probe_hidden_vs_opd_grad_sim.json), [`offline_submodular_selectors.json`](results/stage2_cross_task/loto_probe/offline_submodular_selectors.json)）

为验证「隐态余弦冗余是否真实反映 439 模块 LoRA Exact-RKL 梯度冗余」，我们在 S17 4090 上对 `T6` 与 `T2` 各 64 个验证状态逐态反传 Exact-RKL 损失，提取完整 LoRA 梯度（`lm_head`、最后 2 层精确拼接 `L2`、全部 438 层主干 CountSketch `BB`），并评测 `k = 19 / 64` (`30%`) 不同选择器的真实梯度有效秩（最大满秩 `19.00`）与 4 任务离线次模基准：

1. **隐态余弦直接预测真实 LoRA OPD 梯度相似度**：在 `T6` 上，`cos(h_i, h_j)` 与真实梯度余弦的 Pearson 相关达 **`0.646`** (`lm_head`)、**`0.602`** (`last-2 exact`)、**`0.577`** (`logit RKL`)、**`0.454`** (`438-module backbone`)；在 `T2` 上对应为 `0.477 / 0.449 / 0.412 / 0.293`（且控时间步距后轨内偏相关仍显著为正 `0.196–0.342`）。
2. **非对称梯度秩坍塌（精准解释为何 Top-K 在 T2 赢而在 T6 失速）与 Value-Weighted FL 治愈效果（`k=19/64`）**：

| 选择器 (`B=30%`) | **T6 真实 `L2 / BB` 梯度有效秩 ↑** (满秩 19) | **T6 `L2 / BB` 近邻梯度余弦 ↓** | T6 `BB` 梯度覆盖 ↑ | T6 价值捕获 / `meanHT` | **T2 真实 `L2 / BB` 梯度有效秩 ↑** | T2 `L2` 近邻梯度余弦 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `Random-30%` | `17.98 / 18.03` | `0.159 / 0.137` | `0.3861` | `33.8% / 2.69` | `18.65 / 18.57` | `0.069` |
| `Top-K V-SRPO` (15% Exp) | **`13.59 / 14.08`** *(严重坍塌)* | **`0.426 / 0.365`** *(2.7×)* | `0.3415` | `82.9% / 0.54` | `18.69 / 18.61` *(无坍塌)* | `0.106` |
| `Top-K Pure` | `12.86 / 13.36` | `0.475 / 0.404` | `0.3300` | `90.3% / 0.22` | `18.69 / 18.59` | `0.107` |
| `Unweighted FL` *(反面警示)* | `18.83 / 18.76` | `0.048 / 0.059` | `0.4232` | **`29.4% / 2.97`** *(OOD 失控)* | `18.99 / 18.87` | `0.016` |
| **`Value-Weighted FL`** ($F(S)=\sum_i \hat v_i \max_{j\in S} s_{ij}$) | **`18.28 / 18.59`** *(完全恢复)* | **`0.150 / 0.106`** *(-65%~-71%)* | **`0.4006`** | **`85.3% / 0.57`** | **`18.98 / 18.87`** | **`0.026`** |
| `Value-Weighted FL (Pure)` | `18.22 / 18.63` | `0.191 / 0.128` | `0.3979` | **`90.9% / 0.27`** | `18.98 / 18.87` | `0.028` |

3. **4 任务（`{T2, T3, T6, T9}`）离线次模选择器 Macro 均值（640 态 `val [30..39]`, `B=30%`）**：
   - **纯几何覆盖在非完美教师下系统性失效**：`K-Center` 与 `Unweighted FL` 被高散度失败 OOD 离群点吸引，Macro `meanHT = 3.05 / 2.75`, `FailLate = 39.2% / 36.2%`, `ValCap = 26.5% / 30.8%`（甚至劣于 `Random` 的 `36.6%`）。
   - **`Value-Weighted FL` 兼具高价值过滤与全局覆盖**：4 任务 Macro 达到全局第一的真值价值加权覆盖 **`vFLCov = 0.9762`**（`Pure 0.9787`，超越 `Oracle Top-K 0.9575` 与 `Top-K V-SRPO 0.9344`）、16-簇覆盖 **`99.8%`**（`Pure 100.0%` vs `Top-K Pure 76.6%`），同时维持 `ValCap = 79.5%`（`Pure 82.1%`）与低教师熵 `meanHT = 0.79`（`Pure 0.65`）。

#### 5. Batch-2 在线干预验证：`Value-Weighted FL` vs `Value Top-K`（均 `No-GRPO`, `B=30%`, [`results/batch2_vfl/`](results/batch2_vfl/)）

在引擎 [`src/libero10_srpo_opd_v2.py`](src/libero10_srpo_opd_v2.py) 中实现 `v_fl_nogrpo`（将 15% 无偏 Explore 集 $S_0$ 初始化为已覆盖种子集，在剩余 85% 预算上精确 GPU 贪心最大化 $\sum_i \hat v_i \max_{j \in S_0 \cup S'} \max(0, \cos(h_i, h_j))$）及只读在线精确 Logit-RKL 梯度有效秩、代表点质量遥测，在 `T6` 上进行双种子严格配对测试（`S17 4090 s42` 已全部完赛含 `n=40 + n=200`；`5090 s101` 运行中）：

| 方法（S17 4090 同机，`T6 s42`, `max st0=0.00000`） | `R1-10→11-20→21-30` | 在线 `gER` ↑ / `gNN` ↓ | `hFLCov` / `runL` / `Late Lift` | 代表点 `xpHT` (`>2.0%` / `lowV%`) | `n=40` (`T0 / T1.6 / Pool`) | 640态 RKL ↓ | **配对 `T=1.6 n=200`** |
|---|---|---:|---|---:|---:|---:|---:|
| **`T6 V-FL No-GRPO`** (`sel=61ms`) | `16.6→22.8→21.9%` | **`62.0%`** / **`0.387`** | **`0.909`** / **`2.23`** / **`0.45×`** | `0.49` (`5.6% / 6.9%`) | `10% / 23.3% / 20.0%` (8/40) | `2.0218` | **`16.5%` (33/200)** |
| **`T6 Top-K No-GRPO`** (`sel=0ms`) | `16.2→19.4→24.1%` | `51.4%` / `0.533` | `0.865` / `3.18` / `0.34×` | `0.23` (`0.1% / 0.1%`) | `30% / 16.7% / 20.0%` (8/40) | `2.0031` | **`22.0%` (44/200)** |
| `[ref]` `Top-K +GRPO` / `Random +GRPO` | `23.4%` / `22.2%` | — | `Late 0.31× / 1.00×` | — | `7.5%` / `25.0%` | `2.008 / 2.069` | `25.5%` / `25.5%` |
| `[ref]` `Full-100%` / `Temporal-30%` | `23.8%` / `14.4%` | — | — | — | `22.5%` / `15.0%` | `1.910 / 2.126` | `20.5%` / `15.0%` |

- **在线干预核心结论（诚实证伪「仅靠 FL 恢复梯度秩即可涨点」）**：
  - `Value-Weighted FL` 在双种子（`s42` 与运行至 `R22+` 的 `s101`）上均精确兑现了机制目标：在线精确 Logit-RKL 梯度有效秩提升 **`+10.6~11.4 pp`**（`51.4% → 62.0%`）、近邻梯度余弦压降 **`-27.4%`**、连续查询段缩短（`3.18 → 2.23`），且单轮选择仅 `61 ms`。
  - 但闭环评测显示：`T6 s42 n=40` 打平（`20.0% vs 20.0%`, `p2=1.000`），配对 `T=1.6 n=200` 中 `V-FL No-GRPO (16.5%)` 落后 `Top-K No-GRPO (22.0%)` `-5.5 pp`（`p2=0.126`），并显著落后 `Random+GRPO / Top-K+GRPO (25.5%)` `-9.0 pp`（McNemar `p2=0.011–0.013`）。
  - 诊断指向两处现有设计缺陷：(1) 无约束 FL 代表点选入了 `5.6%–6.9%` 的高熵/低价值点（`xpHT > 2.0`, `lowV < 0.25`）；(2) 底层权重 $v = D_{\mathrm{RKL}} e^{-H_T}$ 仍将 `Late Lift` 压在 `0.45×`，叠加 `T6` 30 轮下连 `Full-100%` 也仅 `20.5%` 的训练充分度瓶颈。
- **后续状态（截至 2026-12-24 23:45 CST）**：
  - 公司 5090 GPU 3 `T6 s101 Top-K No-GRPO` 已完赛：`T=1.6 n=200` 完整成功率 **`17.5%` (35/200)**（640 态 RKL `2.0082`, `AM 60.74%`），进一步验证了双种子上单纯状态选点存在天花板。
  - 已停止两路 `V-FL`（S17 GPU 1 `T2 V-FL` 与 5090 GPU 1 `T6 s101 V-FL`）；S17 GPU 4 `T2 Random No-GRPO` 保留收尾（已跑至 R24/30）。

#### 6. 战略转向 RePop-OPD：抓持全状态快照修复 & Gate-1 三任务可恢复性探针（[`src/libero_state_snapshot.py`](src/libero_state_snapshot.py), [`src/probe_takeover_recoverability.py`](src/probe_takeover_recoverability.py), [`results/repop_probes/`](results/repop_probes/)）

1. **抓持态仿真器快照修复（3 任务 40 步重放 `0.0000 m` 零漂移）**：
   - 修复 `PandaGripper.format_action` 中 `gripper.current_action` 在 `env.set_init_state` 时被重置为 `[0.0]` 致夹爪松脱、物体坠落 `6–8 cm` 的隐藏缺陷；完整保存并恢复 `sim_state`、`ctrl`、`qacc_warmstart`、`qfrc_applied`、`xfrc_applied`、`mocap`、`site/geom_rgba`、`gripper.current_action`、OSC 控制器状态、robot buffers 与时间步。
   - 验收（新鲜环境恢复 #1 & 剧烈扰动后环境恢复 #2）：`T2 (moka_pot_1 +4.14cm)`、`T6 (porcelain_mug_1 +2.97cm)`、`T9 (white_yellow_mug_1 +4.15cm)` 旧版物体偏移 `0.144–0.252 m` → 新版全部 **`max|dqpos| = 0.00e+00, obj_err = 0.0000 m, dgrip = 0.00e+00`**。
2. **三任务固定夹爪接管与 $\Phi(h)$ 5 折跨未见初态 CV（`val [30..39]`, 每任务 `108` 态, `test [40..49]` 零触碰；已补公平绝对步数基线 `t0_step` 与 Part A OOF 预测 [`repop_gate1_partA_oof.json`](results/repop_probes/repop_gate1_partA_oof.json)）**：

| 预测器（5 折 Leave-2-Inits-Out CV） | **T2** `AUC_rem` / `AUC_300` | **T6** `AUC_rem` / `AUC_300` | **T9** `AUC_rem` / `AUC_300` | **同初态 `\|Δt0\|<=40` 配对准确率 (`V_T^300>0`, n=65)** |
|---|---:|---:|---:|---:|
| `oracle_neg_H_T`（真值上界 $-H_T$） | `0.9566 / 0.9324` | `0.8424 / 0.7443` | `0.9034 / 0.8897` | **`78.46%`** (`95% CI [70.2%, 87.8%]`) |
| **`pred_neg_H_T`（Part A 标准化 `[h,s14]→log1p(H_T)`）** | **`0.9555 / 0.9224`** | **`0.7926 / 0.6968`** | **`0.8936 / 0.8784`** | **`72.31%`** (`95% CI [63.2%, 83.3%]`, `h`-only `73.85%`) |
| `two_stage_pred_neg_H_T`（原探针未标准化 $h \to -\hat{H}_T$） | `0.9334 / 0.8971` | `0.7162 / 0.6247` | `0.8782 / 0.8509` | — |
| `direct_hidden_VT_rem`（离线接管监督 $h \to V_T^{\mathrm{rem}}$） | `0.9330 / 0.8985` | `0.8342 / 0.7198` | `0.8598 / 0.8319` | — |
| **`neg_t0_step`（公平时钟基线：绝对步数 $-t_0$）** | **`0.9547 / 0.9226`** | **`0.7540 / 0.6691`** | **`0.8692 / 0.8469`** | **`55.38%`** (`95% CI [48.4%, 65.2%]`) |
| `neg_rel_pos`（旧相对进度基线 $-u_t$，已撤回比较） | `0.7322 / 0.6794` | `0.6682 / 0.5762` | `0.7227 / 0.6796` | `19.23%` |

- **关键审计修正（撤回此前相对进度结论，确认同一时刻真信号）**：失败轨迹跑满 520 步而成功轨迹提前结束，导致旧相对进度 `rel_pos` 显著偏弱；改用公平绝对步数 `t0_step` 后，全态 `AUC` 上 `Ĥ_T` 仅小幅领先 `t0_step`（`T2 +0.1 pp / T6 +3.9 pp / T9 +2.4 pp`），但在 RePop 实际发生的**同初态、同时刻（`|\Delta t_0| \le 40`）同伴比较**上，标准化 `[h, s14] → log1p(H_T)` 以 **`72.31%` vs `55.38%`** 显著领先绝对步数基线 **`+16.92 pp`**（95% CI `[+3.73, +29.45] pp`, `P(delta>0)=0.9915`；按 `V_T_rem>0` 为 **`82.76%` vs `52.59%`**, `+30.17 pp`）。在有效窗口 `step 128–320` 内（`V_T^300>0`），`Ĥ_T` 达 `T2 0.868 / T6 0.765 / T9 0.886`，`Ĥ_T > 2` 死局召回 `76.2% / 26.5% / 71.1%`，可救态误杀 `16.7% / 0.0% / 0.0%`。

> **诊断库组成边界说明**：`T6` 初始 640 态验证库全部来自失败轨迹（`0/640` 成功状态），`T9` 仅含 `32/640`（2 条成功轨迹，因此 `T9 succ_mid` 仅作探索性参考）。训练完成后将为各任务补充独立的三来源诊断库（`Student R0` + `Frozen Teacher` + 各方法 `R30`），按来源分层报告分布拟合。

---

## 3. 前期里程碑摘要（Phase 0 → Phase 2-Diag 1）

- **Phase 0（[`results/phase0/`](results/phase0/)）**：验证 8-step 教师截断为 1-step（`Teacher-1`）会导致成功率从 `95%` 坍缩至 `4.2%`，确立同构 8-step OpenVLA-OFT 师生配对；完成 LIBERO-10 全 10 任务 200 回合基准（Student `18.0%` vs Teacher `78.0%`）。
- **Phase 2A & 离线审计（[`results/phase2a_t5_v1/`](results/phase2a_t5_v1/), [`results/offline_audits/`](results/offline_audits/)）**：定位 BF16 `B=8 vs B=4` 漂移根因（`max|r-1|=15.34`），在 v2 引擎中强制 `fixed_batch_size=4` 将 `st0` 压至 `0.000000`；完成跨机 4090 vs 5090 同输入核验；排查 `STOP_INDEX` 与梯度流并量化长程失败轨迹后段教师高熵现象（`tea_ent: 0.08–0.17 → 2.51–4.50`）。
- **Phase 2-Diag 0（[`results/phase2_diag0/`](results/phase2_diag0/)）**：在 `T2 / T3 / T5` 上重筛任务，锁定 `T2`（Student Val `60%`、混合组 `80%`、Teacher `87.5%`）为主诊断任务。
- **Phase 2-Diag 1（[`results/phase2_diag1/`](results/phase2_diag1/)）**：暴露出 PPO 化裁剪 + 温度失配（`T_stu=0.7 != T_tea=1.0`）+ `exact_fkl` 熵膨胀问题，直接促成 Phase 2-Diag 2 的原生解耦重构。

---

## 4. 仓库结构与快速复现

```text
vla-srpo/
├── README.md                                  # 项目总览、最新结果与相关工作对照
├── docs/
│   └── EXPERIMENT_REPORT.md                   # 完整中文阶段实验报告（Phase 0 -> Diag 3）
├── src/
│   ├── libero10_srpo_opd_v2.py                # 生产引擎（native_opd / exact_rkl / exact_js / EMA GradBal / 单元测试）
│   ├── libero10_srpo_opd_v1.py                # Phase 2A 归档 v1 引擎
│   ├── libero10_phase0_eval.py                # Phase 0 10-task 评测脚本
│   ├── phase2_diag0_screen.py                 # Phase 2-Diag 0 任务重筛脚本
│   ├── run_offline_audits.py                  # 离线审计套件（Audit A/B/C）
│   └── diag_stop_and_grad.py                  # STOP_INDEX、梯度流与逐状态熵诊断脚本
├── scripts/
│   └── analyze_results.py                     # 离线一键复现全部阶段统计表
└── results/
    ├── phase0/                                # Phase 0 原始 CSV（200-ep 10-task 基准）
    ├── phase2a_t5_v1/                         # Phase 2A 12 轮原始日志（4 方法）
    ├── offline_audits/                        # Audit A/B/C 与逐状态熵诊断实测输出
    ├── phase2_diag0/                          # Phase 2-Diag 0 任务重筛 JSON
    ├── phase2_diag1/                          # Phase 2-Diag 1 8 轮 PPO 化/FKL 诊断日志
    ├── phase2_diag2_sampled_rkl/              # Phase 2-Diag 2 30 轮双 Seed 配对日志 + H20 EMA GradBal
    └── phase2_diag3_exact_rkl/                # Phase 2-Diag 3 Exact 256-bin Reverse-KL 实时快照
```

### 一键复现结果汇总 & 梯度/路由单元测试（仅需 CPU）

```bash
# 1. 复现全部前期阶段（Phase 0 -> Diag 3）实验汇总表
python scripts/analyze_results.py

# 2. 复现 Stage-1 全部同机 S17 n=40 指标、R21-30 训练 SR、配对 McNemar 与 10 初态聚类 Bootstrap 95% CI
python scripts/compile_stage1_verdict.py

# 3. 验证路由等预算、解耦双分支梯度等价、Exact RKL/JS 解析梯度与 GPU vs CPU fp64 Ridge 等价性
python src/libero10_srpo_opd_v2.py --unit-test-routing
```

---

## 5. 相关工作与引用（Related Work & Citations）

本项目的实验设计与方法定位建立在以下相关工作之上，并在实现与讨论中明确区分已有贡献与我们的探索重点：

- **VLA 基座与微调**：OpenVLA (*OpenVLA: An Open-Source Vision-Language-Action Model*, Kim et al., CoRL 2024, [arXiv:2406.09246](https://arxiv.org/abs/2406.09246)); SimpleVLA-RL (*Scaling VLA Training via Reinforcement Learning*, [arXiv:2509.09674](https://arxiv.org/abs/2509.09674)); RLinf Embodied RL/OPD Framework ([GitHub: RLinf/RLinf](https://github.com/RLinf/RLinf)).
- **在线策略蒸馏（On-Policy Distillation）**：
  - **GKD**：*On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (Agarwal et al., ICLR 2024, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)) — 提出全词表 Exact Reverse-KL / Generalized JS 在线蒸馏。
  - **VLA-OPD**：*Bridging Offline SFT and Online RL for Vision-Language-Action Models via On-Policy Distillation* ([arXiv:2603.26666](https://arxiv.org/abs/2603.26666)) — 将 Sampled Reverse-KL OPD 应用于 OpenVLA-OFT 1-traj 学生。
  - **ReOPD**：*Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation* ([arXiv:2612.26675](https://arxiv.org/abs/2612.26675)) — 通过阶段自适应 OPD+RL 在 LIBERO-Long 取得 95.2% (OFT) / 95.6% (Flow)。
  - **VLA-MOPD**：*On-Policy Distillation for Multi-Task VLA Policy Consolidation* ([arXiv:2611.12286](https://arxiv.org/abs/2611.12286)).
- **结果路由与教师不确定性 / OOD 诊断**：
  - **Sample-Routed SRPO**：*Unifying Group-Relative and Self-Distillation Policy Optimization via Sample Routing* ([arXiv:2604.02288](https://arxiv.org/abs/2604.02288)) — 在 LLM 上首次提出成功走 GRPO、失败走自蒸馏的样本路由框架与 JS 目标。
  - **VLA SRPO (V-JEPA 2)**：*SRPO: Self-Referential Policy Optimization for Vision-Language-Action Models* — 利用世界模型潜空间进展奖励优化失败轨迹（与本文样本路由缩写同名但机理不同）。
  - **UA-OPD**：Uncertainty-Aware On-Policy Distillation for Embodied Policies (Diff4RL @ RSS 2026 Workshop) — 在具身策略上结合教师不确定性惩罚与轨迹截断。
  - **SCOUT**：*Understanding and Mitigating the Off-Policy Teacher Issue in On-Policy Distillation* ([arXiv:2609.38360](https://arxiv.org/abs/2609.38360)) — 报道长学生前缀下教师熵差距持续存在。
  - **Outcome-Routed dLLM**：*Outcome-Routed Distillation and Reinforcement Learning for Diffusion Language Models* ([arXiv:2610.19271](https://arxiv.org/abs/2610.19271)) — 扩散语言模型中的结果路由与梯度范数约束。
- **预算受限在线蒸馏与交互样本选择（Budgeted OPD & Active Trajectory Selection）**：
  - **BAS-OPD**：*Budget-Aware Selective On-Policy Distillation* (Chen et al., Sep 2026, [arXiv:2609.25891](https://arxiv.org/abs/2609.25891)) — 在单轮多模态 VQA 上利用标量输出统计特征 $\phi_i = [\bar\ell, Q_{0.9}(\ell), \bar H, T, L, a]$ 与 Huber/Ranking MLP 预测整条 rollout 的价值并做独立 Top-$K$ 查询；与本工作在状态级隐态线性表征、跨任务迁移及长程梯度秩冗余问题上存在本质差异。
  - **Distilling Visual Agents from Limited Interaction Experience** (Zhou et al., Nov 2026, [arXiv:2611.28618](https://arxiv.org/abs/2611.28618)) — 在离线有限交互预算下使用外部 VLM 筛选整条视觉智能体轨迹进行蒸馏。
- **多目标梯度平衡**：GradNorm (Chen et al., ICML 2018, [arXiv:1711.02257](https://arxiv.org/abs/1711.02257)); Follow the Bisector ([arXiv:2007.06937](https://arxiv.org/abs/2007.06937)); GAPO (*Gradient-Adaptive Policy Optimization*, [arXiv:2507.01915](https://arxiv.org/abs/2507.01915)).
