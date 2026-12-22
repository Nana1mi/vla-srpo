# VLA-SRPO: Sample-Routed On-Policy Distillation & GRPO for Vision-Language-Action Models

> **核心思路（VLA-SRPO）**：在长程机器人操作任务（LIBERO-Long / `libero_10`）上，将在线强化学习（GRPO）与外部专家教师在线蒸馏（On-Policy Distillation, OPD）按轨迹结果解耦路由——**成功轨迹走 PPO 截断 GRPO（零教师查询），失败轨迹走 Reverse-KL OPD 纠偏**，目标是在显著降低教师查询成本的同时，保持甚至超越全轨迹蒸馏（Full-OPD）的闭环成功率，并系统研究 VLA 长程控制中跨分支梯度失衡与精确全桶分布蒸馏（Exact 256-bin Reverse-KL）的优化机理。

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
| `seed42_h20_srpo_gradbal_ema` *(进行中)* | R22/30 | `51.4%` / `46.7%` / `40%` | `48.6%` / `56.7%` / **`70%`** | `53.0%` (R22 达 `68.8%`) | `-0.079` (`41.3→42.0%`) | **35.2%** | raw `0.30/2.84`→w `0.30/0.31`, `lam≈0.11` | **`0.00000`** |

**关键发现**：
1. **SRPO 省本有效，但 Sampled RKL 整体收敛偏慢**：SRPO 在节省 **34.9%** 累计教师查询与约 35% 教师 GPU 时间的前提下，全程 Rollout SR（`53.80% vs 53.60%`）和全程验证均值（`T=0.0: 47.5% vs 46.5%`, `T=1.6: 51.0% vs 48.0%`）均略优于或持平 Full OPD；但 30 轮后两者 RKL 仅降 `0.25–0.37`，Full OPD 凭借多出的 35% 蒸馏帧在末尾 R24–R30 略有反超。
2. **揭示 VLA 样本路由中的 10× 跨分支梯度失衡与近似正交现象**：两颗 Seed 30 轮均稳定呈现 $\|g_{\mathrm{OPD}}\| \approx 10 \|g_{\mathrm{GRPO}}\|$ 且 $\cos(g_{\mathrm{GRPO}}, g_{\mathrm{OPD}}) \approx -0.009$（强度主导而非方向冲突）。当全成功组增多时（如 s42 R25 成功率 `71.9%`、全成功组占 `50%`），全成功组 GRPO 优势归零反而使失衡扩大至 **15.6×**（H20-1 实测成功 token 占 `36%`，但非零 GRPO 优势 token 仅 `26%`）。
3. **强制 1:1 梯度均衡（EMA GradBal）的权衡**：将 OPD 压至 `~0.11×` 虽实现了精确 1:1 梯度平衡，但在早期显著放慢了教师知识吸收（R21 仅降 `-0.079` RKL），提示**问题的根源首先是 Sampled RKL 的高蒙特卡洛方差，而非单纯损失权重系数**。
4. **工程踩坑记录（Hopper `torch 2.14.1+cu130` 卸载漂移）**：在 H20 上实测发现 `student.to_cpu(); student.to_gpu()` 会导致模型 logprob 漂移 `1.346 nat`（`st0=1.81`）；在大显存卡上启用 `--no-offload` 师生同驻后彻底归零（`st0=0.00000`, `Step 1 approx_kl=0.00000`）。

---

### Phase 2-Diag 3（进行中实时快照）：Exact 256-bin Reverse-KL — 完整动作分布蒸馏（[`results/phase2_diag3_exact_rkl/`](results/phase2_diag3_exact_rkl/)）

利用 OpenVLA-OFT 并行双向 8-chunk 内 56 个动作 token **条件独立**与词表仅 **256 桶**的特性，直接优化全分布 **Exact Reverse-KL** $D_{\mathrm{KL}}(P_\theta \| Q) = \sum_{b=1}^{256} P_\theta(b)\log\frac{P_\theta(b)}{Q(b)}$（Sampled RKL 在给定状态下的精确期望，自动减基线 $D_{\mathrm{RKL}}$，零额外教师前向与 GPU 显存开销），与 Phase 2-Diag 2 构成严格 2×2 控制变量矩阵（其余超参 100% 一致）：

| 实验组（实时快照 R4–R5 / 30） | 同 R3 固定诊断态 RKL 降幅（**vs 上轮 Sampled RKL**） | R0 → R3 Val (`T=0.0` / `T=1.6`) | R1–R4 均 `gn_g / gn_o`（**倍数 vs 上轮**） | 累计教师节省 | `max st0` |
|---|---|---|---:|---:|---:|
| `seed42_4090_full_exact_rkl` (R4) | **`-0.0533`** vs `-0.0274`（**1.95×**） | `60→50%` / **`50→60%`**（未重现此前 R3 降至 `20%`） | `0.000 / 1.987`（R1 降 `48%`） | `0.0%` | **`0.00000`** |
| `seed42_4090_srpo_exact_rkl` (R5) | **`-0.0417`** vs `-0.0206`（**2.02×**） | **`60→60%`** / **`50→60%`** | `0.289 / 1.214`（**4.2×** vs 9.8×） | **28.0%** | **`0.00000`** |
| `seed43_5090_full_exact_rkl` (R4) | **`-0.0293`** vs `-0.0187`（**1.57×**） | `60→40%` / `70→40%` | `0.000 / 1.731`（R1 降 `51%`） | `0.0%` | **`0.00000`** |
| `seed43_5090_srpo_exact_rkl` (R4) | **`-0.0307`** vs `-0.0142`（**2.16×**） | `60→50%` / `70→60%` | `0.249 / 1.031`（**4.1×** vs 10.1×） | **33.8%** | **`0.00000`** |

**初步实验观察**：在同一批 R1 轨迹上，切换 Exact 256-bin RKL 使 **OPD 原始梯度范数下降 48%–58%**（注：实测为单步原始梯度范数，不直接等同于跨步梯度方差），无需任何显式归一化即将跨分支失衡从 **~10× 自然降至 ~4×**；前 3 轮固定诊断状态上的 RKL 降幅达到 Sampled RKL 的 **1.57×–2.16×**（双种子均值：Full OPD `1.79×`、SRPO `2.08×`），且 s42 Full OPD 在 R3 未重现此前大幅回落。

> **⚠️ 固定诊断集局限说明（待下一阶段修复）**：当前引擎（[`libero10_srpo_opd_v2.py`](src/libero10_srpo_opd_v2.py#L1581-L1599)）的固定态 RKL 仅在训练前对单个验证布局（`init 30`）采 2 条轨迹、每条抽 16 帧（共 32 状态）构建。因此，**同机器成对比较有效**（同硬件同种子 R0 状态一致，如 4090 均为 `2.241`、5090 均为 `2.475`），但**不可直接做跨机器绝对值比较**（这也解释了 4090 / 5090 / H20 的 R0 初始 RKL 差异 `2.241 vs 2.475 vs 2.504`）。下一阶段将切换为预先缓存、跨机共享的 **640 态固定诊断集**（全部 10 个验证布局 × 每布局 4 条轨迹 × 每条 16 帧，并按成败与早中晚阶段分层统计）。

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
# 1. 复现全部阶段（Phase 0 -> Diag 3）实验汇总表
python scripts/analyze_results.py

# 2. 验证路由等预算、解耦双分支梯度等价、EMA 梯度平衡、Exact RKL Rao-Blackwell 梯度与 Exact JS 解析梯度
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
- **多目标梯度平衡**：GradNorm (Chen et al., ICML 2018, [arXiv:1711.02257](https://arxiv.org/abs/1711.02257)); Follow the Bisector ([arXiv:2007.06937](https://arxiv.org/abs/2007.06937)); GAPO (*Gradient-Adaptive Policy Optimization*, [arXiv:2507.01915](https://arxiv.org/abs/2507.01915)).
