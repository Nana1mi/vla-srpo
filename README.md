# VLA-SRPO: Sample-Routed On-Policy Distillation & GRPO for Vision-Language-Action Models

> **核心思路（VLA-SRPO）**：在长程机器人操作任务（LIBERO-Long / `libero_10`）上，将在线强化学习（GRPO）与教师在线蒸馏（On-Policy Distillation, OPD）按轨迹与时间步路由结合——**成功轨迹走 GRPO 强化（零教师查询），失败轨迹走外部专家教师 OPD 纠偏（并进一步探索失败轨迹内的时间步预过滤路由）**，目标是在显著降低教师推理成本的同时，提升甚至超越全轨迹蒸馏（Full-OPD）的闭环成功率。

本仓库完整归档了自确立 **VLA-SRPO（成功 GRPO + 失败 OPD）** 路线以来的全部实验代码、原始日志数据、数值与机制审计记录及阶段性科学发现（完整中文实验报告见 [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md)）。

---

## 1. 方法框架概览

```mermaid
flowchart TD
    A["Student Policy (OpenVLA-OFT 1-traj SFT, LoRA r=32/a=16)"] --> B["On-Policy Group Rollout (G=8, Fixed B=4)"]
    B --> C["Group-First GRPO Advantage (Before Routing)"]
    C --> D{"Trajectory Outcome"}
    D -- "Success (r = 1)" --> E["GRPO Policy Gradient (0 Teacher Queries)"]
    D -- "Failure (r = 0)" --> F["Level-2 Temporal Frame Selection (Pre-Query)"]
    F --> G["Offloaded Frozen Teacher Scoring (RLinf OpenVLA-OFT GRPO)"]
    G --> H["Teacher-Confidence-Gated OPD Loss"]
    E --> I["Joint LoRA Update (Pre-Step KL Guard, 32GB VRAM Safe)"]
    H --> I
```

### 锁定的师生架构配对（逐 Token 严格对齐）

| 角色 | 模型权重 | 动作空间 & Chunk | 官方 LoRA 配置 (`peft==0.11.1`) | LIBERO-10 10-Task 均分 (200 eps) |
|---|---|---|---|---:|
| **Student** | `Haozhan72/Openvla-oft-SFT-libero10-traj1` | 离散 256-bin (`31744..31999`), 8-step × 7-dim = 56 tokens | `r=32, alpha=16, all-linear, gaussian` (**439 LoRA 模块, 110.8M 可训练参数**) | **18.0%** (36/200) |
| **Teacher** | `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long` | 同构 8-step 双向并行离散 256-bin，完全一致的 `q01/q99/mask` | Frozen（三阶段 CPU-GPU 卸载，峰值显存 23.1–27.6 GB < 32 GB） | **78.0%** (156/200, **+60.0 pp**) |

---

## 2. 阶段性实验结果总览

### Phase 0：跨架构踩坑与 10 任务基准（[`results/phase0/`](results/phase0/)）
- **关键决策（放弃 1-step OpenVLA + 8-step Teacher-1 跨 chunk 配对）**：虽验证词表与反归一化统计量 0 差异，但将 8-step 教师强行截断为每步重规划（`Teacher-1`）导致成功率从 `95%` 坍缩至 **`4.2%`**；切换为同构 8-step `OpenVLA-OFT` 1-traj Student 后彻底消除 chunk 控制失配。
- **LIBERO-10 全 10 任务基线（每任务 20 初态，共 200 回合）**：
  - `OpenVLA-OFT 1-traj Student (T=0.0)`: `T0 15% | T1 25% | T2 65% | T3 30% | T4 0% | T5 25% | T6 15% | T7 5% | T8 0% | T9 0%` → **18.0%**
  - `RLinf OpenVLA-OFT Teacher (T=1.6)`: `T0 55% | T1 60% | T2 95% | T3 85% | T4 75% | T5 95% | T6 80% | T7 65% | T8 80% | T9 90%` → **78.0%**
  - `T5` Student 温度扫描：`T=0.0: 25%`、`T=0.7: 20%`、`T=0.8: 15%`、`T=1.0: 10%`、`T=1.6: 0%`。

### Phase 2A：T5 首轮 12 轮四方法对照与离线审计（[`results/phase2a_t5_v1/`](results/phase2a_t5_v1/) & [`results/offline_audits/`](results/offline_audits/)）
- 在 T5 上四方法（`Full OPD`、`Hard Routing`、`Pure GRPO`、`GRPO + Failure OPD`）12 轮 Val SR 均停留在 `0–15%`，全败组占比高达 `60–67%`。
- **离线审计 A（根因定位 BF16 Batch-Size 漂移）**：在 RTX 4090 和 RTX 5090 上均证实，固定 `B=4` 时前向/反向/grad_ckpt/CPU offload/排列均精确 `0.000000` 一致；但仅将 rollout `B=8` 改为训练 `B=4` 就会在 83 层 BF16 Transformer 中引发 `max|r-1| = 0.78–1.81`（1,900 chunk 上高达 `13.67–15.34`）与虚假 `approx_kl ≈ 0.019`，向 96% 为负的 `A_OPD` 注入未裁剪的 ~15× 噪声梯度。
- **离线审计 B（跨机 4090 vs 5090 同输入核验）**：RGB 与预处理张量差异 `0.000000`，Teacher 56-token `argmax` 一致率 `100.0%`，Student `98.2%`，KL 仅 `0.0025–0.0033`；无渲染/软件 bug，正式实验采用跨 seed 交换机器设计。
- **引擎升级（v2: [`src/libero10_srpo_opd_v2.py`](src/libero10_srpo_opd_v2.py)）**：全链路强制 `fixed_batch_size=4`、`valid_action_mask`、pre-step KL 早停（零滞后）、每轮 `step0_ratio_max_err` 审计、严格等预算时间步路由（`stall_entropy` / `stall_random` / `stall_uniform` + CPU 单元测试）、固定状态 256-bin `RKL/FKL/argmax_match` 监控，以及严格 `train 0–29 / val 30–39 / test 40–49` 划分。

### Phase 2-Diag 0：任务重筛（`T2 / T3 / T5`，[`results/phase2_diag0/`](results/phase2_diag0/)）

| 任务 | Stu Train Greedy (0–29) | Stu Val Greedy (30–39) | Stu Rollout (10×8, T=0.7) | F / M / S 组 | Hard Routing 省教师 | Temporal 省教师 | Teacher (T=0.0 / 1.0 / 1.6 All40) |
|---|---:|---:|---:|---|---:|---:|---|
| **T2** | **63.3%** (19/30) | **60.0%** (6/10) | **53.8%** (43/80) | **1 / 8 / 1** | **36.3%** | **74.5%** | **87.5% / 85.0% / 87.5%** (6/6 达标) |
| **T3** | 16.7% (5/30) | 40.0% (4/10) | 27.5% (22/80) | 3 / 7 / 0 | 17.8% | 68.3% | 85.0% / 75.0% / 72.5% |
| **T5** | 23.3% (7/30) | **0.0%** (0/10) | 21.2% (17/80) | 6 / 4 / 0 | 12.7% | 67.9% | **95.0% / 97.5% / 95.0%** (高上限困难对照) |

### Phase 2-Diag 1：v2 引擎基础 `full_opd` 验证（8 轮，`fixed B=4`，[`results/phase2_diag1/`](results/phase2_diag1/)）

| 实验 | Val SR (R0 → R2 → R4 → R6 → R8) | Rollout SR (R1–4 → R5–8) | 固定状态 RKL | 固定状态 FKL | argmax 一致率 | 更新步 / KL止 | `max st0_err` |
|---|---|---|---|---|---|---|---:|
| **T2 `sampled_ppo`** | `6/10 → 3/10 → 4/10 → 3/10 → 4/10` | `52.3% → 43.8%` | `3.602 → 3.255` | `9.054 → 8.518` | `47.6% → 49.6%` | `32/32` (`0/8`) | **`0.000000`** |
| **T2 `exact_fkl`** | `6/10 → 7/10 → 5/10 → 4/10 → 4/10` | `54.7% → 46.1%` | `3.602 → 3.376` | `9.054 → 7.579` | `47.6% → 48.0%` | `12/32` (`8/8`) | **`0.000000`** |
| **T5 `sampled_ppo`** | `0/10 → 0/10 → 0/10 → 0/10 → 1/10` | `10.9% → 23.4%` | `2.650 → 2.428` | `12.930 → 12.653` | `45.9% → 49.4%` | `32/32` (`0/8`) | **`0.000000`** |
| **T5 `exact_fkl`** | `0/10 → 0/10 → 0/10 → 0/10 → 0/10` | `13.3% → 22.7%` | `2.650 → 2.576` | `12.930 → 10.863` | `45.9% → 45.2%` | `12/32` (`8/8`) | **`0.000000`** |

---

## 3. 核心科学发现：长程失败轨迹上的「教师 OOD 盲区（Late-Stage Teacher Epistemic Collapse）」

在 [`src/diag_stop_and_grad.py`](src/diag_stop_and_grad.py)（输出见 [`results/offline_audits/diag_stop_and_grad_output.txt`](results/offline_audits/diag_stop_and_grad_output.txt)）中，我们排除了前向（实测 `NO_STOP` 教师 10/10 vs `WITH_STOP` 6/10）与反向梯度（439 LoRA 模块全部正常回传）问题，并发现了一个决定性机制：

| 轨迹状态阶段 | Student 熵 (`T=1.0`) | **Teacher 熵 (`T=1.0`)** | 师生 argmax 一致率 | 物理与优化含义 |
|---|---:|---:|---:|---|
| 成功轨迹全程 (`c0..c22/24`) | `0.02 – 0.37` | **`0.08 – 0.17`** | `39% – 88%` | 教师极度笃定（in-distribution） |
| 失败轨迹早期偏离 (`c19/65`) | `0.19 – 0.58` | **`0.10 – 0.56`** | `36% – 62%` | **黄金纠错窗口**：学生偏离，教师清晰知道恢复动作 |
| 失败轨迹中后段 (`c39..c61/65`) | `0.35 – 0.66` | **`2.51 – 4.50`** 🔴 | `18% – 32%` | **教师彻底 OOD 失明**（`4.50 / 5.54` 接近 90-bin 均匀噪声） |

**核心推论**：
1. 在长程 520 步失败轨迹中，**超过 55% 的帧处于深 OOD 死状态**，连 100% 成功率的专家教师也从未见过这些状态，输出近似均匀随机分布（`tea_ent = 3.5–4.5`）。
2. **Naive Full-OPD 查询全轨迹不仅浪费算力，更是有毒的**：`exact_fkl` 在盲区帧上的 KL 高达正常帧的 10 倍，强迫学生输出均匀噪声并每轮第 1 步触发 `kl_stop`；`sampled_ppo` 则同时受到后段纯负噪声与前段温度失配（`opd_pos_frac` 仅 `8–10%`）的双重破坏。
3. **直接支撑 VLA-SRPO 的核心算法升级**：**事前早期窗口时间步路由（Early-Window Pre-Query Routing，跳过后段盲区，直省 ~75% 教师查询）+ 教师置信门控（Teacher-Confidence-Gated OPD, `tea_ent <= tau`）**，有望同时实现**降本 60–75%** 与**成功率反超 Full-OPD**。

---

## 4. 仓库结构与快速复现

```text
vla-srpo/
├── README.md                             # 项目总览与核心发现
├── docs/
│   └── EXPERIMENT_REPORT.md              # 完整中文阶段实验报告（含全部过程、数据与下一步计划）
├── src/
│   ├── libero10_srpo_opd_v2.py           # v2 生产级训练引擎（含 --unit-test-routing）
│   ├── libero10_srpo_opd_v1.py           # Phase 2A 归档 v1 引擎
│   ├── libero10_phase0_eval.py           # Phase 0 10-task 评测与跨架构验证脚本
│   ├── phase2_diag0_screen.py            # Phase 2-Diag 0 任务重筛脚本
│   ├── run_offline_audits.py             # 离线审计套件（Audit A/B/C）
│   └── diag_stop_and_grad.py             # STOP_INDEX、梯度流与逐状态熵诊断脚本
├── scripts/
│   └── analyze_results.py                # 离线结果汇总脚本（一键复现全部实验表格）
└── results/
    ├── phase0/                           # Phase 0 原始 CSV（含 200-ep 10-task 评测）
    ├── phase2a_t5_v1/                    # Phase 2A 12 轮原始日志（4 方法）
    ├── offline_audits/                   # Audit A/B/C 与逐状态熵诊断实测输出
    ├── phase2_diag0/                     # Phase 2-Diag 0 任务重筛 JSON（T2/T3/T5 + Teacher）
    └── phase2_diag1/                     # Phase 2-Diag 1 8 轮完整日志（T2/T5 × sampled_ppo/exact_fkl）
```

### 一键复现结果汇总 & 路由等预算单元测试（仅需 CPU）

```bash
# 1. 复现全部阶段实验数据汇总表
python scripts/analyze_results.py

# 2. 验证 v2 引擎时间步路由（stall_entropy / stall_random / stall_uniform）严格等预算单元测试
python src/libero10_srpo_opd_v2.py --unit-test-routing
```

### 下一步计划（Phase 2-Diag 2 → Phase 2B）
1. **Phase 2-Diag 2（验证修复后的基础蒸馏在 T2 上稳定冲上 `70–85%+`）**：新增 `--tea-ent-max` 教师置信门控与 `early_prefix` 早期窗口预过滤，在 T2 上 4 卡并行对比：（a）`exact_fkl + tea_ent≤1.0 (T=0.7)`、（b）`exact_rkl + tea_ent≤1.0 (T=1.0)`、（c）对齐 VLA-OPD 原论文的 `sampled_ppo (T_stu=T_tea=1.6, lam=1.0)`、（d）`early_prefix (省 ~75% 教师) + exact_fkl`。
2. **Phase 2B（正式等预算路由对比与多任务扩展）**：待基础蒸馏验证稳定提分后，启动严格等预算四方法对比（`Early/Temporal Routing` vs `Random-Matched` vs `Uniform-Matched` vs `Hard Routing` vs `Full OPD` vs `Pure GRPO`），多 seed 跨机互换，最终在严格封存的 `test inits 40–49` 与多任务 regime（`T2 / T3 / T5 / T4`）上完成正式评测。
