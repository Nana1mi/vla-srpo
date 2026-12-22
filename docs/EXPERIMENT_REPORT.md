# VLA-SRPO 实验过程、审计分析与阶段性科学结论报告

**时间跨度**：确立 VLA-SRPO 路线（成功轨迹走 GRPO + 失败轨迹走外部教师 OPD）至 `2026-12-22` Phase 2-Diag 2 完成及 Phase 2-Diag 3 进行中。  
**测试环境**：LIBERO-Long (`libero_10`, 10 个长程操作任务，每任务 50 个初始布局，最大步数 520)。

---

## 一、研究思路确立与演进（VLA-SRPO）

### 1.1 原始核心思路
针对长程 Vision-Language-Action (VLA) 策略后训练中的两难问题：
- **纯在线 RL（GRPO）**：on-policy、抗遗忘，但机器人环境只有 0/1 稀疏结果奖励，全败组零梯度、样本效率低。
- **全轨迹在线蒸馏（VLA-OPD, arXiv:2603.26666）**：每一步都调用冻结的专家教师给出 token 级稠密监督（Reverse-KL），收敛快，但**外部专家教师推理开销极大**，且对已经成功的轨迹重复查询教师缺乏必要价值。

因此提出 **VLA-SRPO（Sample-Routed On-Policy Distillation & GRPO for VLA）**：
1. **轨迹级路由（Level-1 Hard Routing）**：
   - 先对整组 $G=8$ 条轨迹按环境 0/1 结果计算 **Group-First GRPO Advantage**（防止路由后分组优势退化）；
   - **成功轨迹（$r=1$）**：仅走 GRPO 正向优势强化，**零教师查询**；
   - **失败轨迹（$r=0$）**：送入冻结专家教师进行 token 级 OPD 纠偏（同时解决全败组 GRPO 零梯度问题）。
2. **时间步级路由（Level-2 Pre-Query Temporal Frame Routing）**：
   - 失败轨迹动辄跑满 520 步（65 个 8-step chunk），在查询教师**之前**仅凭学生自身信号（静止尾段裁切、熵或早期偏离窗口）筛选关键恢复帧，进一步将教师查询成本削减至 **25–35%**。

### 1.2 核心架构与评估准则
- **官方 PEFT LoRA 架构**：统一采用 OpenVLA 官方微调配置 `peft==0.11.1`（`r=32, lora_alpha=16, target_modules="all-linear", lora_dropout=0.0, init_lora_weights="gaussian"`），实测注入 **439 个 LoRA 模块（110,828,288 可训练参数）**，彻底摒弃非官方自定义动作残差头。
- **单卡 32 GB 显存可行性**：采用三阶段 CPU-GPU 卸载（Phase 1 Student Rollout → 卸载 Student，Phase 2 仅对路由选中的 chunk 加载 Frozen Teacher 打分 → 卸载 Teacher，Phase 3 重载 Student LoRA 更新），实测 RTX 5090 (32 GB) 峰值显存 `23.1–27.6 GB`，RTX 4090 (48 GB) `23.2–26.7 GB`。
- **严格数据隔离**：v2 起固定 `train inits = 0–29`、`val inits = 30–39`、`test inits = 40–49`，**`40–49` 全程严格封存**，绝不用于任务筛选、超参选择或 checkpoint 选择。

---

## 二、Phase 0：师生模型选型踩坑与 10 任务全量基线

### 2.1 从跨架构配对到同构 8-step OpenVLA-OFT 的关键转向
1. **初始方案测试**：原计划以 1-step 自回归 `openvla/openvla-7b-finetuned-libero-10` 为学生、`RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`（8-step 双向并行离散 256-bin）为教师，仅取教师 8-step chunk 的第 0 步（7 个 token）蒸馏。
   - **文件级核验通过**：双方有效词表 `32000`、动作 token 区间 `31744..31999`、`q01/q99/mask` 差异数为 `0`。
   - **闭环控制踩坑**：实测 `Teacher-8`（执行完整 8 步 chunk）在 T5 上成功率达 `95%`，但 **`Teacher-1`（预测 8 步只执行第 0 步，每步重规划）成功率坍缩至 `4.2%`**！同时原版 1-step OpenVLA-7B 在 LIBERO-10 上自身已有 `56.0%`（112/200，其中 T5 高达 `90%`），缺少合适的低起点学生。
2. **最终锁定配对**：切换为与 VLA-OPD 原论文一致的 **8-step 离散双向 OpenVLA-OFT 单轨迹 SFT 学生** `Haozhan72/Openvla-oft-SFT-libero10-traj1` + **8-step OpenVLA-OFT GRPO 教师** `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`（完整 56 个动作 token 1 对 1 对齐，彻底消除 chunk 失配）。

### 2.2 Phase 0 完整 10 任务基准（每任务 20 初态，共 200 回合）

数据来源：[`results/phase0/`](../results/phase0/)

| 任务 ID | LIBERO-10 任务描述 | 原版 OpenVLA-7B (1-step, T=0.0) | **OFT 1-traj Student (8-step, T=0.0)** | **RLinf OFT Teacher (8-step, T=1.6)** | 师生差距 |
|---|---|---:|---:|---:|---:|
| T0 | put both the alphabet soup and the tomato sauce in the basket | 60% (12/20) | 15% (3/20) | 55% (11/20) | +40 pp |
| T1 | put both the cream cheese box and the butter in the basket | 80% (16/20) | 25% (5/20) | 60% (12/20) | +35 pp |
| **T2** | **turn on the stove and put the moka pot on it** | 65% (13/20) | **65% (13/20)** | **95% (19/20)** | **+30 pp** |
| **T3** | **put the black bowl in the bottom drawer and close it** | 55% (11/20) | **30% (6/20)** | **85% (17/20)** | **+55 pp** |
| T4 | put the white mug on the left plate & yellow-white mug on right | 40% (8/20) | 0% (0/20) | 75% (15/20) | +75 pp |
| **T5** | **pick up the book and place it in the back compartment of caddy** | 90% (18/20) | **25% (5/20)** | **95% (19/20)** | **+70 pp** |
| T6 | put the white mug on the plate & chocolate pudding to the right | 45% (9/20) | 15% (3/20) | 80% (16/20) | +65 pp |
| T7 | put both the alphabet soup and the cream cheese box in the basket | 65% (13/20) | 5% (1/20) | 65% (13/20) | +60 pp |
| T8 | put both moka pots on the stove | 15% (3/20) | 0% (0/20) | 80% (16/20) | +80 pp |
| T9 | put the yellow and white mug in the microwave and close it | 45% (9/20) | 0% (0/20) | 90% (18/20) | +90 pp |
| **Mean** | **10-Task Average (200 episodes)** | **56.0%** (112/200) | **18.0%** (36/200) | **78.0%** (156/200) | **+60.0 pp** |

- **T5 Student 温度扫描（20 初态）**：`T=0.0: 25% (5/20)`、`T=0.7: 20% (4/20)`、`T=0.8: 15% (3/20)`、`T=1.0: 10% (2/20)`、`T=1.6: 0% (0/20)`。

---

## 三、Phase 2A：T5 首次 12 轮四方法闭环训练与异常暴露

**配置**（v1 引擎 [`src/libero10_srpo_opd_v1.py`](../src/libero10_srpo_opd_v1.py)）：任务 `T5`、`train 0–29`、`val 30–49`（20 初态）、`rounds=12`、`groups_per_round=4 × G=8`、`T_stu=0.7`、`T_tea=0.7`、`lr=2e-5`、`lam_opd=0.25`、`kl_stop=0.025`。

数据来源：[`results/phase2a_t5_v1/`](../results/phase2a_t5_v1/)

| 方法 | 机器 | Val SR 轨迹 (R0 → R2 → R4 → R6 → R8 → R10 → R12) | 累计教师查询 (Chunks) | 省教师% | 全败组比例 | 最大 `st0_err` |
|---|---|---|---|---:|---:|---:|
| `full_opd` | RTX 4090 | `5% → 0% → 0% → 15% → 5% → 0% → 5%` | 22,412 / 22,412 | 0.0% | 62.5% | **13.67** 🔴 |
| `hard_routing` | RTX 4090 | `5% → 5% → 5% → 0% → 10% → 5% → 5%` | 19,370 / 22,061 | 12.2% | 60.4% | **13.67** 🔴 |
| `grpo` | RTX 5090 | `10% → 15% → 5% → 5% → 10% → 15% → 10%` | 0 / 22,656 | 100.0% | 66.7% | **2.64** 🔴 |
| `grpo_fail_opd` | RTX 5090 | `10% → 10% → 0% → 10% → 10% → 10% → 0%` | 20,345 / 22,435 | 9.3% | 60.4% | **15.34** 🔴 |

**结论**：4 组方法全部出现平台停滞（Case D），立即暂停原定 Phase 2B，进入深度离线审计。

---

## 四、三项系统离线审计（Audits A/B/C）与 v2 引擎重构

审计代码：[`src/run_offline_audits.py`](../src/run_offline_audits.py)，结构化数据：[`results/offline_audits/offline_audits_summary.json`](../results/offline_audits/offline_audits_summary.json)。

### 4.1 Audit A：定位 `st0_err = 13.67–15.34` 的精确根因（BF16 Batch-Size 内核漂移）
在 RTX 4090 与 RTX 5090 两机分别隔离测试发现：
- 在**相同 `B=4`** 下：`with_grad + gradient_checkpointing`、`CPU offload 重载后`、`batch 排列打乱/混排` 与 `B=4 old_lp` 的偏差全部为精确 **`0.000000`**（`k3_kl = 0.000000`, `clip_frac = 0.00%`）。
- **仅改变 batch size（Rollout `B=8` → 训练 `B=4` 或 `B=4 → B=1`）**：83 层 BF16 Transformer 误差累积导致单步 `max|r-1| = 0.78–1.81`（1,900 chunk 上达 `13.67–15.34`）、虚假 `k3_kl = 0.005–0.017`、虚假 `clip_frac = 4–7%`。由于 `96%` 的 `A_OPD < 0`，而 PPO 在 `A < 0` 时**不裁剪 `r > 1.28`**，导致 ~15× 的虚假重要性比率噪声被无裁剪地直接注入梯度！

### 4.2 Audit B：跨机同输入数值一致性（RTX 4090 vs RTX 5090）
在完全相同的 `T5 init=0` 渲染观测下比对两台机器：
- LIBERO 渲染 RGB 差异：`max = 0.00, mean = 0.0000, diff_px = 0.00%`；预处理张量差异：`0.000000`。
- Teacher 同图推理：56 个动作 token `argmax` 一致率 **`100.0% (56/56)`**，物理动作差异 **`0.00000`**，`mean_logit_diff = 0.178`，`KL(T=1) = 0.00334`。
- Student 同图推理：`argmax` 一致率 **`98.2% (55/56)`**，首步物理动作差异 **`0.00000`**，chunk 最大动作差 `0.0329`，`KL(T=1) = 0.00254`。
- **判定**：无渲染或预处理 bug；Phase 2A 的 `R0: 1/20 vs 2/20` 属于 Ada vs Blackwell 正常 BF16 舍入在 520 步闭环下的放大，正式多 seed 实验需交换机器配对。

### 4.3 Audit C：教师温度扫描（固定 `G=8` Student `T=0.7` Rollout，`N=256` chunks，`stu_ent=0.268`）

| `T_teacher` | `tea_ent` | `opd_raw_mean` | `std` | `p05` | `clip@5%` | `pos%` | `exact_RKL` | `exact_FKL` | `argmax_match` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.7 | 2.196 | -3.245 | 4.275 | -9.30 | 18.6% | 4.4% | 3.254 | 13.668 | 37.9% |
| 1.0 | 2.853 | -2.951 | 3.011 | -7.00 | 13.3% | 3.4% | 2.961 | 15.817 | 37.9% |
| 1.3 | 3.307 | -2.919 | 2.394 | -6.07 | 10.5% | 2.7% | 2.929 | 17.847 | 37.9% |
| 1.6 | 3.662 | -2.973 | 2.058 | -5.61 | 9.1% | 2.2% | 2.984 | 19.886 | 37.9% |

### 4.4 v2 训练引擎修复清单（[`src/libero10_srpo_opd_v2.py`](../src/libero10_srpo_opd_v2.py)）
1. 全前向路径统一 `fixed_batch_size=4` padding/切片；
2. 引入 `valid_action_mask [M, 8, 7]` 严格屏蔽终局 chunk 内未执行的尾步；
3. Pre-step KL 早停（在 `optimizer.step()` 之前拦截超阈步，记录 `skipped_mb_kl`）；
4. 每轮强制检查并记录 `step0_ratio_max_err`（`opt_steps==0` 时写 `null` 而非假 `0.0`）；
5. 修复等预算时间步路由对照（`stall_entropy` / `stall_random` 无放回 / `stall_uniform` 共享完全相同的每轨迹预算 $K_i$，内置 `--unit-test-routing` 实测通过：`132/450` 精确相等）；
6. 新增固定验证状态 256-bin 精确 `val_stu_tea_rkl / fkl / argmax_match` 监控（预算单独计入 `diag_teacher_chunks`）；
7. 支持可插拔 OPD 损失：`sampled_ppo` / `exact_rkl` / `exact_fkl`，以及严格 `val 30–39 / test 40–49` 划分。

---

## 五、Phase 2-Diag 0：任务重筛（`T2 / T3 / T5`）

代码：[`src/phase2_diag0_screen.py`](../src/phase2_diag0_screen.py)，原始数据：[`results/phase2_diag0/`](../results/phase2_diag0/)（严格仅用 `0–29` 和 `30–39`，`40–49` 零触碰）。

| 任务 | Train Greedy (0–29) | Val Greedy (30–39) | Rollout (10×8, T=0.7) | F/M/S 组 | 混合组% | 全败组% | 成/败均长 | Hard Routing 省教师 | Temporal 省教师 | Teacher (T=0.0/1.0/1.6 All40) |
|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| **T2** | **19/30 (63.3%)** | **6/10 (60.0%)** | **43/80 (53.8%)** | **1/8/1** | **80%** | **10%** | 252/520 | **36.3%** | **74.5%** | **87.5% / 85.0% / 87.5%** |
| **T3** | 5/30 (16.7%) | 4/10 (40.0%) | 22/80 (27.5%) | 3/7/0 | 70% | 30% | 293/520 | 17.8% | 68.3% | 85.0% / 75.0% / 72.5% |
| **T5** | 7/30 (23.3%) | **0/10 (0.0%)** | 17/80 (21.2%) | 6/4/0 | 40% | **60%** | 276/520 | 12.7% | 67.9% | **95.0% / 97.5% / 95.0%** |

- **结论**：**T2 6/6 全达标**，是最干净的路由效率主测试任务；**T5** 的 `Val=0/10` + `60%` 全败组解释了 Phase 2A 停滞，同时因其 Teacher 高达 `97.5% (Val 10/10)`，适合作为高上限困难蒸馏对照任务。

---

## 六、Phase 2-Diag 1：v2 引擎基础 `full_opd` 蒸馏验证（8 轮）

**配置**：v2 引擎、`fixed B=4`、`T_stu=0.7`、`T_tea=1.0`、`T_eval=0.0`、`lr=2e-5`、`lam_opd=0.25`、`kl_stop=0.025`、`rounds=8`、`--diag-val-kl`、`--test-inits ""`。同机同任务成对比较 `sampled_ppo` vs `exact_fkl`。  
数据来源：[`results/phase2_diag1/`](../results/phase2_diag1/)

| 实验（机器） | Val SR (R0→R2→R4→R6→R8) | Rollout SR (R1–4→R5–8) | 固定状态 RKL | 固定状态 FKL | argmax 一致率 | 更新步 / KL早停 | max `st0_err` |
|---|---|---|---|---|---|---|---:|
| **T2 `sampled_ppo`** (4090) | `6/10 → 3/10 → 4/10 → 3/10 → 4/10` | `52.3% → 43.8%` | `3.602 → 3.255` | `9.054 → 8.518` | `47.6% → 49.6%` | `32/32` (`0/8`) | **`0.000000`** |
| **T2 `exact_fkl`** (4090) | `6/10 → 7/10 → 5/10 → 4/10 → 4/10` | `54.7% → 46.1%` | `3.602 → 3.376` | `9.054 → 7.579` | `47.6% → 48.0%` | `12/32` (**`8/8`**) | **`0.000000`** |
| **T5 `sampled_ppo`** (5090) | `0/10 → 0/10 → 0/10 → 0/10 → 1/10` | `10.9% → 23.4%` | `2.650 → 2.428` | `12.930 → 12.653` | `45.9% → 49.4%` | `32/32` (`0/8`) | **`0.000000`** |
| **T5 `exact_fkl`** (5090) | `0/10 → 0/10 → 0/10 → 0/10 → 0/10` | `13.3% → 22.7%` | `2.650 → 2.576` | `12.930 → 10.863` | `45.9% → 45.2%` ↓ | `12/32` (**`8/8`**) | **`0.000000`** |

**暴露出的核心反常现象**：
- `step0_ratio_max_err` 全部 32 轮精确归零，数值稳定性完全解决；
- 但 T2 上两种 `full_opd` 均从 `6/10` 跌至 `4/10`；`exact_fkl` 8/8 轮全部在第 1–2 步撞爆 `kl_stop`，甚至在 T5 上 `FKL` 下降 `2.07` 但 `argmax` 一致率反而下降（`45.9% → 45.2%`）；`sampled_ppo` 在 T2 上 `opd_pos_frac` 仅 `8.7–11.4%`、`p50 = -1.7 ~ -2.5`、`p95 = +0.01`。

---

## 七、根因突破：长程失败轨迹上的「教师 OOD 盲区」

我们精读了 **VLA-OPD 原论文 (`arXiv:2603.26666`)** 与 **SimpleVLA-RL 源码 (`modeling_prismatic.py` / `rob_rollout.py` / `dp_rob.py`)**，并在 RTX 4090 上运行了 [`src/diag_stop_and_grad.py`](../src/diag_stop_and_grad.py)（完整输出见 [`results/offline_audits/diag_stop_and_grad_output.txt`](../results/offline_audits/diag_stop_and_grad_output.txt)）：

### 7.1 先排除前向与反向代码嫌疑
1. **梯度流核验通过**：`vision_backbone`、`projector`、`language_model.model`、`lm_head` 全部 439 个 LoRA 模块均有正常非零梯度。
2. **`STOP_INDEX=2` 实测排雷**：虽然 SimpleVLA-RL 代码末尾拼接 `STOP_INDEX=2`，但在当前权重上实测显示 `NO_STOP` 在 T2 Val 上 **Teacher 10/10 (100%)、Student 6/10 (60%)**，而加上 `STOP_INDEX=2` 反而令 **Teacher 暴跌至 6/10 (60%)、Student 5/10 (50%)** → 证实必须保持当前 `NO_STOP` 实现。

### 7.2 决定性发现：逐状态 Teacher 熵拆解（T2 真实 Rollout，`T=1.0`）

| 状态阶段 | Student 熵 (`T=1.0`) | **Teacher 熵 (`T=1.0`)** | 师生 argmax 一致率 | 物理与优化解释 |
|---|---:|---:|---:|---|
| 成功轨迹 (`c0..c22/24`) | `0.02 – 0.37` | **`0.08 – 0.17`** | `39% – 88%` | 教师全程高度笃定（in-distribution） |
| 失败轨迹起点 (`c0/65`) | `0.06 – 0.09` | **`0.07 – 0.08`** | `86% – 88%` | 尚未偏离 |
| 失败轨迹早期偏离 (`c19/65`) | `0.19 – 0.58` | **`0.10 – 0.56`** | `36% – 62%` | **黄金纠错窗口**：学生偏离，教师仍确信如何救回 |
| 失败轨迹中段 (`c39/65`) | `0.35 – 0.66` | **`2.51 – 3.68`** 🔴 | `21% – 46%` | **教师 OOD 失明** |
| 失败轨迹末段 (`c61/65`) | `0.48 – 0.61` | **`4.37 – 4.50`** 🔴🔴 | `18% – 20%` | **教师退化为均匀噪声**（最大熵 `ln 256 = 5.54`） |

### 7.3 机制总结与对 VLA-SRPO 论文叙事的跃升
1. **为什么 Naive Full-OPD 在长程任务失败**：520 步失败轨迹中，**超过 55% 的帧处于深 OOD 死状态（`c30..c65`）**，连 100% 成功率的专家教师自己也从未访问过，输出分布退化为近均匀噪声（`tea_ent = 3.5–4.5`）。
   - 对 `exact_fkl`：盲区帧 FKL 比正常帧大 10 倍，主导梯度迫使学生抹平分布，1 步即炸穿 `kl_stop`，印证了 VLA-OPD Fig. 4 对 Forward-KL 在 OOD 状态熵爆炸的理论分析；
   - 对 `sampled_ppo`：后段盲区帧注入大量 `-4.0` 噪声负奖励，且前段有效帧上因 `T_stu=0.7` 过尖（`top1_p=92%`）与 `T_tea=1.0` 失配，导致 90% token 只有负惩罚几乎无正牵引（`p95 = +0.01`），持续压坏学生原有正确贪婪动作。
2. **论文创新点自然跃升**：
   - 从最初的「为了省教师查询而跳过部分帧」，升华为更有深度的核心命题：**长程 VLA 在线蒸馏中，全轨迹查询不仅是冗余开销，更因 Late-Stage Teacher Epistemic Collapse 而有害**；
   - **VLA-SRPO v2（轨迹级成功走 GRPO + 失败轨迹事前早期窗口时间步路由 + 教师置信门控 `tea_ent <= tau`）**，有望在**节省 60–75% 教师查询**的同时，在闭环成功率上**直接超越 Full-OPD**。

---

## 八、Phase 2-Diag 2：对齐 RLinf 原生 Reverse-KL 与解耦 SRPO（30 轮完整终盘 + EMA 梯度平衡）

### 8.1 对照 RLinf 官方源码定位 Phase 2-Diag 1 失灵的 5 项根因
核验 RLinf 官方源码（`compute_opd_actor_loss`、`compute_opd_advantages`、`embodied_fsdp_actor_worker.py`、`libero_10_opd_openvlaoft.yaml`）后，确认 Phase 2-Diag 1 未能复现原生 VLA-OPD 的 5 项关键差异：
1. **损失形式**：官方为纯策略梯度 `masked_mean_ratio(-logprobs * opd_rewards.detach())`，无 PPO ratio/clip、无 `kl_stop`、无 `[-5, 5]` 裁剪、无 `0.25` 缩放；
2. **师生温度失配**：官方 rollout、教师打分、Actor 更新严格共用 **`T=1.6`**；Phase 2-Diag 1 误用 `T_stu=0.7 / T_tea=1.0`，即使师生 logits 完全一致也会产生负偏移惩罚正确动作；
3. **损失聚合口径**：官方采用 `token-mean`（分母为该 step 全部有效动作 token 数）；
4. **更新规模与权重衰减**：官方采用 `weight_decay=0.01`, `grad_clip=1.0`，并持续训练 30–50+ 轮；
5. **SRPO 损失解耦**：将 SRPO 改写为严格独立的双分支目标：
   $$\mathcal{L}_{\mathrm{SRPO}} = \mathcal{L}_{\mathrm{GRPO}}^{\mathrm{success}} + \lambda \, \mathcal{L}_{\mathrm{NativeOPD}}^{\mathrm{failure}}$$
   并采用无额外 GPU 显存开销的**分分支累积 + CPU 暂存**实现，精确记录每步 `grpo_grad_norm`、`opd_grad_norm`、`grad_cosine`、`succ_token_frac`、`nonzero_grpo_token_frac` 与 `all_succ_group_frac`。

### 8.2 完整 30 轮双 Seed 配对终盘结果（Task 2，同机同卡配对，`test 40–49` 封存）
统一配置：`T2`、`rounds=30`、`8 groups × 4 trajs = 32 trajs/rd`、`T_stu=T_tea=1.6`、`lr=5e-6`、`wd=0.01`、`grad_clip=1.0`、`opd_clip=0`、`kl_stop=0`、`agg_mode=token_mean`、`eval_temps=0.0,1.6`（每 3 轮）。全部 120 轮 `max_st0 = 0.00000` 零漂移：

| 组别（Seed / GPU） | 进度 | Val `T=0.0` (R3..30均 / 近3次 / 终轮) | Val `T=1.6` (R3..30均 / 近3次 / 终轮) | Rollout SR (`全期` / `R1-10→R11-20→R21-30`) | RKL 降幅 & `am` | 累计教师节省 | `gn_g / gn_o` & `cos` |
|---|---|---:|---:|---|---|---|---|
| `seed42_4090_full_native_opd` | ✅ 30/30 | `42.0%` / `50.0%` / `50%` | `40.0%` / `43.3%` / `40%` | `53.8%` (`48.4→53.8→59.1%`) | `-0.451` (`50.6→55.4%`) | `0.0%` | `0.000 / 3.519` / — |
| `seed42_4090_srpo_decoupled` | ✅ 30/30 | **`48.0%`** / **`56.7%`** / `40%` | **`47.0%`** / `36.7%` / **`50%`** | `53.4%` (`51.3→51.6→57.5%`) | `-0.308` (`50.6→54.0%`) | **34.5%** | `0.288 / 2.817` (`9.8×`) / `-0.012` |
| `seed43_5090_full_native_opd` | ✅ 30/30 | `51.0%` / **`56.7%`** / `50%` | `56.0%` / **`70.0%`** / **`80%`** | `53.4%` (`51.9→51.6→56.9%`) | `-0.285` (`40.6→43.0%`) | `0.0%` | `0.000 / 3.112` / — |
| `seed43_5090_srpo_decoupled` | ✅ 30/30 | `47.0%` / `46.7%` / `50%` | `55.0%` / `50.0%` / `60%` | **`54.2%`** (`55.6→50.3→56.6%`) | `-0.200` (`40.6→41.6%`) | **35.3%** | `0.246 / 2.495` (`10.1×`) / `-0.007` |
| **双 Seed 均值：Full OPD** | 30/30 | `46.5%` / **`53.3%`** / `50.0%` | `48.0%` / **`56.7%`** / **`60.0%`** | `53.60%` (`50.2→52.7→58.0%`) | **`-0.368`** | `0.0%` | — |
| **双 Seed 均值：SRPO** | 30/30 | **`47.5%`** / `51.7%` / `45.0%` | **`51.0%`** / `43.3%` / `55.0%` | **`53.80%`** (`53.4→50.9→57.0%`) | `-0.254` | **34.9%** | **10.0×** / `-0.009` |
| `seed42_h20_srpo_gradbal_ema` | R22/30 | `51.4%` / `46.7%` / `40%` | `48.6%` / `56.7%` / **`70%`** | `53.0%` (R22 达 `68.8%`) | `-0.079` (`41.3→42.0%`) | **35.2%** | raw `0.30/2.84`→w `0.30/0.31` |

### 8.3 核心机理发现
1. **10× 跨分支梯度失衡 + 近似正交（无明显方向冲突）**：在两颗 Seed 共 60 轮中，$\|g_{\mathrm{OPD}}\| / \|g_{\mathrm{GRPO}}\|$ 长期稳定在 `9.8×–10.1×`，而梯度余弦为 `-0.012 / -0.007`。当成功率升至 `71.9%`（s42 R25，全成功组占 `50%`）时，由于全成功组 GRPO 优势归零，失衡反升至 **15.6×**。
2. **强制 EMA 1:1 梯度平衡（H20 `SRPO-GradBal`）的诊断结论**：在 96G H20 上实测发现 `torch 2.14.1+cu130` 的 `to_cpu()/to_gpu()` 会引发 `1.346 nat` 漂移，新增 `--no-offload` 师生同驻后彻底修复至 `st0=0.00000`。EMA 平衡将 `lam` 稳定在 `0.10–0.13` 并精确实现 `w_g ≈ w_o`，但将 OPD 压低近 9 倍后，固定态 RKL 21 轮仅降 `-0.079`，表明**强行压低教师信号会减慢知识吸收，核心矛盾是 Sampled RKL 自身的高采样方差**。

---

## 九、Phase 2-Diag 3（进行中）：Exact 256-bin Reverse-KL 精确分布蒸馏

### 9.1 理论依据（GKD + OpenVLA-OFT 并行 chunk 精确分解）
在 OpenVLA-OFT 并行双向 8-chunk 解码中，同一 chunk 内 56 个动作 token 条件独立且每个维度仅 256 个离散桶，因此全桶 **Exact Reverse-KL** $\sum_{b=1}^{256} P_\theta(b)\log(P_\theta(b)/Q(b))$ 是无近似的精确 chunk 级 Reverse-KL，也是 Sampled Reverse-KL 梯度的精确 Rao-Blackwell 零方差期望（自动减基线 $D_{\mathrm{RKL}}$，并消除单轮内第 2–4 步的旧 `old_lp` 过时偏差，且零额外教师前向开销）。

### 9.2 初步实验观察（R4–R5 / 30 实时快照，与 Phase 2-Diag 2 构成严格 2×2 控制变量矩阵）
- **OPD 原始梯度范数下降 48%–58%**：在逐条完全相同的 R1 轨迹上，Full OPD `gn_o` 从 `4.04 / 3.48` 降至 **`2.10 / 1.71`**（降幅 `48% / 51%`）；SRPO `gn_o` 从 `2.70 / 2.20` 降至 **`1.25 / 0.92`**（降幅 `54% / 58%`），**无需显式归一化即令跨分支梯度范数比从 `7.2×–9.2×` 自动缩至 `3.3×–3.8×`**（前 4–5 轮均值 `4.1×–4.2×`）。注：此处为单步原始梯度范数实测值，严格区分于跨步梯度方差。
- **前 3 轮固定诊断状态上的 RKL 降幅达到 1.57×–2.16×**：基于原始 `eval.csv` 复算，R0→R3 降幅由 Sampled RKL 的 `-0.0274 / -0.0206 / -0.0187 / -0.0142` 增至 **`-0.0533 / -0.0417 / -0.0293 / -0.0307`**（依次为 `1.95× / 2.02× / 1.57× / 2.16×`；双种子均值：Full OPD `1.79×`、SRPO `2.08×`），且 s42 Full OPD 在 R3 未重现此前降至 `20%` 的大幅回落。
- **固定诊断集的设计局限（重要自查记录）**：当前 `libero10_srpo_opd_v2.py`（L1581–1599）的固定态 RKL 仅来自单个验证布局（`init 30`）的 2 条初始轨迹 × 16 帧 = **32 个状态**。因此同机器配对比较有效，但跨机器绝对 RKL（`4090: 2.241` vs `5090: 2.475` vs `H20: 2.504`）受初始两条轨迹分叉混杂。下一阶段将改为**预先缓存、跨机共享的 640 状态固定诊断集**（全部 10 个验证布局 × 4 条轨迹 × 16 帧，按成败及早中晚阶段分层统计，教师分布仅需离线计算一次）。
- **下一步**：完整跑完当前 Phase 2-Diag 3 四卡与 H20-1 的 30 轮实验，先厘清 Exact RKL、失败条件筛选与任务成功率之间的关系，暂不叠加新算法组件（JS / 熵门控 / 新梯度归一化）。

---

## 十、相关文献核对与差异定位
- **Sample-Routed SRPO** ([arXiv:2604.02288](https://arxiv.org/abs/2604.02288))：LLM 领域提出成功 GRPO + 失败自蒸馏路由（采用 JS 散度）。
- **VLA SRPO (V-JEPA 2)**：*SRPO: Self-Referential Policy Optimization for Vision-Language-Action Models*（世界模型进展奖励，与本仓库路由机制不同）。
- **VLA-OPD** ([arXiv:2603.26666](https://arxiv.org/abs/2603.26666)) & **GKD** ([arXiv:2306.13649](https://arxiv.org/abs/2306.13649)) & **ReOPD** ([arXiv:2612.26675](https://arxiv.org/abs/2612.26675)) & **VLA-MOPD** ([arXiv:2611.12286](https://arxiv.org/abs/2611.12286))：分别代表 VLA Sampled Reverse-KL OPD、全词表 Exact RKL/JS OPD 以及阶段自适应 OPD+RL（ReOPD 报 LIBERO-Long 95.2%）。
- **UA-OPD** (Diff4RL @ RSS 2026W) & **SCOUT** ([arXiv:2609.38360](https://arxiv.org/abs/2609.38360))：分别研究具身策略教师不确定性截断与长前缀教师熵差距问题。
- **梯度平衡相关**：GradNorm ([arXiv:1711.02257](https://arxiv.org/abs/1711.02257))、Follow the Bisector ([arXiv:2007.06937](https://arxiv.org/abs/2007.06937))、GAPO ([arXiv:2507.01915](https://arxiv.org/abs/2507.01915))、Outcome-Routed dLLM ([arXiv:2610.19271](https://arxiv.org/abs/2610.19271))。
