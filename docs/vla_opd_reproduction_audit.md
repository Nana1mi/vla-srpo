# VLA-OPD Reproduction & Student/Teacher Alignment Audit (Phase 0-E & 0-F)

**Date**: 2026-12-26 (Phase 0 Audit — No New Formal Post-Training Launched; Protected Test Inits `[40..49]` Strictly Sealed)  
**Companion Report**: [teacher_78_root_cause.md](file:///C:/Users/rog/.gemini/antigravity/scratch/vla-srpo/docs/teacher_78_root_cause.md)  
**Machine-Readable Master Summary**: [summary.json](file:///C:/Users/rog/.gemini/antigravity/scratch/vla-srpo/results/teacher_alignment/summary.json)  
**Target Benchmark**: LIBERO-Long (`libero_10`, 10 tasks × 50 official initial states)  
**Reference Paper**: *VLA-OPD: Bridging Offline SFT and Online RL for Vision-Language-Action Models via On-Policy Distillation* (`arXiv:2603.26666v1`, 2026-03-27; Project Page: `https://irpn-lab.github.io/VLA-OPD/`)

> **证据分级规范**：本文所有关键事实均显式标注来源等级：`[论文明确说明]`、`[官方源码确认]`、`[本地实验验证]`、`[合理推测]`、`[尚未确认]`。凡 VLA-OPD 原论文正文未披露的参数均严格标为 **`Unknown`**，不将推测写作论文设定。

---

## 1. Phase 0-E (7.1)：学生模型核查（`Haozhan72/Openvla-oft-SFT-libero10-traj1`）

### 1.1 来源、结构与校验结果 `[官方源码确认 + 本地实验验证]`

- **VLA-OPD 论文公开状态检查**：经核查 `arXiv:2603.26666` 与项目主页 `irpn-lab.github.io/VLA-OPD/`，截至本次审计时**仅有 `v1` 版本（无 Appendix）**，**尚未公开发布官方代码仓库、配置文件或模型权重链接** `[论文明确说明 / 尚未确认]`。
- **因此对我们使用的学生模型 `Haozhan72/Openvla-oft-SFT-libero10-traj1` 严格定性为「高度匹配的候选模型」**，不得宣称与 VLA-OPD 论文所用 checkpoint 逐字节完全一致。

| 核查维度 | 核实结果 | 证据来源 |
|---|---|---|
| HF 仓库与所属集合 | `Haozhan72/Openvla-oft-SFT-libero10-traj1`（归属 `SimpleVLA-RL` 作者 `Haozhan72` 的官方 SimpleVLA-RL HF Collection） | `[官方源码确认]` |
| 上游基底 `_name_or_path` | `/mnt/petrelfs/lihaozhan/Models/openvla-7b-base` | `[本地实验验证]` |
| SFT 配方线索（由同源 RL 模型 `_name_or_path` 反向证实） | `openvla-7b-base+libero_10_no_noops+b8+lr-0.0005+lora-r32+dropout-0.0--image_aug--parallel_dec--8_acts_chunk--dis_acts--org_mlp--3rd_person_img--now--nos--traj10--30000_chkpt`（每任务 1 条示范、10 任务共 `traj10`、batch=8、lr=5e-4、LoRA r=32 已合并回权重、30,000 步、单第三人称视角 `--3rd_person_img`、无 wrist `--now`、无 proprio `--nos`、开启 `--image_aug` 随机 0.9 裁剪增强） | `[本地实验验证]` |
| 架构与动作表示 | `OpenVLAForActionPrediction`（OpenVLA-OFT 离散变体），256-bin 离散动作 token（`31744..31999`），parallel decoding，**8-step action chunk × 7D = 56 action tokens**，无连续 action head、无 proprio projector、无 value head | `[本地实验验证]` |
| 权重格式与完整性 | 4 shards `BF16`（15.08 GB），`982` 个参数键，加载零 `missing_keys` / `unexpected_keys` / `mismatched_keys` | `[本地实验验证]` |
| 与两教师的配置一致度 | `dataset_statistics.json`（SHA-256 `dbe516987e812441`）、`preprocessor_config.json`（`bd024783fb785cbd`）、`tokenizer_config.json`（`f5f1d3ed015ebb71`）与 RLinf 教师及 SimpleVLA-RL 教师**三者完全逐字节一致**；`modeling_prismatic.py`（`538c9ab87b470aa0`）与 SimpleVLA-RL 教师完全一致 | `[本地实验验证]` |
| 官方与本地初始成功率 | VLA-OPD 论文报告 1-traj SFT Student 为 **`17.3%`** `[论文明确说明]`；RLinf 模型卡明确声明以此模型为基座、报告其 LIBERO-Long 为 **`14.92%`** `[官方源码确认]`；我们本地在 `inits 0..19`（旧 wrapper Greedy）实测 **`18.0% (36/200)`**，在 `val 30..39`（`n=100`）双管线三温度实测 **`11.0%–17.0%`**（Greedy：SimpleVLA 管线 `11.0%`、RLinf 管线 `13.0%`；`T=1.0`：`17.0% / 15.0%`；`T=1.6`：`13.0% / 11.0%`），在 `inits 0..4` 筛查中为 `10.0%`（SimpleVLA 管线）/ `18.0%`（RLinf 管线） | `[本地实验验证]` |

**结论**：尽管 VLA-OPD 论文未公布具体 HF repo ID，但 `Haozhan72/Openvla-oft-SFT-libero10-traj1` 是 SimpleVLA-RL 官方 1-traj SFT 权重、亦被 RLinf 官方直接采用，其架构、数据量（1 demo/task）、归一化统计与初始成功率（~11–18%）与 VLA-OPD 论文（`17.3%`）高度吻合，是当前公开社区中**最可靠的「高度匹配候选学生模型」** `[官方源码确认 + 本地实验验证]`。

---

## 2. Phase 0-E (7.2)：双教师核查与逐项对比

已将 `Haozhan72/openvla-oft-libero10-traj1-rl` 完整下载缓存至 LB18 (`/home/sunjz/srpo_oft/models/openvla-oft-libero10-traj1-rl`，7 shards `FP32`，30.16 GB)，并完成：
1. 配置文件与 256×7 动作反归一化校验（`results/teacher_alignment/numerical_parity/action_pipeline_audit_3models.json`）；
2. 30 冻结观测逐层前向数值审计（`results/teacher_alignment/numerical_parity/simplevla_parity_summary.json`）；
3. `inits 0..4 (n=50)` 跨管线筛查、`inits 0..19 (n=200)` 与 `val 30..39 (n=100)` 正式配对闭环评测（合计非测试集 **`n=300`**，零触碰 `[40..49]`，零中断）。

### 2.1 双教师完整技术对比表

| 项目 | RLinf Teacher (`RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`) | SimpleVLA-RL Teacher (`Haozhan72/openvla-oft-libero10-traj1-rl`) | 证据来源 |
|---|---|---|---|
| **权重来源** | `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`（4 shards `BF16`, 15.09 GB, `987` keys 含 5 个推理不用的 `value_head.*`） | `Haozhan72/openvla-oft-libero10-traj1-rl`（SimpleVLA-RL 作者官方 post-RL 权重，7 shards `FP32`, 30.16 GB, `982` keys，加载进 GPU 转 `BF16` 占显存同样 ~15 GB） | `[官方源码确认 + 本地实验验证]` |
| **Base SFT** | `Haozhan72/Openvla-oft-SFT-libero10-traj1`（1-traj/task） | 同源 1-traj/task SFT（`--traj10--30000_chkpt`；README 注明 *"first fine-tuned OpenVLA-OFT on Libero10 using one trajectory per task and then applied SimpleVLA-RL"*） | `[官方源码确认 + 本地实验验证]` |
| **RL 方法** | GRPO（token-level, PPO clip `0.2 / 0.28`, `kl_beta=0.0`, `entropy_bonus=0`） | SimpleVLA-RL（verl GRPO, `clip_ratio_low=0.2, high=0.28`, `filter_accuracy [0.1, 0.9]`, `entropy_coeff=0`） | `[官方源码确认]` |
| **训练预算（官方脚本配置）** | `libero_10_grpo_openvlaoft.yaml`: `64 envs × 16 rollout_epoch`（`lr=2e-5`, FSDP, `T_train=1.6`），精确收敛步数未标 | `run_openvla_oft_rl_libero.sh`: `train_batch_size=64 × n_samples=8 = 512 traj/step`, `ppo_mini_batch_size=128`, `lr=5e-6`, `T=1.6`, `lora_rank=0` 全参 FSDP（VLA-OPD Fig.2 显示 GRPO 需 150+ steps） | `[官方源码确认 + 论文明确说明]` |
| **Action Head / 架构** | OpenVLA-OFT 离散 token head（无连续头），双向注意力 | OpenVLA-OFT 离散 token head（无连续头），双向注意力（`modeling_prismatic.py` 与学生 SHA-256 完全相同） | `[本地实验验证]` |
| **Action Chunk** | `8` steps × `7` dims = `56` tokens | `8` steps × `7` dims = `56` tokens | `[本地实验验证]` |
| **Action Bins** | `256` bins（token IDs `31744..31999`，255 centers） | `256` bins（token IDs `31744..31999`，255 centers） | `[本地实验验证]` |
| **Normalization** | `BOUNDS_Q99`, `unnorm_key=libero_10_no_noops`（SHA-256 `dbe516987e812441`），动作误差 `≤9.98e-9` | 完全相同（SHA-256 `dbe516987e812441`），动作误差 `≤9.98e-9` | `[本地实验验证]` |
| **原生推理前端协议** | **无 0.9 裁剪** `TVF.resize(224, BICUBIC)` + 无 JPEG + 剔除 `STOP(2)` + 左 pad 128 + `WAIT=15, dummy=0.0, max=512` | **JPEG 往返 + 0.9 面积中心裁剪**（`lanczos3 224` + `bilinear crop`）+ 保留 `STOP(2)` + 无左 pad + `WAIT=10, dummy=-1.0, max=512` | `[官方源码确认]` |
| **官方报告成功率** | **`90.93%`**（`T=1.6`, 500×2=1000 eps） | **`90.7%`**（VLA-OPD Table 2 SimpleVLA-RL Teacher 参考值；SimpleVLA-RL 源码默认 `val` Greedy `496` eps） | `[官方源码确认 + 论文明确说明]` |
| **本地原生实现成功率** | `inits 0..19 (n=200)`: **`92.00%` (`T=1.6`) / `91.50%` (Greedy)**<br>`val 30..39 (n=100)`: **`89.00%` (`T=1.6`) / `89.00%` (Greedy) / `88.00%` (`T=1.0`)**<br>**合并 `n=300`: `91.00%` (`T=1.6`) / `90.67%` (Greedy)** | `inits 0..19 (n=200)`: **`90.00%` (Greedy) / `89.50%` (`T=1.6`)**<br>`val 30..39 (n=100)`: **`90.00%` (Greedy) / `88.00%` (`T=1.6`) / `85.00%` (`T=1.0`)**<br>**合并 `n=300`: `90.00%` (Greedy) / `89.00%` (`T=1.6`)** | `[本地实验验证]` |
| **跨管线错配表现（`inits 0..4, n=50`）** | 跑在旧 0.9-crop + `WAIT=10, dummy=-1` 管线：**`76.0%` (`T=1.6`, `-20 pp`) / `66.0%` (Greedy, `-30 pp`)**；`n=300` 实测 `76.00%`（`-15.00 pp`, `p=1.03e-6`） | 跑在 RLinf 无裁剪 + `WAIT=15, dummy=0` 管线：**`76.0%` (Greedy, `-10 pp` vs 原生 `86.0%`)**；跑在旧 wrapper（0.9-crop + 去 STOP）为 `84.0%`（`-2 pp`） | `[本地实验验证]` |
| **30 态冻结观测动作熵（原生管线）** | `T=1.0`: `0.409`；`T=1.6`: `0.668`（分布更尖锐） | `T=1.0`: `0.908`；`T=1.6`: `1.299`（分布略平滑；`T=1.0` 交叉验证零 `missing/unexpected keys`，无裁剪切回 RLinf 管线时 `T=1.6 KL = 0.729–0.817`, argmax 翻转 `20.1%`） | `[本地实验验证]` |

> **关键发现（对称 2×2 管线定律）**：`[本地实验验证]`
> - **RLinf 教师**在 RLinf 无裁剪 + `WAIT=15, dummy=0` 上是 **`91.0%`** 专家，切到 0.9 裁剪 + `WAIT=10, dummy=-1` 掉到 **`76.0%`（`-15.0 pp`）**。
> - **SimpleVLA-RL 教师**在 SimpleVLA-RL JPEG + 0.9 裁剪 + `WAIT=10, dummy=-1` 上是 **`90.0%`** 专家，切到 RLinf 无裁剪 + `WAIT=15, dummy=0` 同样掉到 **`76.0%`（`-10.0 pp`）**。
> - **两教师均无法脱离各自训练时的图像裁剪与 settling 协议运行，但各自在原生管线下均稳定达到 `90%–91%`！**

---

## 3. Phase 0-E (7.3)：三模型 × 三温度统一评测汇总 `[本地实验验证]`

### 3.1 `val 30..39`（`n=100`）全矩阵与合并 `n=300`（`0..19 + 30..39`）成绩

*(严格未触碰受保护测试初态 `[40..49]`；所有运行均在 LB18 H20 GPU 5，`--no-offload`, `BF16`, `--batch-size 1`, 零中断完成。)*

| 模型 | 所用管线 | `Greedy (T=0.0)` | `T=1.0` | `T=1.6` | 合并 `n=300` (`T=0.0` / `T=1.6`) | 官方参考 |
|---|---|---:|---:|---:|---:|---:|
| **SFT Student** (`Haozhan72/Openvla-oft-SFT-libero10-traj1`) | SimpleVLA-RL 原生管线 | `11.0%` (11/100) | `17.0%` (17/100) | `13.0%` (13/100) | `inits 0..4`: `10.0%` (Greedy) | `17.3%` (VLA-OPD) |
| **SFT Student** (`Haozhan72/Openvla-oft-SFT-libero10-traj1`) | RLinf 原生管线 | `13.0%` (13/100) | `15.0%` (15/100) | `11.0%` (11/100) | `inits 0..4`: `18.0%` (Greedy) | `14.92%` (RLinf) |
| **RLinf Teacher** (`RLinf-OpenVLAOFT-GRPO-LIBERO-long`) | RLinf 原生管线 | `89.0%` (89/100) | `88.0%` (88/100) | `89.0%` (89/100) | **`90.67%` (272/300) / `91.00%` (273/300)** | **`90.93%`** (`T=1.6`) |
| **SimpleVLA-RL Teacher** (`openvla-oft-libero10-traj1-rl`) | SimpleVLA-RL 原生管线 | **`90.0%` (90/100)** | `85.0%` (85/100) | `88.0%` (88/100) | **`90.00%` (270/300) / `89.00%` (267/300)** | **`90.7%`** (VLA-OPD) |
| *(对照)* RLinf Teacher（旧错配 wrapper） | `ours_crop09 + WAIT=10, dummy=-1` | — | — | `77.0%` (77/100) | — / **`76.00%` (228/300)** | — |

**配对统计检验汇总（同一初态精确 McNemar 检验 & 10,000 次 bootstrap 95% CI）**：
- **RLinf 旧 wrapper vs RLinf 对齐（`n=300`, `T=1.6`）**：`76.00% → 91.00%`，`Δ = +15.00 pp`，95% CI `[+9.00, +20.67] pp`，`65 vs 20`，**`p = 1.03 × 10⁻⁶`**。
- **双教师正面对比（`n=300`，各自原生管线）**：
  - 各自最优解码（RLinf `T=1.6` `91.00%` vs SimpleVLA `Greedy` `90.00%`）：`Δ = +1.00 pp`，95% CI `[-3.67, +5.67] pp`，`26 vs 23`，**`p = 0.775`**（统计打平）。
  - 同温度 Greedy（RLinf `90.67%` vs SimpleVLA `90.00%`）：`Δ = +0.67 pp`，95% CI `[-4.00, +5.00] pp`，`25 vs 23`，`p = 0.885`（统计打平）。
  - 同温度 `T=1.6`（RLinf `91.00%` vs SimpleVLA `89.00%`）：`Δ = +2.00 pp`，95% CI `[-2.67, +6.33] pp`，`27 vs 21`，`p = 0.471`（统计打平）。
- **SFT Student 在两条管线下的配对对比（`val 30..39, n=100`）**：
  - Greedy: SimpleVLA `11.0%` vs RLinf `13.0%`（`Δ = +2.0 pp`, `p = 0.824`）；
  - `T=1.0`: SimpleVLA `17.0%` vs RLinf `15.0%`（`Δ = -2.0 pp`, `p = 0.832`）；
  - `T=1.6`: SimpleVLA `13.0%` vs RLinf `11.0%`（`Δ = -2.0 pp`, `p = 0.832`）。
  - **结论**：SFT 学生在两条原生管线上的起点能力**无统计差异（11%–17%）**。

### 3.2 合并 `n=300`（`inits 0..19 + 30..39`）逐任务成绩表

| Task | RLinf 旧 wrapper (`T=1.6`) | RLinf 原生 (`T=1.6`) | RLinf 原生 (`T=0.0`) | SimpleVLA 原生 (`T=0.0`) | SimpleVLA 原生 (`T=1.6`) | Student `val` (SimpleVLA / RLinf, Greedy) |
|---|---:|---:|---:|---:|---:|---:|
| T0 | 76.7% (23/30) | 73.3% (22/30) | 73.3% (22/30) | **86.7% (26/30)** | 83.3% (25/30) | 0/10 / 0/10 |
| T1 | 70.0% (21/30) | 86.7% (26/30) | **96.7% (29/30)** | **96.7% (29/30)** | 86.7% (26/30) | 2/10 / 0/10 |
| T2 | 86.7% (26/30) | **100.0% (30/30)** | **100.0% (30/30)** | 96.7% (29/30) | 93.3% (28/30) | 3/10 / 4/10 |
| T3 | 86.7% (26/30) | 90.0% (27/30) | **96.7% (29/30)** | **96.7% (29/30)** | 90.0% (27/30) | 2/10 / 3/10 |
| T4 | 40.0% (12/30) | **93.3% (28/30)** | 76.7% (23/30) | 63.3% (19/30) | 83.3% (25/30) | 0/10 / 0/10 |
| T5 | 96.7% (29/30) | **100.0% (30/30)** | **100.0% (30/30)** | 93.3% (28/30) | **100.0% (30/30)** | 0/10 / 1/10 |
| T6 | 83.3% (25/30) | **96.7% (29/30)** | 90.0% (27/30) | 90.0% (27/30) | 86.7% (26/30) | 1/10 / 1/10 |
| T7 | 66.7% (20/30) | 93.3% (28/30) | **100.0% (30/30)** | 96.7% (29/30) | 93.3% (28/30) | 1/10 / 1/10 |
| T8 | 83.3% (25/30) | 80.0% (24/30) | 73.3% (22/30) | **86.7% (26/30)** | 83.3% (25/30) | 2/10 / 2/10 |
| T9 | 70.0% (21/30) | 96.7% (29/30) | **100.0% (30/30)** | 93.3% (28/30) | 90.0% (27/30) | 0/10 / 1/10 |
| **Macro Avg** | **76.00% (228/300)** | **91.00% (273/300)** | **90.67% (272/300)** | **90.00% (270/300)** | **89.00% (267/300)** | **11.0% / 13.0%** |

### 3.3 严格区分三类温度（严禁混为一谈）

1. **训练 Rollout 采样温度（`T_rollout`）**：决定学生探索多样性与轨迹覆盖率。SimpleVLA-RL 与 RLinf 官方均使用 **`T_rollout = 1.6`** `[官方源码确认]`，保证早期弱学生不会在单条轨迹上卡死。
2. **OPD 蒸馏损失师生温度（`T_opd`）**：决定计算 Reverse-KL $\log \pi_{\text{tea}}(a_t|s_t; T_{\text{opd}}) - \log \pi_\theta(a_t|s_t; T_{\text{opd}})$ 时的分布锐度。**师生必须使用相同 `T_opd`**（否则会在零知识差距处引入人为温度偏移）；推荐与采样保持一致 **`T_opd = 1.6`**（或在 Route B 做 `T_opd = 1.0` vs `1.6` 独立消融）。
3. **闭环评测温度（`T_eval`）**：SimpleVLA-RL 官方评测采用 **`Greedy (T_eval = 0.0)`** `[官方源码确认]`；RLinf 官方采用 **`T_eval = 1.6`** `[官方源码确认]`。后续正式实验统一**以 `Greedy (T_eval = 0.0)` 为主口径、同时汇报 `T_eval = 1.6`**，彻底消除评测温度争议。

---

## 4. Phase 0-F：VLA-OPD 原论文训练协议逐项对齐（暂不训练）

### 4.1 22 项配置完整对齐表

| 配置项 | VLA-OPD 原论文 (`arXiv:2603.26666v1`) | SimpleVLA-RL 官方源码参考 (`PRIME-RL/SimpleVLA-RL`) | 我们当前实现 (`libero10_srpo_opd_v2.py` / Stage A) | 建议复现配置（Phase 1） |
|---|---|---|---|---|
| **Student checkpoint** | OpenVLA-OFT 1-traj SFT（LIBERO-Long `17.3%`）；具体 HF ID **`Unknown`** `[论文明确说明]` | `Haozhan72/Openvla-oft-SFT-libero10-traj1` `[官方源码确认]` | `Haozhan72/Openvla-oft-SFT-libero10-traj1` | `Haozhan72/Openvla-oft-SFT-libero10-traj1`（标注为高度匹配候选） |
| **Teacher checkpoint** | SimpleVLA-RL（LIBERO-Long `90.7%`）；具体 HF ID **`Unknown`** `[论文明确说明]` | `Haozhan72/openvla-oft-libero10-traj1-rl` `[官方源码确认]` | `RLinf-OpenVLAOFT-GRPO-LIBERO-long`（且旧代码前端错配） | **主选：`Haozhan72/openvla-oft-libero10-traj1-rl` + SimpleVLA-RL 原生管线**（备选/跨教师验证：RLinf 教师 + RLinf 原生管线） |
| **SFT demonstrations** | 每任务 1 条示范（LIBERO）；1,000 条/任务（RoboTwin2.0） `[论文明确说明]` | 每任务 1 条示范（`traj10`） `[官方源码确认]` | 同左 | 保持 `1 demo/task` 初始化 |
| **Task sampling** | **`Unknown`**（正文未明写单任务或 10 任务联合及每轮抽样方式；Table 2 按 suite 整体报告，`[合理推测]` 沿用 SimpleVLA-RL 10 任务联合） | LIBERO-Long 10 任务联合单模型，均匀遍历 10 任务 × 50 初态 `[官方源码确认]` | Stage A 10 任务每轮各 1 组（历史 53 份实验为单任务） | 10 任务联合单模型，每轮覆盖全部 10 任务（均衡分层抽样 `init ∈ 0..29` 或 Protocol A `0..49`） |
| **Batch size** | 主实验 **`64`**（*"following SimpleVLA-RL"*），消融实验 `32` `[论文明确说明]`；**`64` 是否已包含 `G=8` 在 VLA-OPD 论文中未展开确认，属于 `Unknown`（存在两种预算假设：512 轨/step vs 64 轨/step）** `[尚未确认]` | `data.train_batch_size = 64` prompts（`ray_trainer.py:480-587` 明确 `while len(valid_batch) < batch_size * n_samples` → **512 trajectories / step**） `[官方源码确认]` | Stage A：`10 groups × G=4 = 40 trajectories / round`（单卡显存/速度受限） | **优先 `G=8`（10 任务 × 1 组 × G=8 = `80` 轨/轮），拆 rollout microbatch；同时以 `trajectories / env_steps / optimizer_steps` 三重坐标记录预算** |
| **Group size (`G`)** | 主实验 **`8`**，消融 `G ∈ {2, 4, 8}` 并证实 `G=2, 4` 同样有效 `[论文明确说明]` | `data.n_samples = 8` `[官方源码确认]` | Stage A: `G=4`（v2 默认 `G=8`） | **主实验 `G=4`**（OPD 阶段论文本身证明 `G=4` 兼顾方差与效率，GRPO/SRPO 阶段每组 `4–8` 条保障组内成败对比；资源允许在 Route A/B/C 关键对比用 `G=8`） |
| **OPD loss** | **Sampled Reverse-KL 策略梯度**（Eq. 6–7 & Alg. 1）：$r_t = -(\log\pi_\theta(a_t|s_t)-\log\pi_{\text{tea}}(a_t|s_t))$，对 $r_t$ 内 $\log\pi_\theta$ 施加 `stop_gradient` `[论文明确说明]`；是否含代码级 PPO clip **`Unknown`** | N/A（SimpleVLA-RL 仅做 GRPO；RLinf 仓库中 `compute_opd_actor_loss` 为纯策略梯度无 clip `[官方源码确认]`） | Exact Reverse-KL（256-bin 全求和）& Native Sampled RKL 均已实现 | **Route A**: Native Sampled RKL（无 PPO clip，严格对应 Eq. 7）；**Route B/C**: Exact RKL（256-bin 闭式反向 KL） |
| **RL loss** | GRPO（Eq. 2 写出标准 PPO ratio clipping $\epsilon$ + 稀疏 0/1 组相对优势） `[论文明确说明]` | GRPO（`clip_ratio_low=0.2, high=0.28`, `filter_accuracy [0.1, 0.9]`, `entropy_coeff=0`） `[官方源码确认]` | GRPO（PPO clip `0.2/0.28`）/ SRPO（成功 GRPO + 失败 OPD） | **Route A & B**: 阶段二切换纯 GRPO；**Route C**: 阶段二切换 SRPO（成功 GRPO + 失败 Exact RKL OPD） |
| **Rollout temperature** | **`Unknown`** `[尚未确认]` | `actor_rollout_ref.rollout.temperature = 1.6` `[官方源码确认]` | `1.6` | **`1.6`**（严格对齐 SimpleVLA-RL & RLinf） |
| **Teacher temperature** | **`Unknown`** `[尚未确认]` | N/A | `1.6`（与学生对齐） | **`1.6`**（与学生 `T_rollout` 一致；另可在小规模消融验证 `T_opd=1.0`） |
| **Learning rate** | **`Unknown`** `[尚未确认]` | `actor.optim.lr = 5e-6`（全参 FSDP） `[官方源码确认]`；RLinf GRPO `lr = 2e-5` | `5e-6`（LoRA） | **LoRA 推荐 `1e-5`（或 `5e-6`–`2e-5` 2 点预检）**；若切全参 FSDP 则严格用 `5e-6` |
| **Optimizer** | **`Unknown`** `[尚未确认]` | AdamW（verl 默认 `betas=(0.9, 0.999), eps=1e-8`） `[官方源码确认]` | AdamW (`weight_decay=0.0`) | AdamW（`betas=(0.9, 0.999), wd=0.01` 或 `0.0`） |
| **LR scheduler** | **`Unknown`** `[尚未确认]` | `warmup_style = constant`（`lr_warmup_steps_ratio = 0.0`） `[官方源码确认]` | 恒定学习率（constant） | `constant`（与 SimpleVLA-RL 一致） |
| **LoRA rank** | **`Unknown`**（正文未说明全参还是 LoRA） `[尚未确认]` | **`lora_rank = 0`（全参 FSDP 微调）** `[官方源码确认]` | LoRA `r=32, alpha=16, target=all-linear` | **主线建议**：优先评估 LoRA `r=32, alpha=32`（`scale=1.0`，单卡 24–96 GB 均可跑且兼容 `all-linear`）vs **H20 4卡全参 FSDP**（若需冲刺 `78.9% → 90.2%` 原论文绝对高度，详见 §5） |
| **Trainable parameters** | **`Unknown`** `[尚未确认]` | 全部 7B 参数（vision + projector + LLM，~7.5B） `[官方源码确认]` | LoRA `all-linear`（~220M 参数，~2.9%） | 同上（明确在论文中披露 LoRA vs Full-FT 差异） |
| **OPD training steps** | Fig. 2(b) 显示 LIBERO-Long 约 **`50 steps`** 达 ~80%（`78.9%`），LIBERO-Object 仅 `10 steps` 达 >90% `[论文明确说明]` | N/A | Stage A: 80 rounds（每轮 40 trajs = 3,200 trajs） | 见 §4.2 精确换算：按轨迹/环境步数对齐（单卡 LoRA 至少 **3,200–6,400 trajs** / 4 卡 FSDP 对齐 **12,800–25,600 trajs**） |
| **GRPO training steps** | **`Unknown`**（正文仅给 `Distill + GRPO = 90.2%` 及 Fig.2(b) 虚线趋势，未写精确步数） `[尚未确认]` | `total_epochs=100`（VLA-OPD Fig.2(b) 基准 GRPO 跑 `150+` steps） `[官方源码确认 + 论文明确说明]` | 未做过 OPD 后接 GRPO 10 任务阶段二 | 从**同一个冻结 OPD checkpoint** 出发，Route A/B/C 共享完全相同环境步数预算（如 3,200–6,400 trajs） |
| **Update epochs** | **`Unknown`** `[尚未确认]` | `ppo_epochs = 1` `[官方源码确认]` | `ppo_epochs = 1` | **`1`**（保持严格近似 on-policy，防 Native Sampled RKL 偏移） |
| **Gradient accumulation / mini-batch** | **`Unknown`** `[尚未确认]` | `ppo_mini_batch_size = 128`（512 轨 / 128 = **每 step 4 次 optimizer update**） `[官方源码确认]` | 每轮 40 轨分 4–5 mini-batch（每轮 4–5 次更新） | 保持 **每 step 2–4 次 optimizer update**（控制 `approx_kl < 0.01`） |
| **Gradient clipping** | **`Unknown`** `[尚未确认]` | `grad_clip = 1.0` `[官方源码确认]` | `grad_clip = 1.0` | **`1.0`** |
| **Ratio clipping** | GRPO Eq. 2 含 $\epsilon$（数值 **`Unknown`**）；OPD Eq. 7 无 ratio clipping `[论文明确说明]` | `clip_ratio_low = 0.2`, `clip_ratio_high = 0.28` `[官方源码确认]` | GRPO `0.2 / 0.28`；OPD 无 clip | GRPO/SRPO-成功分支：`0.2 / 0.28`；OPD/SRPO-失败分支：**无 clip** |
| **Max episode length** | **`Unknown`** `[尚未确认]` | **`512`** 步（64 × 8 chunks） `[官方源码确认]` | 旧实现 `520` 步 | 统一修正为 **`512`** 步 |
| **Evaluation protocol** | **`Unknown`**（未说明 Greedy vs 采样、496 vs 500 局、训练与评测初态是否重叠） `[尚未确认]` | `val_batch_size = 496`（覆盖 500 官方初态）, `do_sample = False` (Greedy)；RLinf 为 `500 × 2` (`T=1.6`) `[官方源码确认]` | 旧实现 `val 30..39`（100 局），封存 `40..49` | **双轨协议**：开发选参严格用 **Protocol B (`0..29` / `30..39` / `40..49`)**，最终对标发榜补报 **Protocol A (`0..49`, 500 局 Greedy + `T=1.6`)** |

### 4.2 重点查清的 8 个核心问题逐一解答

1. **论文的 `Batch Size = 64` 究竟指什么？**
   - `[论文明确说明]`：第 4.2 节原文写明 *"following SimpleVLA-RL (Li et al., 2025a), we set the batch size to 64 and the group size to G=8 across main experiments"*。
   - `[官方源码确认]`：经逐行核查 `PRIME-RL/SimpleVLA-RL/verl/trainer/ppo/ray_trainer.py:480-587`，SimpleVLA-RL 中 `batch_size = self.config.data.train_batch_size`（64 prompts/任务初态），`n_samples = self.config.data.n_samples`（`G=8`），循环条件明确为 `while len(valid_batch) < batch_size * n_samples`（日志打印 `collected {len(valid_batch)} / {batch_size * n_samples} rollouts and each prompt has {n_samples} responses`），即 **SimpleVLA-RL 源码中 1 step = `64 × 8 = 512` 条完整轨迹**。
   - `[尚未确认]`：**因 VLA-OPD 未公开源码，仍不能直接认定 VLA-OPD 原论文一定跑了 25,600 条轨迹**。论文中的“Batch Size 64”存在**两种未确认预算假设**（相差 8×），在复现实验与论文讨论中必须显式标为假设：
     - **预算假设 H-A（严格沿用 SimpleVLA-RL `ray_trainer.py` 语义）**：`B=64` prompts × `G=8` = `512` trajectories/step（与 Alg. 1 第 20 行 $\frac{1}{B\times G}\sum_{j}\sum_{i=1}^G$ 记号一致）；
     - **预算假设 H-B（总轨迹口径）**：`64` trajectories/step（即 `8` prompts × `G=8`）。

2. **`G = 8` 如何组织 rollout？**
   - `[论文明确说明]`：Alg. 1 第 6–8 行及 §3.4 明确说明：对 batch 中每个指令/初态 $o$，由当前学生策略 $\pi_\theta$ 独立采样 $G=8$ 条轨迹 $\{\tau_1,\dots,\tau_G\}$，在组内求平均以降低策略梯度方差。
   - `[官方源码确认]`：SimpleVLA-RL 的 GRPO 源码中启用了 `data.filter_accuracy=True`（过滤成功率不在 `[0.1, 0.9]` 的全成/全败组，循环重采直到凑够 `batch_size * n_samples` 条有效轨迹），这在初始成功率 17% 时会导致实际采样量翻倍；而 VLA-OPD 的蒸馏阶段使用稠密 token 级 Reverse-KL 奖励、**不依赖稀疏 0/1 组优势**，无需过滤全败组 `[论文明确说明]`。

3. **论文中的 `50 training steps` 对应多少轨迹、环境步数与 optimizer updates？（按两种预算假设分别换算，均标注为假设）**
   - **假设 H-A（`B=64 prompts × G=8 = 512 traj/step`，来自 SimpleVLA-RL 源码口径 `[官方源码确认推导 / VLA-OPD 尚未确认]`）**：
     - 轨迹总数：`50 × 64 × 8` = **`25,600` 条轨迹**；
     - 环境步数：约 **`9.0M – 11.5M` env steps**（按均长 350–450 步估）；
     - Optimizer updates：若 `ppo_mini_batch_size=128, ppo_epochs=1`，每 step 4 次更新 → 共 **`200` 次 optimizer updates**。
   - **假设 H-B（`64 traj/step` 总轨迹口径 `[合理推测 / 尚未确认]`）**：
     - 轨迹总数：`50 × 64` = **`3,200` 条轨迹**；
     - 环境步数：约 **`1.1M – 1.4M` env steps**；
     - Optimizer updates：视 mini-batch 大小而定（如每 step 2–4 次 → `100–200` 次 updates）。
   - **工程决策**：Stage 1 首轮单卡 LoRA 实验设定 **`3,200 – 4,800` 轨迹/组（40–60 轮 × `10 tasks × 1 group × G=8 = 80 traj/round`）**，既完全覆盖假设 H-B（甚至超出 1.5×），又可通过每 10 轮保存 checkpoint 与验证曲线清晰判断是否存在持续上升趋势以决定是否继续加训。

4. **原论文是否真正使用 Sampled Reverse-KL、stop-gradient reward 和 PPO-style clipping？**
   - **Sampled Reverse-KL**：`[论文明确说明]`（§3.4 Eq. 6–7 & Alg. 1）：在学生实际采样的动作 $a_t \sim \pi_\theta(\cdot|s_t)$ 上构造 $r_t^{\text{OPD}} = -(\log \pi_\theta(a_t|s_t) - \log \pi_{\text{tea}}(a_t|s_t))$，而非 256-bin 全求和的 Exact Reverse-KL。
   - **Stop-gradient**：`[论文明确说明]`（§3.4 Eq. 6 后正文逐字写明：*"Crucially, when computing the policy gradient update, we apply a `stop_gradient` operation to the student's log-probability term $\log \pi_\theta(a_t|s_t)$ within the reward calculation."*）。
   - **PPO-style clipping**：论文 Eq. 2 对 GRPO 写了 PPO clip，对 OPD Eq. 7 与 Alg. 1 **未写 ratio clipping**（纯策略梯度）；`RLinf` 仓库中的 `compute_opd_actor_loss()` 同样无 PPO clip `[官方源码确认]`。但因 VLA-OPD 未开源，其内部多 mini-batch 更新时是否隐含使用 ratio clipping 仍标为 **`Unknown`**。

5. **原论文是全参训练还是 LoRA？**
   - VLA-OPD 正文完全未提及 LoRA 或全参微调 → **`Unknown`** `[尚未确认]`。
   - SimpleVLA-RL 官方默认脚本明确使用 **`lora_rank=0` 全参 FSDP 微调**（8×A100/H100 节点，开启 `grad_offload` + `optimizer_offload`） `[官方源码确认]`。

6. **原论文是否使用单个模型联合训练 LIBERO-Long 10 个任务？**
   - SimpleVLA-RL 官方 `libero_10` 明确是**单个模型联合训练 10 个任务** `[官方源码确认]`；VLA-OPD 论文称遵循 SimpleVLA-RL 并在 Table 2 报告 4 个 LIBERO suite 的整体成绩（RoboTwin2.0 则单独写明 *"single-task SFT"*），因此 LIBERO-Long 极可能为单模型 10 任务联合训练，但正文未逐字声明，定级为 **`[合理推测 / 尚未确认]`**。

7. **原论文评测是否为 Greedy？**
   - VLA-OPD 正文未披露评测温度、是否 `do_sample=False`、评测局数以及训练/评测初态是否划分 → **`Unknown`** `[尚未确认]`。
   - SimpleVLA-RL 源码默认评测为 **`do_sample=False` (Greedy), `val_batch_size=496`**（覆盖全部 10×50=500 预定义初态，未划分 train/test 初态） `[官方源码确认]`；RLinf 默认为 **`do_sample=True, T=1.6, 500×2=1000` 局** `[官方源码确认]`。

8. **原论文 OPD 与 GRPO 的阶段切换条件是什么？**
   - 正文仅说明 `Ours (Distill + GRPO)` 是在蒸馏收敛（LIBERO-Long `78.9%`）后进一步用 GRPO 微调至 `90.2%`，未公布精确切换步数、阈值或 GRPO 阶段超参 → **`Unknown`** `[尚未确认]`。

---

## 5. 下一阶段三条路线（A / B / C）配置、评测协议与算力预算建议

### 5.1 推荐师生配对与铁律

- **铁律（由 Phase 0-C/D/E 实证锁定）**：无论选哪位教师，**学生 rollout、教师打分、闭环评测三者必须使用 100% 完全一致的预处理与 LIBERO settling 管线**（且与所选教师的原生训练管线匹配）；严禁再出现「教师在无裁剪/`WAIT=15,dummy=0` 训，却喂 0.9-crop/`WAIT=10,dummy=-1`」或反向错配。
- **首选方案（最忠实对齐 VLA-OPD 原论文，消除审稿人一切质疑）**：
  - **Student**：`Haozhan72/Openvla-oft-SFT-libero10-traj1`（`val 30..39` Greedy `11.0%`, `T=1.0` `17.0%`, `T=1.6` `13.0%`）
  - **Teacher**：`Haozhan72/openvla-oft-libero10-traj1-rl`（`n=300` Greedy **`90.00%`**, `T=1.6` **`89.00%`**；与 VLA-OPD 论文 SimpleVLA-RL `90.7%` 血统一致，SFT 学生本身即带 `--image_aug` 0.9 裁剪与 `WAIT=10, dummy=-1.0`）
  - **统一原生管线（SimpleVLA-RL Native）**：`JPEG roundtrip + 224 lanczos3 + 0.9 bilinear center crop`，**保留 `STOP_INDEX(2)`**，`padding=none`，双向注意力（按 `transformers` 版本正确构造 4D mask），`WAIT_STEPS=10, dummy=-1.0, MAX_STEPS=512`，BF16 推理。
- **备选 / 跨教师泛化验证方案（零额外拷贝开销）**：
  - **Student**：同上 + **Teacher**：`RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`（`n=300` `T=1.6` **`91.00%`**, Greedy **`90.67%`**）
  - **统一原生管线（RLinf Native）**：**无 0.9 裁剪** `TVF.resize(224, BICUBIC, antialias=True)`，无 JPEG，**剔除 `STOP_INDEX(2)`**，`padding=none`（与左 pad 128 仅差 `KL=0.0011`），双向注意力，`WAIT_STEPS=15, dummy=0.0, MAX_STEPS=512`。

### 5.2 双轨评测协议设计（兼容论文发榜与严格防泄漏）

| 协议 | 初态划分 | 用途 | 评测规模与温度 |
|---|---|---|---|
| **Protocol B（严格 held-out，主实验开发与消融默认）** | Train: `0..29`（300 初态）<br>Val: `30..39`（100 初态）<br>Test: `40..49`（100 初态，**全程封存，仅最终定稿开锁一次**） | 全部三条路线 A/B/C 的公平比较、checkpoint 选取与消融实验；历史 T5 曾接触 `[40..49]` 在论文附录如实披露 | Val `n=100`（Greedy 主指标 + `T=1.6` 辅指标）；最终定稿 Test `n=100` |
| **Protocol A（官方 LIBERO-Long 500 局对标协议）** | Train & Eval 均按 SimpleVLA-RL / RLinf 惯例覆盖全部 `0..49`（500 预定义初态） | 仅在最终论文主表与 VLA-OPD (`78.9% / 90.2%`)、SimpleVLA-RL (`90.7%`)、RLinf (`90.93%`) 做同口径直接对标时使用（或直接把 Protocol B 训完的模型在 `0..49` 500 局报分，并单独拆分报告 `seen 0..29` vs `unseen 30..49` 防止质疑） | `500` episodes（Greedy `T=0.0` 主报，另报 `T=1.6`） |

### 5.3 三条训练路线（A / B / C）具体设计与资源预算

统一比较三条两阶段路线（**阶段一 OPD 产出冻结 checkpoint 后，阶段二从同一个精确 checkpoint 切入，严格对齐环境步数与教师查询成本**）：
- **Route A（原论文复现基准）**：`SFT → Stage-1: Sampled Reverse-KL OPD (无 PPO clip) → Stage-2: Pure GRPO`
- **Route B（蒸馏方式消融）**：`SFT → Stage-1: Exact Reverse-KL OPD (256-bin 全求和) → Stage-2: Pure GRPO`
- **Route C（我们的方法）**：`SFT → Stage-1: Exact Reverse-KL OPD → Stage-2: SRPO (成功 GRPO + 失败 Exact RKL OPD)`
  - *额外强建议*：在 **Stage-2** 阶段同时从**同一个 Stage-1 Exact RKL OPD checkpoint**（例如已升至 60–75% 成功率）分叉出 `Route B (GRPO)`、`Route C (SRPO)` 以及可选 `Full Exact OPD 继续训练`，这样不仅保证阶段二起点 100% 相同、避免“从 15% 弱学生过早混用 GRPO 全败退化”的历史坑，还能同时节省 1 份 Stage-1 算力！

#### 推荐超参与单卡 / H20 算力预算估算 `[本地实验验证基准推算]`

*(基于我们本次在 LB18 H20 96GB 与此前 4090/5090 上的实测吞吐：单卡 `--batch-size 1` 约 `10–14s/ep`；batched rollout `B=8` 在 H20 `--no-offload` 下约 `2.5–3.5s/ep`；单卡 LoRA `r=32` 前反向每轮 40–80 轨约 `1–2 min`。)*

| 预算维度 | 方案 I：单卡 LoRA 路线（兼容 4090 24GB / 5090 32GB / H20 96GB） | 方案 II：高保真 H20 96GB 方案（推荐优先用于主实验） |
|---|---|---|
| **训练参数** | LoRA `r=32, alpha=32` (`all-linear`, ~220M params), `lr=1e-5` (恒定), `grad_clip=1.0`, `ppo_epochs=1` | 可选 (a) **单卡 H20 `--no-offload` LoRA**（零 offload 漂移）或 (b) **4×H20 FSDP 全参微调**（`lora_rank=0, lr=5e-6`，100% 复现 SimpleVLA-RL 表达力上限） |
| **Rollout & 温度** | `T_rollout = 1.6`, `T_opd = 1.6`, `T_eval = 0.0` (主) & `1.6` (辅)；`10 tasks × 1 group/task × G=4 = 40 trajs/round`（或 `G=8 → 80 trajs/round`） | 同左；4×H20 可跑 `10 tasks × 2 groups × G=8 = 160 trajs/step`（每 3.2 steps 约等于 1 个 SimpleVLA-RL 512-traj step） |
| **峰值显存预估** | • 4090 (24GB) / 5090 (32GB)：分阶段 CPU offload（学生 BF16 ~15GB + LoRA/优化器/梯度检查点 ~6–8GB，峰值 **`~21–23 GB`**；教师打分时卸载学生）<br>• H20 (96GB) `--no-offload`：学生 BF16 (15GB) + 冻结教师 BF16 (15GB) + LoRA 优化器与激活 (12–18GB) = 峰值 **`~45–50 GB`**（零 offload！） | • 单卡 H20 LoRA `--no-offload`：**`~45–50 GB / 96 GB`**<br>• 4×H20 全参 FSDP（ZeRO-3 分片 7.5B BF16 参数 + FP32 AdamW + 冻结教师）：每卡 **`~58–70 GB / 96 GB`**（可配合 `grad_checkpointing=True` 稳跑） |
| **阶段一 OPD 预算** | **80–120 rounds × 40 trajs = 3,200–4,800 trajs**（约 **`1.2M – 1.8M` env steps**，320–480 optimizer updates）；每 20 轮存 checkpoint 并评 `val 30..39` | **160 trajs/step × 40–60 steps = 6,400–9,600 trajs**（约 **`2.4M – 3.6M` env steps**；若 4×H20 冲刺原论文 50-step 全量则需要 `25,600` trajs / `~9.5M` env steps） |
| **阶段二 GRPO / SRPO 预算** | 从 Stage-1 最佳 checkpoint 出发，再跑 **80 rounds × 40 trajs = 3,200 trajs**（约 **`1.0M – 1.2M` env steps**；SRPO 教师查询预计仅需 Full OPD 的 ~30%–45%） | 从 Stage-1 冻结 checkpoint 出发，再跑 **3,200–6,400 trajs**（约 **`1.0M – 2.2M` env steps**） |
| **单条完整路线 GPU 时间估算** | • 5090 / H20 单卡（`3,200 + 3,200 = 6,400` trajs + 周期性 `val 100`）：Stage-1 约 **`10–14 h`** + Stage-2 约 **`8–12 h`** ≈ **`18–26 GPU-hours / 路线`**<br>• 4090 单卡（含三阶段 offload）：约 **`28–36 GPU-hours / 路线`** | • **3 条路线总计（共享一次 Stage-1 Exact OPD）**：<br>  - Stage-1 Sampled OPD (Route A) + Stage-1 Exact OPD (共享给 B/C) = 2 份 Stage-1<br>  - Stage-2：A (GRPO) + B (GRPO) + C (SRPO) = 3 份 Stage-2<br>  - 单卡 H20/5090 4 卡并行（每卡 1 路，单种子）：**约 1.0–1.5 天完成全套 A/B/C 首轮主实验**（总计 ~**`90–110 GPU-hours`**）；双种子约 **2.5–3 天**。 |

---

## 6. 审计交付清单（未 `git commit`，未 `git push`）

- 审计脚本：
  - `scripts/audit/compare_action_pipeline.py`
  - `scripts/audit/compare_teacher_inference.py`
  - `scripts/audit/eval_teacher_alignment.py`
- 审计文档：
  - `docs/teacher_78_root_cause.md`（RLinf `78%` vs `90.93%` 根因 + 历史实验影响审计）
  - `docs/vla_opd_reproduction_audit.md`（本报告：VLA-OPD 师生对齐、协议审计与三条路线规划）
- 机器可读数据与日志（全部在 `results/teacher_alignment/`，历史文件零修改）：
  - `results/teacher_alignment/summary.json`（全阶段总汇总 + 配对统计检验）
  - `results/teacher_alignment/configs/`（全部实验配置 JSON + `three_models_metadata.json`）
  - `results/teacher_alignment/numerical_parity/`（双教师 30 态逐层数值测试 + 256×7 动作管线审计）
  - `results/teacher_alignment/episode_logs/`（33 份逐局 JSONL 日志，累计 3,005 局，严格零 `[40..49]` 触碰）
