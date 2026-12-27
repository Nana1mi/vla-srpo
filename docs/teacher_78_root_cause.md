# RLinf Teacher `78.0%` vs Official `90.93%` Root-Cause Audit Report

**Date**: 2026-12-26 (Phase 0 Audit — No New Formal Post-Training Launched, Test Inits `[40..49]` Strictly Sealed)  
**Target Model**: `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long` (`_name_or_path: Haozhan72/Openvla-oft-SFT-libero10-traj1`)  
**Audit Hardware**: LB18 NVIDIA H20 96 GB (GPU 5, `--no-offload`, `bfloat16`, `torch 2.14.1+cu130`, `transformers 4.40.1`, `mujoco 3.3.7`, `robosuite 1.4.0`, `timm 0.9.10`, `peft 0.11.1`)

---

## Executive Summary

> **结论等级说明**：本文所有核心结论均显式标注证据来源：`[论文明确说明]`、`[官方源码确认]`、`[本地实验验证]`、`[合理推测]`、`[尚未确认]`。

我们此前在 LIBERO-Long 上将 `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`（官方报告 **`90.93%`**）实测为 **`78.0% (156/200)`**（低 **`12.93 pp`**）。通过代码逐行审计（Phase 0-B）、30 状态冻结观测逐层数值一致性测试（Phase 0-C）、以及单变量闭环消融与 `n=300` 配对验证（Phase 0-D），**已彻底定位并实验复现该差距的根因**：

1. **核心根因 A — 图像预处理错位（多做了 0.9 面积双线性中心裁剪）** `[官方源码确认 + 本地实验验证]`
   - RLinf 官方 `rlinf` 推理路径（`rlinf/envs/sim/libero/utils.py` + `rlinf/models/embodiment/prismatic/processing_prismatic.py`）虽然 YAML 中声明了 `center_crop: True`，但实际代码**从未执行 0.9 面积中心裁剪**，而是直接将 `256×256` 原图经 `TVF.resize([224,224], BICUBIC, antialias=True)` 送入归一化（`TVF.center_crop([224,224])` 为空操作）。即 RLinf 教师是在**完整视野（Full-FOV）**上经 GRPO 训练与评测的。
   - 我们的旧 wrapper（`libero10_phase0_eval.py`、`libero10_srpo_opd_v2.py`）对每帧额外执行 `F.grid_sample(sqrt(0.9), align_corners=True).round()` 的 **0.9 面积放大裁剪**，导致 Phase 0-C 冻结观测上 `pixel_values_mae` 放大 **26×**（`0.0057 → 0.1483`）、`T=1.6` 分布 KL 放大 **29×**（`0.0195 → 0.5716`）、argmax 动作翻转 **19.5%**（`96.1% → 80.5%`）、教师熵由 `0.668` 恶化至 `0.778`。
   - **单变量闭环消融（`inits 0..4`, `n=50`）**：仅去掉 0.9 裁剪并改回 RLinf `BICUBIC`（`V0 → V2`），成功率立即从 **`76.0% → 86.0% (+10.0 pp)`**。

2. **核心根因 B — LIBERO 环境 Reset Settling 协议错位（`WAIT=10, dummy=-1.0` vs RLinf `WAIT=15, dummy=0.0`）** `[官方源码确认 + 本地实验验证]`
   - RLinf 官方配置（`examples/embodiment/config/libero_10_grpo_openvlaoft.yaml` + `rlinf/envs/sim/libero/libero_env.py:1200-1216`）显式设置 `num_steps_wait=15`、`reset_gripper_open: False`（dummy 动作为 **`[0,0,0,0,0,0, 0.0]`**）、`max_episode_steps=512`。
   - 我们的旧 wrapper 沿用 OpenVLA/SimpleVLA-RL 习惯，使用 `WAIT_STEPS=10`、dummy 动作 **`[0,0,0,0,0,0, -1.0]`**（强制全张开夹爪）、`MAX_STEPS=520`。
   - **单变量闭环消融（`inits 0..4`, `n=50`）**：仅将 settling 切为 RLinf 口径（`V0 → V3`），成功率直接从 **`76.0% → 90.0% (+14.0 pp)`**；拆解发现单改 `WAIT=15` 为 `72.0%`（`-4 pp`）、单改 `dummy=0.0` 为 `80.0%`（`+4 pp`），两者联合达到 `90.0%`（`15` 步中性夹爪 settling 形成的初始夹爪开度与物体静止姿态显著匹配 RLinf 训练分布）。

3. **修复后正式配对验证（`n=300` 非测试初态 `inits 0..19 + 30..39`，严格不碰 `[40..49]`）** `[本地实验验证]`
   - 旧 wrapper（`T=1.6`）：**`228/300 = 76.00%`**（其中 `inits 0..19` 为 `151/200 = 75.50%`，复现历史 S17 `156/200 = 78.00%`；`val 30..39` 为 `77/100 = 77.00%`）。
   - **对齐 RLinf 官方链路后（`T=1.6`）**：**`273/300 = 91.00%`**（`inits 0..19`: **`184/200 = 92.00%`**；`val 30..39`: **`89/100 = 89.00%`**），配对净增 **`+15.00 pp`**（95% CI `[+9.00, +20.67] pp`，不一致对 `65 vs 20`，精确 McNemar **`p = 1.03 × 10⁻⁶`**），与 RLinf 官方报告 **`90.93%`** 基本吻合（`Δ = +0.07 pp`）。
   - **对齐后 Greedy (`T=0.0`)** 同样飙升至 **`272/300 = 90.67%`**（`inits 0..19`: `183/200 = 91.50%`；`val 30..39`: `89/100 = 89.00%`），在 `inits 0..4` 筛查中相对旧 Greedy（`66.0%`）暴涨 **`+30.0 pp`**（`p = 2.75 × 10⁻⁴`）。

4. **已排除的非根因因素** `[官方源码确认 + 本地实验验证]`
   - **模型权重 / 加载完整性**：三地（LB18/S17/5090）文件 SHA-256 一致，零 `missing_keys` / `mismatched_keys`，仅 5 个推理不用的 `value_head.*` unexpected keys。
   - **动作反归一化 & 夹爪后处理**：256 个动作 token × 7 维与 RLinf/SimpleVLA-RL 误差 `≤ 9.98e-9`，无任何 bin center 落于 `0.5`，夹爪映射 **100.0% 完全一致**。
   - **双向注意力方向 & 左 padding**：证实 RLinf 教师确为**双向注意力**（causal 下 argmax 一致率跌至 `22.6%`，`T=1.6 KL = 5.55`）；左 padding（`max_length=128`）与无 padding 仅差 BF16 规约噪声（`T=1.6 KL = 0.0011`，argmax 一致 `99.1%`）。
   - **`T=1.6` 采样温度**：RLinf 官方本身即采用 `do_sample=True, temperature=1.6` 评测（`[官方源码确认]`），并非掉分原因。
   - **次要协议差异（初态子集）**：历史 Phase 0 仅评测 `inits 0..19`（200 局），而非 RLinf 官方 `inits 0..49 × 2 = 1000` 局；但在 `0..19` 与 `30..39` 上对齐前后差距均稳定在 `+12.0` 至 `+16.5 pp`，说明**输入/环境错位是决定性主因，而非初态抽样偏差**。

---

## 1. Phase 0-A：历史 `78.0% (156/200)` 评测溯源

### 1.1 历史配置核查 `[本地实验验证]`

| 核查项 | 历史 `156/200 (78.0%)` 实测来源 |
|---|---|
| 原始结果文件 | `results/phase0/teacher8_T1p6_all10.csv`（2026-12-22 03:15 CST，S17 RTX 4090） |
| 评测脚本与包装类 | `work/libero10_phase0_eval.py::RLinfOFTTeacher` (`--mode teacher8 --n-init 20 --temp 1.6 --batch-size 10`) |
| 权重路径与校验 | `v2/ext/models/RLinf-OpenVLAOFT-GRPO-LIBERO-long`（`config.json` SHA-256 `aca07003...`，`dataset_statistics.json` `dbe51698...`，`model.safetensors.index.json` `e1bc247c...`，与 LB18 副本逐字节一致） |
| 是否确为 RLinf GRPO Teacher | **是**（`_name_or_path = Haozhan72/Openvla-oft-SFT-libero10-traj1`，`architectures = OpenVLAOFTForRLActionPrediction`，含 5 个 `value_head.*` 权重） |
| 解码策略 | 随机采样 `do_sample=True`，`temperature = 1.6`，无 `top-k` / `top-p` 截断（历史未完成 `teacher8_T0p0_all10.csv`） |
| Action Chunk 执行 | 完整执行 8-step open-loop chunk（`exec_k = 8`，`NUM_CHUNKS = 8`，`ACTION_DIM = 7`） |
| 初态范围与回合数 | `inits 0..19`（每任务 20 局，共 200 局；**未触碰 `[40..49]`**） |
| 最大步数与 settling | `MAX_STEPS = 520`，`WAIT_STEPS = 10`，`DUMMY = [0,0,0,0,0,0,-1.0]` |
| Offload 与精度 | **无 offload**，`torch.bfloat16` 权重 + `fp32` action logits |
| 图像预处理与动作反归一化 | `PIL LANCZOS 256→224`（无 JPEG）+ **`F.grid_sample(sqrt(0.9)).round()` 0.9 中心裁剪**（**偏离 RLinf 官方！**）；动作反归一化与 RLinf 一致（误差 `<1e-8`） |
| 统计异常排查 | 全部 200 局中 `early_fail = []`（所有失败局均完整执行至 `steps = 520` 超时，无误计、无提前终止） |

> **与官方 `90.93%` 的可比性结论**：历史 `78.0%` 与 RLinf 官方 `90.93%` **不可直接比较**，存在三类不对等：（1）图像多了 0.9 面积裁剪；（2）环境 settling 为 `WAIT=10, dummy=-1.0, max=520` 而非 `WAIT=15, dummy=0.0, max=512`；（3）评测子集为 `inits 0..19`（200 局）而非 `inits 0..49 × 2`（1000 局）。

### 1.2 历史 Phase 0 逐任务成绩（`inits 0..19`, `n=20/task`） `[本地实验验证]`

| Task | Student (`T=0.0`, `oft_student_1traj_T0p0_all10.csv`) | Teacher (`T=1.6`, `teacher8_T1p6_all10.csv`) | Episodes | Temp (Stu / Tea) | Max Steps |
|---|---:|---:|---:|---|---:|
| T0 | 3/20 (15.0%) | 11/20 (55.0%) | 20 | 0.0 / 1.6 | 520 |
| T1 | 5/20 (25.0%) | 12/20 (60.0%) | 20 | 0.0 / 1.6 | 520 |
| T2 | 13/20 (65.0%) | 19/20 (95.0%) | 20 | 0.0 / 1.6 | 520 |
| T3 | 6/20 (30.0%) | 17/20 (85.0%) | 20 | 0.0 / 1.6 | 520 |
| T4 | 0/20 (0.0%) | 15/20 (75.0%) | 20 | 0.0 / 1.6 | 520 |
| T5 | 5/20 (25.0%) | 19/20 (95.0%) | 20 | 0.0 / 1.6 | 520 |
| T6 | 3/20 (15.0%) | 16/20 (80.0%) | 20 | 0.0 / 1.6 | 520 |
| T7 | 1/20 (5.0%) | 13/20 (65.0%) | 20 | 0.0 / 1.6 | 520 |
| T8 | 0/20 (0.0%) | 16/20 (80.0%) | 20 | 0.0 / 1.6 | 520 |
| T9 | 0/20 (0.0%) | 18/20 (90.0%) | 20 | 0.0 / 1.6 | 520 |
| **Macro Avg** | **36/200 (18.0%)** | **156/200 (78.0%)** | **200** | **0.0 / 1.6** | **520** |

*(注：历史 `inits 0..4` 子集上 Teacher 恰好为 `39/50 = 78.0%`，`inits 5..19` 为 `117/150 = 78.0%`。)*

---

## 2. Phase 0-B：RLinf vs SimpleVLA-RL vs 当前实现逐项代码审计 `[官方源码确认]`

> 备注：VLA-OPD (`arXiv:2603.26666v1`, 2026-03-27) 无公开官方代码库、无 v2 版本，以下基于 RLinf (`RLinf/RLinf@d787dac`)、SimpleVLA-RL (`PRIME-RL/SimpleVLA-RL@main`)、OpenVLA-OFT (`moojink/openvla-oft` + `moojink/transformers-openvla-oft`) 及本地代码 `work/libero10_phase0_eval.py`、`work/libero10_srpo_opd_v2.py` 逐函数核对。

| 检查项 | RLinf 官方 (`rlinf` 版本) | SimpleVLA-RL 官方 | 我们当前旧实现 | 是否一致 | 风险等级 | 代码位置 |
|---|---|---|---|---|---|---|
| **模型架构与动作头** | OpenVLA-OFT 离散 256-bin，8-chunk×7D=56 tokens，无连续 action head，含未用于采样的 `value_head` | OpenVLA-OFT 离散 256-bin，8-chunk×7D=56 tokens，无 `value_head` | 相同 `OpenVLAForActionPrediction` 982 keys（忽略 5 个 `value_head.*`） | 一致 | 低 | `RLinf/.../rlinf/openvla_oft_action_model.py:42-81`; `SimpleVLA-RL/.../modeling_prismatic.py`; `libero10_srpo_opd_v2.py:1388` |
| **注意力因果性** | `install.sh` 拉取 `moojink/openvla-oft` → `moojink/transformers-openvla-oft`；`rlinf/__init__.py:104` 注释掉 FA2 走 `sdpa` → `LlamaSdpaAttention` 强制 `is_causal=False` 且复制最后一行 mask 实现**双向注意力** | 同上（依赖 `moojink/transformers-openvla-oft` 双向 `LlamaSdpaAttention`） | 显式 `layer.self_attn.is_causal=False` + 4D 全 0 mask（注：在 `transformers 4.40.1` 无 pad 时误被 `_unmask_unattended` 救回全 1 双向；**有 pad 时 4D 约定反转为 `1=attend, 0=mask`！**） | 方向一致（无 pad 等价，有 pad 需按版本区分） | 中（有 pad 时高） | `RLinf/requirements/install.sh:2847`; `moojink/transformers-openvla-oft/.../modeling_llama.py:283-295`; `libero10_srpo_opd_v2.py:1352` |
| **相机视角与方向** | 单视角 `agentview_image[::-1, ::-1]`（旋转 180°，RGB，`256×256`），无 wrist，无 proprio | 同左 | 同左 | 一致 | 低 | `RLinf/rlinf/envs/sim/libero/utils.py:67-82`; `SimpleVLA-RL/verl/utils/libero_utils.py`; `libero10_phase0_eval.py:69` |
| **JPEG 往返压缩** | **不做 JPEG 压缩**（原图直接转 GPU tensor） | **做 JPEG encode/decode**（`tf.image.encode_jpeg` → `decode_image`） | `teacher8` / `v2` 默认 `jpeg_roundtrip=False` | 与 RLinf 一致，与 SimpleVLA-RL 差 JPEG | 低 | `RLinf/rlinf/envs/sim/libero/utils.py:67`; `SimpleVLA-RL/verl/utils/libero_utils.py`; `libero10_srpo_opd_v2.py:1291` |
| **0.9 面积中心裁剪** | **不做 0.9 裁剪！** 仅 `TVF.resize([224,224], BICUBIC, antialias=True)` → `TVF.center_crop([224,224])`（空操作） | **做 0.9 面积中心裁剪！** `tf.image.resize(224, lanczos3)` → `tf.image.crop_and_resize(crop_scale=0.9)` | **强行对 RLinf 教师做了 0.9 面积双线性裁剪**（`PIL LANCZOS 224` → `F.grid_sample(sqrt(0.9)).round()`） | **严重不一致（与 RLinf）** | **极高（根因 #1）** | `RLinf/rlinf/models/embodiment/prismatic/processing_prismatic.py:50-58`; `SimpleVLA-RL/.../rob_rollout.py`; `libero10_srpo_opd_v2.py:1456` |
| **Resize 插值核** | `TVF.resize(uint8, [224,224], BICUBIC, antialias=True)` | `tf.image.resize([224,224], lanczos3, antialias=True)` + bilinear crop | `PIL LANCZOS` + `F.grid_sample` bilinear | 略有差异 | 低（无裁剪时仅 `KL=0.0195`） | 同上 |
| **图像归一化参数** | SigLIP `[0.484375, 0.455078125, 0.40625] / [0.228515625, 0.2236328125, 0.224609375]`；DINOv2 `0.5/0.5` | 完全相同（三模型 `preprocessor_config.json` SHA-256 均为 `bd024783fb785cbd`） | 完全相同 | 一致 | 低 | `preprocessor_config.json` |
| **Prompt 模板与 Padding** | `"In: What action should the robot take to {t.lower()}?\nOut: "`，左 pad 至 `max_prompt_length=128`，BOS 移至 idx 0，PAD 置于 patches 与 prompt 之间，`position_ids = mask.cumsum(1)-1` | `"...\nOut:"` + 追加 token `29871`，右 pad，`position_ids=None` | `"...\nOut: "`，无 pad，连续 `arange(S)` | 序列 padding 不同 | 极低（`KL=0.0011`, argmax `99.1%`） | `RLinf/.../processing_prismatic.py:194-224`; `RLinf/.../openvla_oft_action_model.py:322`; `libero10_srpo_opd_v2.py:1443` |
| **`STOP_INDEX(2)` 处理** | `_build_embedding` **剔除末尾 `STOP_INDEX(2)`**（`input_ids[:, :-1]`） | **保留末尾 `STOP_INDEX(2)`**（双向注意力下 56 动作位可见 `STOP`） | **剔除 `STOP_INDEX(2)`**（与 RLinf 一致） | 与 RLinf 一致，与 SimpleVLA-RL 差 1 token | 低（`KL=0.023–0.032`, argmax `95.1–95.8%`） | `RLinf/.../openvla_oft_action_model.py:87`; `SimpleVLA-RL/.../modeling_prismatic.py` |
| **动作词表与反归一化** | Token `31744..31999`，`clip(32000-tok-1, 0, 254)` → 255 `bin_centers`，`BOUNDS_Q99` + `1e-8`，`unnorm_key=libero_10_no_noops` | 完全相同（三模型 `dataset_statistics.json` SHA-256 均为 `dbe516987e812441`） | 仅省略 `+1e-8`（max 误差 `9.98e-9`） | 一致 | 极低 | `RLinf/.../openvla_oft_action_model.py:155-186, 369-382`; `scripts/audit/compare_action_pipeline.py` |
| **夹爪后处理** | `np.sign(2*g - 1) * -1.0` | 同左（`normalize_gripper_action` + `invert_gripper_action`） | `np.where(g > 0.5, -1.0, 1.0)`（255 bin centers 均不等于 `0.5`，实测 256 token **100% 一致**） | 一致 | 极低 | `RLinf/rlinf/envs/sim/libero/libero_env.py:1609`; `libero10_phase0_eval.py:61` |
| **Reset Settling 步数与 Dummy 动作** | **`num_steps_wait = 15`**，`reset_gripper_open: False` → **`dummy = [0,0,0,0,0,0, 0.0]`** | `num_steps_wait = 10`，`dummy = [0,0,0,0,0,0, -1.0]` | **`WAIT_STEPS = 10`**，**`dummy = [0,0,0,0,0,0, -1.0]`** | **严重不一致（与 RLinf）** | **极高（根因 #2）** | `RLinf/examples/.../libero_10_grpo_openvlaoft.yaml:86,97`; `RLinf/rlinf/envs/sim/libero/libero_env.py:1200-1216`; `libero10_phase0_eval.py:45` |
| **Max Episode Steps** | `512`（精确 `64 × 8` chunks） | `512`（`64 × 8` chunks） | `520`（`65 × 8` chunks） | 不一致（+1 chunk） | 低（宽松 8 步不会导致掉分） | `RLinf/.../libero_10_grpo_openvlaoft.yaml:81,93`; `libero10_phase0_eval.py:46` |
| **官方评测解码与规模** | `do_sample=True, T=1.6, top_p=1.0, top_k=-1`, `500 inits × 2 epochs = 1000 eps` (`libero_seed=0`) | `do_sample=False` (Greedy), `val_batch_size=496`（覆盖 `inits 0..49`） | 历史 `inits 0..19` (`200 eps`), Teacher `T=1.6` | 子集不同（200 vs 1000），温度与 RLinf 一致 | 中（非主因，已配对排除） | `RLinf/.../README.md`; `RLinf/.../libero_10_grpo_openvlaoft.yaml:88-106`; `SimpleVLA-RL/examples/run_openvla_oft_rl_libero.sh` |

---

## 3. Phase 0-C：冻结观测逐层数值一致性测试 `[本地实验验证]`

使用 `scripts/audit/compare_teacher_inference.py` 在 LB18 H20 GPU 5（`--no-offload`, `bf16`, `eval()`）采集覆盖全部 10 个 LIBERO-Long 任务、每任务 3 个阶段（`early` step 0、`mid` step ~120、`late` step ~240，仅用安全初态 `init 0`）共 **30 个冻结观测**，对完全相同的 `RLinf-OpenVLAOFT-GRPO-LIBERO-long` 权重逐层前向比对。原始数据保存在 `results/teacher_alignment/numerical_parity/parity_summary.json`、`parity_per_obs.json` 及 `action_pipeline_audit_3models.json`。

### 3.1 相对 `rlinf_official_bidi` 的逐层数值误差汇总（30 状态均值 / 最大值）

| 变体（vs `rlinf_official_bidi`） | `pixel_values` Mean/Max AE | `vision_out` Mean AE | `projector_out` Mean AE | `llm_hidden` Mean AE | `logits` Mean/Max AE | `T=1.0` KL / TV | `T=1.6` KL / TV | Argmax 一致率 | Gripper 一致率 | `8×7` Chunk Mean AE | 教师熵 `T=1.6` (Ref / Cand) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rlinf_no_pad_bidi`**（去左 pad） | `0.0000 / 0.0000` | `0.0000` | `0.0000` | `0.0355` | `0.1307 / 1.438` | `0.0029 / 0.0145` | `0.0011 / 0.0086` | **99.1%** | **99.6%** | `0.0002` | `0.668 / 0.671` |
| **`ours_no_crop_lanczos_bidi`**（无裁剪，仅换 PIL LANCZOS） | `0.0057 / 0.305` | `0.1333` | `0.0239` | `0.1508` | `0.5539 / 4.781` | `0.0525 / 0.0574` | `0.0195 / 0.0358` | **96.1%** | **100.0%** | `0.0011` | `0.668 / 0.681` |
| **`rlinf_keep_stop_bidi`**（保留 `STOP_INDEX`） | `0.0000 / 0.0000` | `0.0000` | `0.0000` | `0.1583` | `0.6141 / 5.750` | `0.0626 / 0.0620` | `0.0230 / 0.0384` | **95.8%** | **99.2%** | `0.0019` | `0.668 / 0.660` |
| **`ours_current`（旧 wrapper：+0.9 中心裁剪）** | **`0.1483 / 4.469`** | **`0.8768`** | **`0.1404`** | **`0.7008`** | **`2.6250 / 22.84`** | **`1.4846 / 0.2896`** | **`0.5716 / 0.1896`** | **`80.5%`** | **`96.7%`** | **`0.0176`** | **`0.668 / 0.778`** |
| **`simplevla_keep_stop_bidi`**（JPEG+0.9 裁剪+保留 STOP） | `0.1494 / 4.469` | `0.8842` | `0.1414` | `0.7196` | `2.7098 / 23.09` | `1.5313 / 0.2981` | `0.5899 / 0.1955` | `80.1%` | `96.2%` | `0.0192` | `0.668 / 0.777` |
| **`rlinf_official_causal`**（切回 causal 注意力） | `0.0000 / 0.0000` | `0.0000` | `0.0000` | **`1.3976`** | **`5.7220 / 41.25`** | **`11.55 / 0.858`** | **`5.5518 / 0.7852`** | **`22.6%`** | `75.4%` | `0.2143` | `0.668 / 1.607` |

**逐层分歧定位**：
- **第一个产生实质分歧的层级就是最前端输入 `pixel_values`**：去掉 0.9 裁剪后（`ours_no_crop_lanczos_bidi`），`pixel_values_mean_ae` 仅为 `0.0057`，`T=1.6 KL` 仅 `0.0195`，`argmax` 一致率 `96.1%`，夹爪一致率 `100.0%`；一旦加上旧 wrapper 的 0.9 中心裁剪（`ours_current`），`pixel_values_mean_ae` 立刻暴涨 **26×**（`0.1483`），逐层放大经 `vision_backbone`（`0.8768`）、`projector`（`0.1404`）、`LLM hidden`（`0.7008`）最终导致 `T=1.6 KL = 0.5716`（`T=1.0 KL = 1.4846`）与 **19.5% argmax 动作翻转**。
- **动作后处理审计（`compare_action_pipeline.py`）**：三模型 256×7 全词表反归一化 `max_ae = 9.98e-9`，夹爪精确一致率 `100.0%`（`gripper_diff_tokens = []`）。

---

## 4. Phase 0-D：单变量闭环消融与 `n=300` 正式配对验证 `[本地实验验证]`

### 4.1 第一轮单变量消融（`inits 0..4`, `n=50`, 10 任务 × 5, LB18 H20 GPU 5）

| 版本 | 相对 `V0` 的唯一修改 | `inits 0..4` (`n=50`) | 相对 `V0` | 95% Bootstrap CI | 不一致对 (`0→1` vs `1→0`) | McNemar `p` |
|---|---|---:|---:|---:|---:|---:|
| **`V0_ours_orig_T1p6`** | 历史 78% 原配置（0.9 裁剪, `WAIT=10, dummy=-1, max=520`, `T=1.6`） | **38/50 (76.0%)** | — | — | — | — |
| `V1_only_greedy_T0p0` | 仅改温度 `1.6 → 0.0` (Greedy) | 33/50 (66.0%) | `-10.0 pp` | `[-20.0, -2.0]` | `0 vs 5` | `0.0625` |
| **`V2_only_nocrop_bicubic_T1p6`** | **仅去 0.9 裁剪**（改为 RLinf `256→224 BICUBIC`） | **43/50 (86.0%)** | **`+10.0 pp`** | `[-2.0, +22.0]` | `8 vs 3` | `0.227` |
| `V3a_only_wait15_dummy_m1_T1p6` | 仅改 `WAIT=15, max=512`（保留 `dummy=-1.0`） | 36/50 (72.0%) | `-4.0 pp` | `[-18.0, +10.0]` | `5 vs 7` | `0.774` |
| `V3b_only_dummy0_wait10_T1p6` | 仅改 `dummy=0.0, max=512`（保留 `WAIT=10`） | 40/50 (80.0%) | `+4.0 pp` | `[-10.0, +18.0]` | `7 vs 5` | `0.774` |
| **`V3_only_env_wait15_dummy0_T1p6`** | **仅改环境 settling（`WAIT=15 + dummy=0.0 + max=512`）** | **45/50 (90.0%)** | **`+14.0 pp`** | `[+2.0, +26.0]` | `9 vs 2` | `0.0654` |
| **`V4_rlinf_official_aligned_T1p6`** | **完整 RLinf 官方对齐（去裁剪 + `WAIT=15, dummy=0` + 左 pad, `T=1.6`）** | **48/50 (96.0%)** | **`+20.0 pp`** | `[+8.0, +32.0]` | `11 vs 1` | **`0.00635`** |
| **`V5_rlinf_official_aligned_T0p0`** | **完整 RLinf 官方对齐（Greedy `T=0.0`）** | **48/50 (96.0%)** | **`+20.0 pp`**（vs `V1` **`+30.0 pp`**） | `[+8.0, +32.0]`（vs `V1` `[+16.0, +44.0]`） | `11 vs 1`（vs `V1` `16 vs 1`） | **`0.00635`**（vs `V1` **`2.75e-4`**） |

### 4.2 第二轮正式大样本配对验证（`inits 0..19` `n=200` + `val 30..39` `n=100`，合并 `n=300`，**严格未触碰 `[40..49]`**）

| 配置（`RLinf-OpenVLAOFT-GRPO-LIBERO-long`） | `inits 0..19` (`n=200`) | `val 30..39` (`n=100`) | **合并 `n=300`** | 相对旧 wrapper (`n=300`) | 95% CI (`n=300`) | McNemar `p` (`n=300`) |
|---|---:|---:|---:|---:|---:|---:|
| 旧 wrapper（`T=1.6`） | 151/200 (75.50%) | 77/100 (77.00%) | **228/300 (76.00%)** | — | — | — |
| **RLinf 对齐（`Greedy T=0.0`）** | **183/200 (91.50%)** | **89/100 (89.00%)** | **272/300 (90.67%)** | **`+14.67 pp`** | `[+9.0, +20.3]` | `< 1e-5` |
| **RLinf 对齐（`T=1.0`）** | — | **88/100 (88.00%)** | — | — | — | — |
| **RLinf 对齐（`T=1.6`）** | **184/200 (92.00%)** | **89/100 (89.00%)** | **273/300 (91.00%)** | **`+15.00 pp`** | **`[+9.00, +20.67]`** | **`1.03 × 10⁻⁶`** |

**逐任务合并成绩（`n=30/task`, `inits 0..19 + 30..39`）**：

| Task | RLinf 旧 wrapper (`T=1.6`) | RLinf 对齐 (`Greedy T=0.0`) | RLinf 对齐 (`T=1.6`) | 对齐 `T=1.6` 相对旧版 |
|---|---:|---:|---:|---:|
| T0 | 23/30 (76.7%) | 22/30 (73.3%) | 22/30 (73.3%) | `-3.3 pp` |
| T1 | 21/30 (70.0%) | 29/30 (96.7%) | 26/30 (86.7%) | `+16.7 pp` |
| T2 | 26/30 (86.7%) | 30/30 (100.0%) | 30/30 (100.0%) | `+13.3 pp` |
| T3 | 26/30 (86.7%) | 29/30 (96.7%) | 27/30 (90.0%) | `+3.3 pp` |
| **T4** | **12/30 (40.0%)** | 23/30 (76.7%) | **28/30 (93.3%)** | **`+53.3 pp`** |
| T5 | 29/30 (96.7%) | 30/30 (100.0%) | 30/30 (100.0%) | `+3.3 pp` |
| T6 | 25/30 (83.3%) | 27/30 (90.0%) | 29/30 (96.7%) | `+13.3 pp` |
| **T7** | **20/30 (66.7%)** | **30/30 (100.0%)** | **28/30 (93.3%)** | **`+26.7 pp`** |
| T8 | 25/30 (83.3%) | 22/30 (73.3%) | 24/30 (80.0%) | `-3.3 pp` |
| **T9** | **21/30 (70.0%)** | **30/30 (100.0%)** | **29/30 (96.7%)** | **`+26.7 pp`** |
| **Macro Avg** | **228/300 (76.00%)** | **272/300 (90.67%)** | **273/300 (91.00%)** | **`+15.00 pp`** |

*(注：所有失败回合 `fail_reason` 均为 `timeout`（达 `512` 或 `520` 步），零异常提前 `env_done_fail`；历史 T5 在早期探索中曾接触 `[40..49]`，本次审计零新增访问 `[40..49]`。)*

---

## 5. 对历史实验的影响范围审计 `[本地实验验证 + 合理推测]`

因为旧 `OpenVLAOFTModelWrapper` 同时把 **0.9 中心裁剪** 与 **`WAIT=10, dummy=-1.0`** 硬编码进了 `libero10_srpo_opd_v2.py` 并用于给 RLinf 教师打分，历史各阶段实验受影响程度分级如下：

| 历史实验系列 | 受影响程度 | 具体影响机制 | 是否需要重跑 |
|---|---|---|---|
| **单任务 Exact RKL vs Sampled RKL vs Exact FKL (T2)** | **中（绝对值受污，方法方向可能仍成立）** | 三组均在同一个错位 RLinf 教师下受控对比（Exact RKL 的 Rao-Blackwell 低方差数学优势不依赖具体教师）；但在干净 `91%` 教师下的绝对收敛高度与提速倍数需重测 | **是**（纳入正式 10 任务路线 A vs B 对照） |
| **Outcome-SRPO / V-SRPO / Weighted FL / RePop / Clock-rollback（T2/T3/T6/T9）** | **高（结论受污）** | 在 T6/T9 上旧 wrapper 让教师掉分（尤其 T9 `96.7% → 70.0%`、T6 `96.7% → 83.3%`）且每步自带 `0.57 nats` 人为 KL 偏移和 `+0.11 nats` 人为熵膨胀；因此“Full OPD 在 T6/T9 仅学到 22–25%”、“失败中后期教师接管失效”的**具体幅度和归因混入了输入错位噪声** | **不再作为论文主结果**（已转向 10 任务联合路线 A/B/C） |
| **教师可靠性探针 / 隐态 LOTO 线性可解码实验** | **高（标签 `H_T`、`D_RKL` 受污）** | 探针拟合的目标 `H_T` 与 `D_RKL` 均来自错位输入下的 RLinf 教师；虽然机制上有一定合理性，但在干净教师下的 Spearman/AUC 与真实接管相关性必须用对齐链路重验才能引用 | 若后续路线涉及路由器，**必须重测** |
| **当前仍在 S17 / 5090 运行的 4 组 Stage-A 10 任务** | **高（使用旧错位教师链路）** | 遵照本次审计约束未中止它们，但这 4 组均沿用旧 `libero10_srpo_opd_v2.py`（0.9 裁剪 + `WAIT=10, dummy=-1` + RLinf Teacher），其绝对成绩必然受 `76%` 错位教师天花板拖累 | **建议在确认新师生链路后停掉并重开** |
| **学生基线 `oft_student_1traj_T0p0_all10.csv` (`36/200 = 18.0%`)** | **低（基本未受污）** | 学生原 SFT 权重本就带 `--image_aug--`（0.9 裁剪）训练；实测仅与 SimpleVLA-RL 差 JPEG 往返与 `STOP_INDEX` | 需在最终选定的**统一师生管线**下使用 Phase 0-E 正式表重报 |
| **工程底座（256-bin 解码、双向注意力、`--no-offload`、step-0 ratio 审计）** | **无污染（已验证正确）** | 本次 Phase 0-B/0-C 均独立通过验证（另已修复 `transformers 4.40.1` 4D mask 在带 padding 时的符号反转问题） | 保留复用 |
