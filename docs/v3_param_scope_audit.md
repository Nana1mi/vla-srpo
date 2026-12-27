# `libero10_opd_v3.py` 参数更新范围只读审计报告

- **审计日期**：2026-12-26（纯只读 CPU 审计，未停止、未修改任何在跑 Stage-1 GPU 实验，未启动额外正式训练）
- **被审代码**：`src/libero10_opd_v3.py`（`AlignedOFTWrapper` L282–315，`AdamW` L1433–1437）
- **实测 JSON 证据**：
  - S17 (`peft==0.11.1`, `transformers==4.40.1`, `torch==2.10.0+cu128`, 含真实第 1 步 CPU 前反向 + AdamW 更新)：`results/stage1_v3_smoke/param_scope_audit_s17.json`
  - Company 5090 (`peft==0.11.1`, `transformers==5.27.1`, `torch==2.16.0+cu132`, 模块/参数完全等价性校验)：`results/stage1_v3_smoke/param_scope_audit_5090.json`
- **S17 vs 5090 一致性**：439 个 LoRA 模块集合、878 个 `requires_grad=True` 参数名/形状/dtype (`torch.bfloat16`)、110,828,288 可训练参数量 **100% 完全一致**。

## 1. 八大模块参数与第 1 步更新统计

> 注：`DINOv2 Vision Encoder` 总参数量已包含其 48 个冻结 `ls1/ls2` LayerScale 向量（49,152 参数）；`LayerNorm` 行严格统计 Vision `LayerNorm`（229,376，210 tensors）+ LLM `RMSNorm`（266,240，65 tensors）= **495,616**（275 tensors，全部冻结）。八项之和严格等于模型总参数 **7,652,065,472**（底座 7,541,237,184 + LoRA 110,828,288）。

| 模块 | 总参数量 (底座+LoRA) | 可训练参数量 (`requires_grad=True`) | 是否插入 LoRA (模块数) | LoRA `r / α` | Optimizer 管理 | 第 1 步实际更新 (`L2` / `max|ΔW|` / 变动张量数) |
|---|---:|---:|---:|---:|---:|---|
| **DINOv2 Vision Encoder** | 315,765,120 | 12,634,496 | 是 (97) | `32 / 32` | 是 (12,634,496) | `1.295e-02` / `5.037e-06` / `93/194` |
| **SigLIP Vision Encoder** | 443,614,528 | 16,062,848 | 是 (114) | `32 / 32` | 是 (16,062,848) | `1.347e-02` / `5.037e-06` / `105/228` |
| **Multimodal Projector** | 72,405,504 | 1,019,904 | 是 (3) | `32 / 32` | 是 (1,019,904) | `3.674e-03` / `5.037e-06` / `3/6` |
| **LLM Attention Q/K/V/O** | 2,181,038,080 | 33,554,432 | 是 (128) | `32 / 32` | 是 (33,554,432) | `2.033e-02` / `5.037e-06` / `128/256` |
| **LLM MLP Gate/Up/Down** | 4,374,921,216 | 46,399,488 | 是 (96) | `32 / 32` | 是 (46,399,488) | `2.584e-02` / `5.037e-06` / `96/192` |
| **Token Embedding** | 131,334,144 | 0 | 否 (0) | — | 否 (0) | `0` / `0` / `0` |
| **LM Head / Action Head** | 132,491,264 | 1,157,120 | 是 (1) | `32 / 32` | 是 (1,157,120) | `4.359e-04` / `5.037e-06` / `1/2` |
| **LayerNorm** | 495,616 | 0 | 否 (0) | — | 否 (0) | `0` / `0` / `0` |
| **合计** | **7,652,065,472** | **110,828,288 (1.4483%)** | **439** | **`32 / 32`** | **是 (110,828,288)** | **426/878 张量变动（第 1 步仅活跃 `lora_B` 有梯度）** |

### 第 1 步更新细节说明
- **为何第 1 步只有 426/878 个张量变动？**
  1. **LoRA 零初始化对称性**：`lora_B` 初始全 0，因此第 1 步反向传播时所有 `lora_A` 梯度精确为 0（439 个 `lora_A` 在第 1 步未动；第 2 步起正常更新——实测 Stage-A `ckpt_r20 → ckpt_r40` 中 426/439 个 `lora_A` 与 426/439 个 `lora_B` 均实际发生显著更新，`lora_A max|Δ|=1.221e-3`，`lora_B max|Δ|=5.932e-4`）。
  2. **13 个前向未经过的视觉 LoRA 模块（永久 0 梯度）**：Prismatic 视觉骨干提取倒数第二层特征（`DINOv2` 停在 `blocks.22`，`SigLIP` 停在 `blocks.25` 且不调用 `attn_pool`），因此以下 13 个 LoRA 模块（26 个张量）在第 1 步及 40 轮真实训练后梯度与权重增量均为精确 `0.0`：
     - DINOv2 `blocks.23.{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}`（4 个）
     - SigLIP `blocks.26.{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}`（4 个）
     - SigLIP `attn_pool.{q, kv, proj, mlp.fc1, mlp.fc2}`（5 个）
- **两个 `Conv2d` patch embedding 被意外卷入 LoRA 且有真实梯度更新**：
  - `vision_backbone.featurizer.patch_embed.proj` (`Conv2d(3, 1024, 14x14)`): 第 1 步 `lora_B` 梯度最大值 `2.949e-1`
  - `vision_backbone.fused_featurizer.patch_embed.proj` (`Conv2d(3, 1152, 14x14)`): 第 1 步 `lora_B` 梯度最大值 `4.395e-2`

## 2. `all-linear` 是否排除 `lm_head`？动作 256 行是否可训练？

- **结论**：**没有排除 `lm_head`！** `language_model.lm_head` 已被插入 rank=32 LoRA，且 **256 个动作词表行（`31744..31999`）全部可训练并从第 1 步起实际更新**。
- **精确根因（PEFT `0.11.1` `peft/tuners/tuners_utils.py::_maybe_include_all_linear_layers`）**：
  1. 遍历 `model.named_modules()` 收集所有 `nn.Linear`/`Conv1D` 的**叶节点名**（`name.rsplit('.', 1)[-1]`），将 `'lm_head'` 加入 `linear_module_names`；
  2. 随后试图通过 `output_emb = model.get_output_embeddings()` 排除输出头，但取的是**完整路径名** `last_module_name = 'language_model.lm_head'`；
  3. 执行集合差 `linear_module_names -= {'language_model.lm_head'}` 对叶节点名集合**静默失效**，导致 `'lm_head'` 保留在展开后的 `target_modules` 中。
- **`lm_head` 动作 256 行第 1 步实测数值**：
  - Base weight `requires_grad`: `False`（底座冻结）
  - LoRA 形状：`lora_A [32, 4096]` + `lora_B [32064, 32]`（`scaling = 1.0`）
  - 第 1 步 `lora_B[31744:32000]` `max|Δ|` = `5.037e-06`；非动作行 `lora_B[:31744]` `max|Δ|` = `0.0`
  - 第 1 步等效权重增量 `ΔW_eff = B[31744:32000] @ A`：`max|ΔW|` = `4.506e-06`，`L2` = `8.730e-04`；非动作行 `0.0`
  - 真实多轮训练复核（`stageA_full_opd_s42` `ckpt_r20 → ckpt_r40`）：`lm_head.lora_A` `max|Δ|=9.766e-4`，`lm_head.lora_B[31744:32000]` `max|Δ|=4.835e-4`（`r40 max|B|=8.049e-4`，非动作行仍精确 `0.0`）。

## 3. PEFT 版本与 `target_modules='all-linear'` 展开完整叶名集合

- **PEFT 版本**：S17 = `0.11.1`，Company 5090 = `0.11.1`
- **展开后的 15 个叶模块名**：
  `{'down_proj', 'fc1', 'fc2', 'fc3', 'gate_proj', 'k_proj', 'kv', 'lm_head', 'o_proj', 'proj', 'q', 'q_proj', 'qkv', 'up_proj', 'v_proj'}`
- **按叶名计数（共 439 个模块 = 437 `Linear` + 2 `Conv2d`）**：

| 叶模块名 | 命中模块数 | 所属组件 |
|---|---:|---|
| `proj` | 54 | DINOv2 `blocks.0..23.attn.proj` (24) + DINOv2 `patch_embed.proj` (1 Conv2d) + SigLIP `blocks.0..26.attn.proj` (27) + SigLIP `patch_embed.proj` (1 Conv2d) + SigLIP `attn_pool.proj` (1) |
| `qkv` | 51 | DINOv2 `blocks.0..23.attn.qkv` (24) + SigLIP `blocks.0..26.attn.qkv` (27) |
| `fc1` | 53 | DINOv2 `blocks.0..23.mlp.fc1` (24) + SigLIP `blocks.0..26.mlp.fc1` (27) + SigLIP `attn_pool.mlp.fc1` (1) + Projector `fc1` (1) |
| `fc2` | 53 | DINOv2 `blocks.0..23.mlp.fc2` (24) + SigLIP `blocks.0..26.mlp.fc2` (27) + SigLIP `attn_pool.mlp.fc2` (1) + Projector `fc2` (1) |
| `fc3` | 1 | Projector `fc3` (1) |
| `q` | 1 | SigLIP `attn_pool.q` (1, 前向未调用) |
| `kv` | 1 | SigLIP `attn_pool.kv` (1, 前向未调用) |
| `q_proj` | 32 | LLM `layers.0..31.self_attn.q_proj` (32) |
| `k_proj` | 32 | LLM `layers.0..31.self_attn.k_proj` (32) |
| `v_proj` | 32 | LLM `layers.0..31.self_attn.v_proj` (32) |
| `o_proj` | 32 | LLM `layers.0..31.self_attn.o_proj` (32) |
| `gate_proj` | 32 | LLM `layers.0..31.mlp.gate_proj` (32) |
| `up_proj` | 32 | LLM `layers.0..31.mlp.up_proj` (32) |
| `down_proj` | 32 | LLM `layers.0..31.mlp.down_proj` (32) |
| `lm_head` | 1 | LLM `language_model.lm_head` (1) |

## 4. 全部 439 个展开后 LoRA 模块完整列表

### DINOv2 Vision Encoder (97 个模块)
```text
base_model.model.vision_backbone.featurizer.patch_embed.proj
base_model.model.vision_backbone.featurizer.blocks.0.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.0.attn.proj
base_model.model.vision_backbone.featurizer.blocks.0.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.0.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.1.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.1.attn.proj
base_model.model.vision_backbone.featurizer.blocks.1.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.1.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.2.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.2.attn.proj
base_model.model.vision_backbone.featurizer.blocks.2.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.2.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.3.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.3.attn.proj
base_model.model.vision_backbone.featurizer.blocks.3.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.3.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.4.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.4.attn.proj
base_model.model.vision_backbone.featurizer.blocks.4.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.4.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.5.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.5.attn.proj
base_model.model.vision_backbone.featurizer.blocks.5.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.5.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.6.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.6.attn.proj
base_model.model.vision_backbone.featurizer.blocks.6.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.6.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.7.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.7.attn.proj
base_model.model.vision_backbone.featurizer.blocks.7.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.7.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.8.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.8.attn.proj
base_model.model.vision_backbone.featurizer.blocks.8.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.8.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.9.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.9.attn.proj
base_model.model.vision_backbone.featurizer.blocks.9.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.9.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.10.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.10.attn.proj
base_model.model.vision_backbone.featurizer.blocks.10.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.10.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.11.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.11.attn.proj
base_model.model.vision_backbone.featurizer.blocks.11.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.11.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.12.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.12.attn.proj
base_model.model.vision_backbone.featurizer.blocks.12.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.12.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.13.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.13.attn.proj
base_model.model.vision_backbone.featurizer.blocks.13.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.13.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.14.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.14.attn.proj
base_model.model.vision_backbone.featurizer.blocks.14.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.14.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.15.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.15.attn.proj
base_model.model.vision_backbone.featurizer.blocks.15.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.15.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.16.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.16.attn.proj
base_model.model.vision_backbone.featurizer.blocks.16.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.16.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.17.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.17.attn.proj
base_model.model.vision_backbone.featurizer.blocks.17.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.17.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.18.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.18.attn.proj
base_model.model.vision_backbone.featurizer.blocks.18.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.18.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.19.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.19.attn.proj
base_model.model.vision_backbone.featurizer.blocks.19.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.19.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.20.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.20.attn.proj
base_model.model.vision_backbone.featurizer.blocks.20.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.20.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.21.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.21.attn.proj
base_model.model.vision_backbone.featurizer.blocks.21.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.21.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.22.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.22.attn.proj
base_model.model.vision_backbone.featurizer.blocks.22.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.22.mlp.fc2
base_model.model.vision_backbone.featurizer.blocks.23.attn.qkv
base_model.model.vision_backbone.featurizer.blocks.23.attn.proj
base_model.model.vision_backbone.featurizer.blocks.23.mlp.fc1
base_model.model.vision_backbone.featurizer.blocks.23.mlp.fc2
```

### SigLIP Vision Encoder (114 个模块)
```text
base_model.model.vision_backbone.fused_featurizer.patch_embed.proj
base_model.model.vision_backbone.fused_featurizer.blocks.0.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.0.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.0.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.0.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.1.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.1.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.1.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.1.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.2.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.2.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.2.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.2.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.3.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.3.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.3.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.3.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.4.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.4.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.4.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.4.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.5.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.5.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.5.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.5.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.6.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.6.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.6.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.6.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.7.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.7.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.7.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.7.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.8.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.8.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.8.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.8.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.9.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.9.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.9.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.9.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.10.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.10.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.10.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.10.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.11.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.11.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.11.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.11.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.12.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.12.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.12.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.12.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.13.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.13.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.13.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.13.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.14.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.14.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.14.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.14.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.15.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.15.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.15.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.15.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.16.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.16.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.16.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.16.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.17.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.17.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.17.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.17.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.18.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.18.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.18.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.18.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.19.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.19.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.19.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.19.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.20.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.20.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.20.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.20.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.21.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.21.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.21.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.21.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.22.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.22.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.22.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.22.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.23.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.23.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.23.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.23.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.24.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.24.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.24.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.24.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.25.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.25.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.25.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.25.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.blocks.26.attn.qkv
base_model.model.vision_backbone.fused_featurizer.blocks.26.attn.proj
base_model.model.vision_backbone.fused_featurizer.blocks.26.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.blocks.26.mlp.fc2
base_model.model.vision_backbone.fused_featurizer.attn_pool.q
base_model.model.vision_backbone.fused_featurizer.attn_pool.kv
base_model.model.vision_backbone.fused_featurizer.attn_pool.proj
base_model.model.vision_backbone.fused_featurizer.attn_pool.mlp.fc1
base_model.model.vision_backbone.fused_featurizer.attn_pool.mlp.fc2
```

### Multimodal Projector (3 个模块)
```text
base_model.model.projector.fc1
base_model.model.projector.fc2
base_model.model.projector.fc3
```

### LLM Attention Q/K/V/O (128 个模块)
```text
base_model.model.language_model.model.layers.0.self_attn.q_proj
base_model.model.language_model.model.layers.0.self_attn.k_proj
base_model.model.language_model.model.layers.0.self_attn.v_proj
base_model.model.language_model.model.layers.0.self_attn.o_proj
base_model.model.language_model.model.layers.1.self_attn.q_proj
base_model.model.language_model.model.layers.1.self_attn.k_proj
base_model.model.language_model.model.layers.1.self_attn.v_proj
base_model.model.language_model.model.layers.1.self_attn.o_proj
base_model.model.language_model.model.layers.2.self_attn.q_proj
base_model.model.language_model.model.layers.2.self_attn.k_proj
base_model.model.language_model.model.layers.2.self_attn.v_proj
base_model.model.language_model.model.layers.2.self_attn.o_proj
base_model.model.language_model.model.layers.3.self_attn.q_proj
base_model.model.language_model.model.layers.3.self_attn.k_proj
base_model.model.language_model.model.layers.3.self_attn.v_proj
base_model.model.language_model.model.layers.3.self_attn.o_proj
base_model.model.language_model.model.layers.4.self_attn.q_proj
base_model.model.language_model.model.layers.4.self_attn.k_proj
base_model.model.language_model.model.layers.4.self_attn.v_proj
base_model.model.language_model.model.layers.4.self_attn.o_proj
base_model.model.language_model.model.layers.5.self_attn.q_proj
base_model.model.language_model.model.layers.5.self_attn.k_proj
base_model.model.language_model.model.layers.5.self_attn.v_proj
base_model.model.language_model.model.layers.5.self_attn.o_proj
base_model.model.language_model.model.layers.6.self_attn.q_proj
base_model.model.language_model.model.layers.6.self_attn.k_proj
base_model.model.language_model.model.layers.6.self_attn.v_proj
base_model.model.language_model.model.layers.6.self_attn.o_proj
base_model.model.language_model.model.layers.7.self_attn.q_proj
base_model.model.language_model.model.layers.7.self_attn.k_proj
base_model.model.language_model.model.layers.7.self_attn.v_proj
base_model.model.language_model.model.layers.7.self_attn.o_proj
base_model.model.language_model.model.layers.8.self_attn.q_proj
base_model.model.language_model.model.layers.8.self_attn.k_proj
base_model.model.language_model.model.layers.8.self_attn.v_proj
base_model.model.language_model.model.layers.8.self_attn.o_proj
base_model.model.language_model.model.layers.9.self_attn.q_proj
base_model.model.language_model.model.layers.9.self_attn.k_proj
base_model.model.language_model.model.layers.9.self_attn.v_proj
base_model.model.language_model.model.layers.9.self_attn.o_proj
base_model.model.language_model.model.layers.10.self_attn.q_proj
base_model.model.language_model.model.layers.10.self_attn.k_proj
base_model.model.language_model.model.layers.10.self_attn.v_proj
base_model.model.language_model.model.layers.10.self_attn.o_proj
base_model.model.language_model.model.layers.11.self_attn.q_proj
base_model.model.language_model.model.layers.11.self_attn.k_proj
base_model.model.language_model.model.layers.11.self_attn.v_proj
base_model.model.language_model.model.layers.11.self_attn.o_proj
base_model.model.language_model.model.layers.12.self_attn.q_proj
base_model.model.language_model.model.layers.12.self_attn.k_proj
base_model.model.language_model.model.layers.12.self_attn.v_proj
base_model.model.language_model.model.layers.12.self_attn.o_proj
base_model.model.language_model.model.layers.13.self_attn.q_proj
base_model.model.language_model.model.layers.13.self_attn.k_proj
base_model.model.language_model.model.layers.13.self_attn.v_proj
base_model.model.language_model.model.layers.13.self_attn.o_proj
base_model.model.language_model.model.layers.14.self_attn.q_proj
base_model.model.language_model.model.layers.14.self_attn.k_proj
base_model.model.language_model.model.layers.14.self_attn.v_proj
base_model.model.language_model.model.layers.14.self_attn.o_proj
base_model.model.language_model.model.layers.15.self_attn.q_proj
base_model.model.language_model.model.layers.15.self_attn.k_proj
base_model.model.language_model.model.layers.15.self_attn.v_proj
base_model.model.language_model.model.layers.15.self_attn.o_proj
base_model.model.language_model.model.layers.16.self_attn.q_proj
base_model.model.language_model.model.layers.16.self_attn.k_proj
base_model.model.language_model.model.layers.16.self_attn.v_proj
base_model.model.language_model.model.layers.16.self_attn.o_proj
base_model.model.language_model.model.layers.17.self_attn.q_proj
base_model.model.language_model.model.layers.17.self_attn.k_proj
base_model.model.language_model.model.layers.17.self_attn.v_proj
base_model.model.language_model.model.layers.17.self_attn.o_proj
base_model.model.language_model.model.layers.18.self_attn.q_proj
base_model.model.language_model.model.layers.18.self_attn.k_proj
base_model.model.language_model.model.layers.18.self_attn.v_proj
base_model.model.language_model.model.layers.18.self_attn.o_proj
base_model.model.language_model.model.layers.19.self_attn.q_proj
base_model.model.language_model.model.layers.19.self_attn.k_proj
base_model.model.language_model.model.layers.19.self_attn.v_proj
base_model.model.language_model.model.layers.19.self_attn.o_proj
base_model.model.language_model.model.layers.20.self_attn.q_proj
base_model.model.language_model.model.layers.20.self_attn.k_proj
base_model.model.language_model.model.layers.20.self_attn.v_proj
base_model.model.language_model.model.layers.20.self_attn.o_proj
base_model.model.language_model.model.layers.21.self_attn.q_proj
base_model.model.language_model.model.layers.21.self_attn.k_proj
base_model.model.language_model.model.layers.21.self_attn.v_proj
base_model.model.language_model.model.layers.21.self_attn.o_proj
base_model.model.language_model.model.layers.22.self_attn.q_proj
base_model.model.language_model.model.layers.22.self_attn.k_proj
base_model.model.language_model.model.layers.22.self_attn.v_proj
base_model.model.language_model.model.layers.22.self_attn.o_proj
base_model.model.language_model.model.layers.23.self_attn.q_proj
base_model.model.language_model.model.layers.23.self_attn.k_proj
base_model.model.language_model.model.layers.23.self_attn.v_proj
base_model.model.language_model.model.layers.23.self_attn.o_proj
base_model.model.language_model.model.layers.24.self_attn.q_proj
base_model.model.language_model.model.layers.24.self_attn.k_proj
base_model.model.language_model.model.layers.24.self_attn.v_proj
base_model.model.language_model.model.layers.24.self_attn.o_proj
base_model.model.language_model.model.layers.25.self_attn.q_proj
base_model.model.language_model.model.layers.25.self_attn.k_proj
base_model.model.language_model.model.layers.25.self_attn.v_proj
base_model.model.language_model.model.layers.25.self_attn.o_proj
base_model.model.language_model.model.layers.26.self_attn.q_proj
base_model.model.language_model.model.layers.26.self_attn.k_proj
base_model.model.language_model.model.layers.26.self_attn.v_proj
base_model.model.language_model.model.layers.26.self_attn.o_proj
base_model.model.language_model.model.layers.27.self_attn.q_proj
base_model.model.language_model.model.layers.27.self_attn.k_proj
base_model.model.language_model.model.layers.27.self_attn.v_proj
base_model.model.language_model.model.layers.27.self_attn.o_proj
base_model.model.language_model.model.layers.28.self_attn.q_proj
base_model.model.language_model.model.layers.28.self_attn.k_proj
base_model.model.language_model.model.layers.28.self_attn.v_proj
base_model.model.language_model.model.layers.28.self_attn.o_proj
base_model.model.language_model.model.layers.29.self_attn.q_proj
base_model.model.language_model.model.layers.29.self_attn.k_proj
base_model.model.language_model.model.layers.29.self_attn.v_proj
base_model.model.language_model.model.layers.29.self_attn.o_proj
base_model.model.language_model.model.layers.30.self_attn.q_proj
base_model.model.language_model.model.layers.30.self_attn.k_proj
base_model.model.language_model.model.layers.30.self_attn.v_proj
base_model.model.language_model.model.layers.30.self_attn.o_proj
base_model.model.language_model.model.layers.31.self_attn.q_proj
base_model.model.language_model.model.layers.31.self_attn.k_proj
base_model.model.language_model.model.layers.31.self_attn.v_proj
base_model.model.language_model.model.layers.31.self_attn.o_proj
```

### LLM MLP Gate/Up/Down (96 个模块)
```text
base_model.model.language_model.model.layers.0.mlp.gate_proj
base_model.model.language_model.model.layers.0.mlp.up_proj
base_model.model.language_model.model.layers.0.mlp.down_proj
base_model.model.language_model.model.layers.1.mlp.gate_proj
base_model.model.language_model.model.layers.1.mlp.up_proj
base_model.model.language_model.model.layers.1.mlp.down_proj
base_model.model.language_model.model.layers.2.mlp.gate_proj
base_model.model.language_model.model.layers.2.mlp.up_proj
base_model.model.language_model.model.layers.2.mlp.down_proj
base_model.model.language_model.model.layers.3.mlp.gate_proj
base_model.model.language_model.model.layers.3.mlp.up_proj
base_model.model.language_model.model.layers.3.mlp.down_proj
base_model.model.language_model.model.layers.4.mlp.gate_proj
base_model.model.language_model.model.layers.4.mlp.up_proj
base_model.model.language_model.model.layers.4.mlp.down_proj
base_model.model.language_model.model.layers.5.mlp.gate_proj
base_model.model.language_model.model.layers.5.mlp.up_proj
base_model.model.language_model.model.layers.5.mlp.down_proj
base_model.model.language_model.model.layers.6.mlp.gate_proj
base_model.model.language_model.model.layers.6.mlp.up_proj
base_model.model.language_model.model.layers.6.mlp.down_proj
base_model.model.language_model.model.layers.7.mlp.gate_proj
base_model.model.language_model.model.layers.7.mlp.up_proj
base_model.model.language_model.model.layers.7.mlp.down_proj
base_model.model.language_model.model.layers.8.mlp.gate_proj
base_model.model.language_model.model.layers.8.mlp.up_proj
base_model.model.language_model.model.layers.8.mlp.down_proj
base_model.model.language_model.model.layers.9.mlp.gate_proj
base_model.model.language_model.model.layers.9.mlp.up_proj
base_model.model.language_model.model.layers.9.mlp.down_proj
base_model.model.language_model.model.layers.10.mlp.gate_proj
base_model.model.language_model.model.layers.10.mlp.up_proj
base_model.model.language_model.model.layers.10.mlp.down_proj
base_model.model.language_model.model.layers.11.mlp.gate_proj
base_model.model.language_model.model.layers.11.mlp.up_proj
base_model.model.language_model.model.layers.11.mlp.down_proj
base_model.model.language_model.model.layers.12.mlp.gate_proj
base_model.model.language_model.model.layers.12.mlp.up_proj
base_model.model.language_model.model.layers.12.mlp.down_proj
base_model.model.language_model.model.layers.13.mlp.gate_proj
base_model.model.language_model.model.layers.13.mlp.up_proj
base_model.model.language_model.model.layers.13.mlp.down_proj
base_model.model.language_model.model.layers.14.mlp.gate_proj
base_model.model.language_model.model.layers.14.mlp.up_proj
base_model.model.language_model.model.layers.14.mlp.down_proj
base_model.model.language_model.model.layers.15.mlp.gate_proj
base_model.model.language_model.model.layers.15.mlp.up_proj
base_model.model.language_model.model.layers.15.mlp.down_proj
base_model.model.language_model.model.layers.16.mlp.gate_proj
base_model.model.language_model.model.layers.16.mlp.up_proj
base_model.model.language_model.model.layers.16.mlp.down_proj
base_model.model.language_model.model.layers.17.mlp.gate_proj
base_model.model.language_model.model.layers.17.mlp.up_proj
base_model.model.language_model.model.layers.17.mlp.down_proj
base_model.model.language_model.model.layers.18.mlp.gate_proj
base_model.model.language_model.model.layers.18.mlp.up_proj
base_model.model.language_model.model.layers.18.mlp.down_proj
base_model.model.language_model.model.layers.19.mlp.gate_proj
base_model.model.language_model.model.layers.19.mlp.up_proj
base_model.model.language_model.model.layers.19.mlp.down_proj
base_model.model.language_model.model.layers.20.mlp.gate_proj
base_model.model.language_model.model.layers.20.mlp.up_proj
base_model.model.language_model.model.layers.20.mlp.down_proj
base_model.model.language_model.model.layers.21.mlp.gate_proj
base_model.model.language_model.model.layers.21.mlp.up_proj
base_model.model.language_model.model.layers.21.mlp.down_proj
base_model.model.language_model.model.layers.22.mlp.gate_proj
base_model.model.language_model.model.layers.22.mlp.up_proj
base_model.model.language_model.model.layers.22.mlp.down_proj
base_model.model.language_model.model.layers.23.mlp.gate_proj
base_model.model.language_model.model.layers.23.mlp.up_proj
base_model.model.language_model.model.layers.23.mlp.down_proj
base_model.model.language_model.model.layers.24.mlp.gate_proj
base_model.model.language_model.model.layers.24.mlp.up_proj
base_model.model.language_model.model.layers.24.mlp.down_proj
base_model.model.language_model.model.layers.25.mlp.gate_proj
base_model.model.language_model.model.layers.25.mlp.up_proj
base_model.model.language_model.model.layers.25.mlp.down_proj
base_model.model.language_model.model.layers.26.mlp.gate_proj
base_model.model.language_model.model.layers.26.mlp.up_proj
base_model.model.language_model.model.layers.26.mlp.down_proj
base_model.model.language_model.model.layers.27.mlp.gate_proj
base_model.model.language_model.model.layers.27.mlp.up_proj
base_model.model.language_model.model.layers.27.mlp.down_proj
base_model.model.language_model.model.layers.28.mlp.gate_proj
base_model.model.language_model.model.layers.28.mlp.up_proj
base_model.model.language_model.model.layers.28.mlp.down_proj
base_model.model.language_model.model.layers.29.mlp.gate_proj
base_model.model.language_model.model.layers.29.mlp.up_proj
base_model.model.language_model.model.layers.29.mlp.down_proj
base_model.model.language_model.model.layers.30.mlp.gate_proj
base_model.model.language_model.model.layers.30.mlp.up_proj
base_model.model.language_model.model.layers.30.mlp.down_proj
base_model.model.language_model.model.layers.31.mlp.gate_proj
base_model.model.language_model.model.layers.31.mlp.up_proj
base_model.model.language_model.model.layers.31.mlp.down_proj
```

### LM Head / Action Head (1 个模块)
```text
base_model.model.language_model.lm_head
```

## 5. 全部 878 个 `requires_grad=True` 参数完整列表

```text
001 | base_model.model.vision_backbone.featurizer.patch_embed.proj.lora_A.default.weight | shape=[32, 3, 14, 14] | numel=18816 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
002 | base_model.model.vision_backbone.featurizer.patch_embed.proj.lora_B.default.weight | shape=[1024, 32, 1, 1] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
003 | base_model.model.vision_backbone.featurizer.blocks.0.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
004 | base_model.model.vision_backbone.featurizer.blocks.0.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
005 | base_model.model.vision_backbone.featurizer.blocks.0.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
006 | base_model.model.vision_backbone.featurizer.blocks.0.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
007 | base_model.model.vision_backbone.featurizer.blocks.0.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
008 | base_model.model.vision_backbone.featurizer.blocks.0.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
009 | base_model.model.vision_backbone.featurizer.blocks.0.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
010 | base_model.model.vision_backbone.featurizer.blocks.0.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
011 | base_model.model.vision_backbone.featurizer.blocks.1.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
012 | base_model.model.vision_backbone.featurizer.blocks.1.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
013 | base_model.model.vision_backbone.featurizer.blocks.1.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
014 | base_model.model.vision_backbone.featurizer.blocks.1.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
015 | base_model.model.vision_backbone.featurizer.blocks.1.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
016 | base_model.model.vision_backbone.featurizer.blocks.1.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
017 | base_model.model.vision_backbone.featurizer.blocks.1.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
018 | base_model.model.vision_backbone.featurizer.blocks.1.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
019 | base_model.model.vision_backbone.featurizer.blocks.2.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
020 | base_model.model.vision_backbone.featurizer.blocks.2.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
021 | base_model.model.vision_backbone.featurizer.blocks.2.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
022 | base_model.model.vision_backbone.featurizer.blocks.2.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
023 | base_model.model.vision_backbone.featurizer.blocks.2.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
024 | base_model.model.vision_backbone.featurizer.blocks.2.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
025 | base_model.model.vision_backbone.featurizer.blocks.2.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
026 | base_model.model.vision_backbone.featurizer.blocks.2.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
027 | base_model.model.vision_backbone.featurizer.blocks.3.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
028 | base_model.model.vision_backbone.featurizer.blocks.3.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
029 | base_model.model.vision_backbone.featurizer.blocks.3.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
030 | base_model.model.vision_backbone.featurizer.blocks.3.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
031 | base_model.model.vision_backbone.featurizer.blocks.3.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
032 | base_model.model.vision_backbone.featurizer.blocks.3.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
033 | base_model.model.vision_backbone.featurizer.blocks.3.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
034 | base_model.model.vision_backbone.featurizer.blocks.3.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
035 | base_model.model.vision_backbone.featurizer.blocks.4.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
036 | base_model.model.vision_backbone.featurizer.blocks.4.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
037 | base_model.model.vision_backbone.featurizer.blocks.4.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
038 | base_model.model.vision_backbone.featurizer.blocks.4.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
039 | base_model.model.vision_backbone.featurizer.blocks.4.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
040 | base_model.model.vision_backbone.featurizer.blocks.4.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
041 | base_model.model.vision_backbone.featurizer.blocks.4.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
042 | base_model.model.vision_backbone.featurizer.blocks.4.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
043 | base_model.model.vision_backbone.featurizer.blocks.5.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
044 | base_model.model.vision_backbone.featurizer.blocks.5.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
045 | base_model.model.vision_backbone.featurizer.blocks.5.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
046 | base_model.model.vision_backbone.featurizer.blocks.5.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
047 | base_model.model.vision_backbone.featurizer.blocks.5.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
048 | base_model.model.vision_backbone.featurizer.blocks.5.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
049 | base_model.model.vision_backbone.featurizer.blocks.5.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
050 | base_model.model.vision_backbone.featurizer.blocks.5.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
051 | base_model.model.vision_backbone.featurizer.blocks.6.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
052 | base_model.model.vision_backbone.featurizer.blocks.6.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
053 | base_model.model.vision_backbone.featurizer.blocks.6.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
054 | base_model.model.vision_backbone.featurizer.blocks.6.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
055 | base_model.model.vision_backbone.featurizer.blocks.6.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
056 | base_model.model.vision_backbone.featurizer.blocks.6.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
057 | base_model.model.vision_backbone.featurizer.blocks.6.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
058 | base_model.model.vision_backbone.featurizer.blocks.6.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
059 | base_model.model.vision_backbone.featurizer.blocks.7.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
060 | base_model.model.vision_backbone.featurizer.blocks.7.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
061 | base_model.model.vision_backbone.featurizer.blocks.7.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
062 | base_model.model.vision_backbone.featurizer.blocks.7.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
063 | base_model.model.vision_backbone.featurizer.blocks.7.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
064 | base_model.model.vision_backbone.featurizer.blocks.7.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
065 | base_model.model.vision_backbone.featurizer.blocks.7.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
066 | base_model.model.vision_backbone.featurizer.blocks.7.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
067 | base_model.model.vision_backbone.featurizer.blocks.8.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
068 | base_model.model.vision_backbone.featurizer.blocks.8.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
069 | base_model.model.vision_backbone.featurizer.blocks.8.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
070 | base_model.model.vision_backbone.featurizer.blocks.8.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
071 | base_model.model.vision_backbone.featurizer.blocks.8.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
072 | base_model.model.vision_backbone.featurizer.blocks.8.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
073 | base_model.model.vision_backbone.featurizer.blocks.8.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
074 | base_model.model.vision_backbone.featurizer.blocks.8.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
075 | base_model.model.vision_backbone.featurizer.blocks.9.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
076 | base_model.model.vision_backbone.featurizer.blocks.9.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
077 | base_model.model.vision_backbone.featurizer.blocks.9.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
078 | base_model.model.vision_backbone.featurizer.blocks.9.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
079 | base_model.model.vision_backbone.featurizer.blocks.9.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
080 | base_model.model.vision_backbone.featurizer.blocks.9.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
081 | base_model.model.vision_backbone.featurizer.blocks.9.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
082 | base_model.model.vision_backbone.featurizer.blocks.9.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
083 | base_model.model.vision_backbone.featurizer.blocks.10.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
084 | base_model.model.vision_backbone.featurizer.blocks.10.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
085 | base_model.model.vision_backbone.featurizer.blocks.10.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
086 | base_model.model.vision_backbone.featurizer.blocks.10.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
087 | base_model.model.vision_backbone.featurizer.blocks.10.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
088 | base_model.model.vision_backbone.featurizer.blocks.10.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
089 | base_model.model.vision_backbone.featurizer.blocks.10.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
090 | base_model.model.vision_backbone.featurizer.blocks.10.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
091 | base_model.model.vision_backbone.featurizer.blocks.11.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
092 | base_model.model.vision_backbone.featurizer.blocks.11.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
093 | base_model.model.vision_backbone.featurizer.blocks.11.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
094 | base_model.model.vision_backbone.featurizer.blocks.11.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
095 | base_model.model.vision_backbone.featurizer.blocks.11.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
096 | base_model.model.vision_backbone.featurizer.blocks.11.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
097 | base_model.model.vision_backbone.featurizer.blocks.11.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
098 | base_model.model.vision_backbone.featurizer.blocks.11.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
099 | base_model.model.vision_backbone.featurizer.blocks.12.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
100 | base_model.model.vision_backbone.featurizer.blocks.12.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
101 | base_model.model.vision_backbone.featurizer.blocks.12.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
102 | base_model.model.vision_backbone.featurizer.blocks.12.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
103 | base_model.model.vision_backbone.featurizer.blocks.12.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
104 | base_model.model.vision_backbone.featurizer.blocks.12.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
105 | base_model.model.vision_backbone.featurizer.blocks.12.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
106 | base_model.model.vision_backbone.featurizer.blocks.12.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
107 | base_model.model.vision_backbone.featurizer.blocks.13.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
108 | base_model.model.vision_backbone.featurizer.blocks.13.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
109 | base_model.model.vision_backbone.featurizer.blocks.13.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
110 | base_model.model.vision_backbone.featurizer.blocks.13.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
111 | base_model.model.vision_backbone.featurizer.blocks.13.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
112 | base_model.model.vision_backbone.featurizer.blocks.13.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
113 | base_model.model.vision_backbone.featurizer.blocks.13.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
114 | base_model.model.vision_backbone.featurizer.blocks.13.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
115 | base_model.model.vision_backbone.featurizer.blocks.14.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
116 | base_model.model.vision_backbone.featurizer.blocks.14.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
117 | base_model.model.vision_backbone.featurizer.blocks.14.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
118 | base_model.model.vision_backbone.featurizer.blocks.14.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
119 | base_model.model.vision_backbone.featurizer.blocks.14.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
120 | base_model.model.vision_backbone.featurizer.blocks.14.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
121 | base_model.model.vision_backbone.featurizer.blocks.14.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
122 | base_model.model.vision_backbone.featurizer.blocks.14.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
123 | base_model.model.vision_backbone.featurizer.blocks.15.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
124 | base_model.model.vision_backbone.featurizer.blocks.15.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
125 | base_model.model.vision_backbone.featurizer.blocks.15.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
126 | base_model.model.vision_backbone.featurizer.blocks.15.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
127 | base_model.model.vision_backbone.featurizer.blocks.15.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
128 | base_model.model.vision_backbone.featurizer.blocks.15.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
129 | base_model.model.vision_backbone.featurizer.blocks.15.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
130 | base_model.model.vision_backbone.featurizer.blocks.15.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
131 | base_model.model.vision_backbone.featurizer.blocks.16.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
132 | base_model.model.vision_backbone.featurizer.blocks.16.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
133 | base_model.model.vision_backbone.featurizer.blocks.16.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
134 | base_model.model.vision_backbone.featurizer.blocks.16.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
135 | base_model.model.vision_backbone.featurizer.blocks.16.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
136 | base_model.model.vision_backbone.featurizer.blocks.16.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
137 | base_model.model.vision_backbone.featurizer.blocks.16.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
138 | base_model.model.vision_backbone.featurizer.blocks.16.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
139 | base_model.model.vision_backbone.featurizer.blocks.17.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
140 | base_model.model.vision_backbone.featurizer.blocks.17.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
141 | base_model.model.vision_backbone.featurizer.blocks.17.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
142 | base_model.model.vision_backbone.featurizer.blocks.17.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
143 | base_model.model.vision_backbone.featurizer.blocks.17.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
144 | base_model.model.vision_backbone.featurizer.blocks.17.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
145 | base_model.model.vision_backbone.featurizer.blocks.17.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
146 | base_model.model.vision_backbone.featurizer.blocks.17.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
147 | base_model.model.vision_backbone.featurizer.blocks.18.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
148 | base_model.model.vision_backbone.featurizer.blocks.18.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
149 | base_model.model.vision_backbone.featurizer.blocks.18.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
150 | base_model.model.vision_backbone.featurizer.blocks.18.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
151 | base_model.model.vision_backbone.featurizer.blocks.18.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
152 | base_model.model.vision_backbone.featurizer.blocks.18.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
153 | base_model.model.vision_backbone.featurizer.blocks.18.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
154 | base_model.model.vision_backbone.featurizer.blocks.18.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
155 | base_model.model.vision_backbone.featurizer.blocks.19.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
156 | base_model.model.vision_backbone.featurizer.blocks.19.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
157 | base_model.model.vision_backbone.featurizer.blocks.19.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
158 | base_model.model.vision_backbone.featurizer.blocks.19.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
159 | base_model.model.vision_backbone.featurizer.blocks.19.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
160 | base_model.model.vision_backbone.featurizer.blocks.19.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
161 | base_model.model.vision_backbone.featurizer.blocks.19.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
162 | base_model.model.vision_backbone.featurizer.blocks.19.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
163 | base_model.model.vision_backbone.featurizer.blocks.20.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
164 | base_model.model.vision_backbone.featurizer.blocks.20.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
165 | base_model.model.vision_backbone.featurizer.blocks.20.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
166 | base_model.model.vision_backbone.featurizer.blocks.20.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
167 | base_model.model.vision_backbone.featurizer.blocks.20.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
168 | base_model.model.vision_backbone.featurizer.blocks.20.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
169 | base_model.model.vision_backbone.featurizer.blocks.20.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
170 | base_model.model.vision_backbone.featurizer.blocks.20.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
171 | base_model.model.vision_backbone.featurizer.blocks.21.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
172 | base_model.model.vision_backbone.featurizer.blocks.21.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
173 | base_model.model.vision_backbone.featurizer.blocks.21.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
174 | base_model.model.vision_backbone.featurizer.blocks.21.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
175 | base_model.model.vision_backbone.featurizer.blocks.21.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
176 | base_model.model.vision_backbone.featurizer.blocks.21.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
177 | base_model.model.vision_backbone.featurizer.blocks.21.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
178 | base_model.model.vision_backbone.featurizer.blocks.21.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
179 | base_model.model.vision_backbone.featurizer.blocks.22.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
180 | base_model.model.vision_backbone.featurizer.blocks.22.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
181 | base_model.model.vision_backbone.featurizer.blocks.22.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
182 | base_model.model.vision_backbone.featurizer.blocks.22.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
183 | base_model.model.vision_backbone.featurizer.blocks.22.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
184 | base_model.model.vision_backbone.featurizer.blocks.22.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
185 | base_model.model.vision_backbone.featurizer.blocks.22.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
186 | base_model.model.vision_backbone.featurizer.blocks.22.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
187 | base_model.model.vision_backbone.featurizer.blocks.23.attn.qkv.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
188 | base_model.model.vision_backbone.featurizer.blocks.23.attn.qkv.lora_B.default.weight | shape=[3072, 32] | numel=98304 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
189 | base_model.model.vision_backbone.featurizer.blocks.23.attn.proj.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
190 | base_model.model.vision_backbone.featurizer.blocks.23.attn.proj.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
191 | base_model.model.vision_backbone.featurizer.blocks.23.mlp.fc1.lora_A.default.weight | shape=[32, 1024] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
192 | base_model.model.vision_backbone.featurizer.blocks.23.mlp.fc1.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
193 | base_model.model.vision_backbone.featurizer.blocks.23.mlp.fc2.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
194 | base_model.model.vision_backbone.featurizer.blocks.23.mlp.fc2.lora_B.default.weight | shape=[1024, 32] | numel=32768 | dtype=torch.bfloat16 | bucket=DINOv2 Vision Encoder | in_opt=True
195 | base_model.model.vision_backbone.fused_featurizer.patch_embed.proj.lora_A.default.weight | shape=[32, 3, 14, 14] | numel=18816 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
196 | base_model.model.vision_backbone.fused_featurizer.patch_embed.proj.lora_B.default.weight | shape=[1152, 32, 1, 1] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
197 | base_model.model.vision_backbone.fused_featurizer.blocks.0.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
198 | base_model.model.vision_backbone.fused_featurizer.blocks.0.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
199 | base_model.model.vision_backbone.fused_featurizer.blocks.0.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
200 | base_model.model.vision_backbone.fused_featurizer.blocks.0.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
201 | base_model.model.vision_backbone.fused_featurizer.blocks.0.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
202 | base_model.model.vision_backbone.fused_featurizer.blocks.0.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
203 | base_model.model.vision_backbone.fused_featurizer.blocks.0.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
204 | base_model.model.vision_backbone.fused_featurizer.blocks.0.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
205 | base_model.model.vision_backbone.fused_featurizer.blocks.1.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
206 | base_model.model.vision_backbone.fused_featurizer.blocks.1.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
207 | base_model.model.vision_backbone.fused_featurizer.blocks.1.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
208 | base_model.model.vision_backbone.fused_featurizer.blocks.1.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
209 | base_model.model.vision_backbone.fused_featurizer.blocks.1.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
210 | base_model.model.vision_backbone.fused_featurizer.blocks.1.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
211 | base_model.model.vision_backbone.fused_featurizer.blocks.1.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
212 | base_model.model.vision_backbone.fused_featurizer.blocks.1.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
213 | base_model.model.vision_backbone.fused_featurizer.blocks.2.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
214 | base_model.model.vision_backbone.fused_featurizer.blocks.2.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
215 | base_model.model.vision_backbone.fused_featurizer.blocks.2.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
216 | base_model.model.vision_backbone.fused_featurizer.blocks.2.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
217 | base_model.model.vision_backbone.fused_featurizer.blocks.2.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
218 | base_model.model.vision_backbone.fused_featurizer.blocks.2.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
219 | base_model.model.vision_backbone.fused_featurizer.blocks.2.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
220 | base_model.model.vision_backbone.fused_featurizer.blocks.2.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
221 | base_model.model.vision_backbone.fused_featurizer.blocks.3.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
222 | base_model.model.vision_backbone.fused_featurizer.blocks.3.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
223 | base_model.model.vision_backbone.fused_featurizer.blocks.3.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
224 | base_model.model.vision_backbone.fused_featurizer.blocks.3.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
225 | base_model.model.vision_backbone.fused_featurizer.blocks.3.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
226 | base_model.model.vision_backbone.fused_featurizer.blocks.3.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
227 | base_model.model.vision_backbone.fused_featurizer.blocks.3.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
228 | base_model.model.vision_backbone.fused_featurizer.blocks.3.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
229 | base_model.model.vision_backbone.fused_featurizer.blocks.4.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
230 | base_model.model.vision_backbone.fused_featurizer.blocks.4.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
231 | base_model.model.vision_backbone.fused_featurizer.blocks.4.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
232 | base_model.model.vision_backbone.fused_featurizer.blocks.4.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
233 | base_model.model.vision_backbone.fused_featurizer.blocks.4.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
234 | base_model.model.vision_backbone.fused_featurizer.blocks.4.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
235 | base_model.model.vision_backbone.fused_featurizer.blocks.4.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
236 | base_model.model.vision_backbone.fused_featurizer.blocks.4.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
237 | base_model.model.vision_backbone.fused_featurizer.blocks.5.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
238 | base_model.model.vision_backbone.fused_featurizer.blocks.5.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
239 | base_model.model.vision_backbone.fused_featurizer.blocks.5.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
240 | base_model.model.vision_backbone.fused_featurizer.blocks.5.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
241 | base_model.model.vision_backbone.fused_featurizer.blocks.5.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
242 | base_model.model.vision_backbone.fused_featurizer.blocks.5.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
243 | base_model.model.vision_backbone.fused_featurizer.blocks.5.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
244 | base_model.model.vision_backbone.fused_featurizer.blocks.5.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
245 | base_model.model.vision_backbone.fused_featurizer.blocks.6.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
246 | base_model.model.vision_backbone.fused_featurizer.blocks.6.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
247 | base_model.model.vision_backbone.fused_featurizer.blocks.6.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
248 | base_model.model.vision_backbone.fused_featurizer.blocks.6.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
249 | base_model.model.vision_backbone.fused_featurizer.blocks.6.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
250 | base_model.model.vision_backbone.fused_featurizer.blocks.6.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
251 | base_model.model.vision_backbone.fused_featurizer.blocks.6.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
252 | base_model.model.vision_backbone.fused_featurizer.blocks.6.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
253 | base_model.model.vision_backbone.fused_featurizer.blocks.7.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
254 | base_model.model.vision_backbone.fused_featurizer.blocks.7.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
255 | base_model.model.vision_backbone.fused_featurizer.blocks.7.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
256 | base_model.model.vision_backbone.fused_featurizer.blocks.7.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
257 | base_model.model.vision_backbone.fused_featurizer.blocks.7.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
258 | base_model.model.vision_backbone.fused_featurizer.blocks.7.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
259 | base_model.model.vision_backbone.fused_featurizer.blocks.7.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
260 | base_model.model.vision_backbone.fused_featurizer.blocks.7.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
261 | base_model.model.vision_backbone.fused_featurizer.blocks.8.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
262 | base_model.model.vision_backbone.fused_featurizer.blocks.8.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
263 | base_model.model.vision_backbone.fused_featurizer.blocks.8.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
264 | base_model.model.vision_backbone.fused_featurizer.blocks.8.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
265 | base_model.model.vision_backbone.fused_featurizer.blocks.8.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
266 | base_model.model.vision_backbone.fused_featurizer.blocks.8.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
267 | base_model.model.vision_backbone.fused_featurizer.blocks.8.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
268 | base_model.model.vision_backbone.fused_featurizer.blocks.8.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
269 | base_model.model.vision_backbone.fused_featurizer.blocks.9.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
270 | base_model.model.vision_backbone.fused_featurizer.blocks.9.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
271 | base_model.model.vision_backbone.fused_featurizer.blocks.9.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
272 | base_model.model.vision_backbone.fused_featurizer.blocks.9.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
273 | base_model.model.vision_backbone.fused_featurizer.blocks.9.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
274 | base_model.model.vision_backbone.fused_featurizer.blocks.9.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
275 | base_model.model.vision_backbone.fused_featurizer.blocks.9.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
276 | base_model.model.vision_backbone.fused_featurizer.blocks.9.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
277 | base_model.model.vision_backbone.fused_featurizer.blocks.10.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
278 | base_model.model.vision_backbone.fused_featurizer.blocks.10.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
279 | base_model.model.vision_backbone.fused_featurizer.blocks.10.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
280 | base_model.model.vision_backbone.fused_featurizer.blocks.10.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
281 | base_model.model.vision_backbone.fused_featurizer.blocks.10.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
282 | base_model.model.vision_backbone.fused_featurizer.blocks.10.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
283 | base_model.model.vision_backbone.fused_featurizer.blocks.10.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
284 | base_model.model.vision_backbone.fused_featurizer.blocks.10.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
285 | base_model.model.vision_backbone.fused_featurizer.blocks.11.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
286 | base_model.model.vision_backbone.fused_featurizer.blocks.11.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
287 | base_model.model.vision_backbone.fused_featurizer.blocks.11.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
288 | base_model.model.vision_backbone.fused_featurizer.blocks.11.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
289 | base_model.model.vision_backbone.fused_featurizer.blocks.11.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
290 | base_model.model.vision_backbone.fused_featurizer.blocks.11.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
291 | base_model.model.vision_backbone.fused_featurizer.blocks.11.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
292 | base_model.model.vision_backbone.fused_featurizer.blocks.11.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
293 | base_model.model.vision_backbone.fused_featurizer.blocks.12.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
294 | base_model.model.vision_backbone.fused_featurizer.blocks.12.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
295 | base_model.model.vision_backbone.fused_featurizer.blocks.12.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
296 | base_model.model.vision_backbone.fused_featurizer.blocks.12.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
297 | base_model.model.vision_backbone.fused_featurizer.blocks.12.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
298 | base_model.model.vision_backbone.fused_featurizer.blocks.12.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
299 | base_model.model.vision_backbone.fused_featurizer.blocks.12.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
300 | base_model.model.vision_backbone.fused_featurizer.blocks.12.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
301 | base_model.model.vision_backbone.fused_featurizer.blocks.13.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
302 | base_model.model.vision_backbone.fused_featurizer.blocks.13.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
303 | base_model.model.vision_backbone.fused_featurizer.blocks.13.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
304 | base_model.model.vision_backbone.fused_featurizer.blocks.13.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
305 | base_model.model.vision_backbone.fused_featurizer.blocks.13.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
306 | base_model.model.vision_backbone.fused_featurizer.blocks.13.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
307 | base_model.model.vision_backbone.fused_featurizer.blocks.13.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
308 | base_model.model.vision_backbone.fused_featurizer.blocks.13.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
309 | base_model.model.vision_backbone.fused_featurizer.blocks.14.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
310 | base_model.model.vision_backbone.fused_featurizer.blocks.14.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
311 | base_model.model.vision_backbone.fused_featurizer.blocks.14.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
312 | base_model.model.vision_backbone.fused_featurizer.blocks.14.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
313 | base_model.model.vision_backbone.fused_featurizer.blocks.14.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
314 | base_model.model.vision_backbone.fused_featurizer.blocks.14.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
315 | base_model.model.vision_backbone.fused_featurizer.blocks.14.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
316 | base_model.model.vision_backbone.fused_featurizer.blocks.14.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
317 | base_model.model.vision_backbone.fused_featurizer.blocks.15.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
318 | base_model.model.vision_backbone.fused_featurizer.blocks.15.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
319 | base_model.model.vision_backbone.fused_featurizer.blocks.15.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
320 | base_model.model.vision_backbone.fused_featurizer.blocks.15.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
321 | base_model.model.vision_backbone.fused_featurizer.blocks.15.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
322 | base_model.model.vision_backbone.fused_featurizer.blocks.15.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
323 | base_model.model.vision_backbone.fused_featurizer.blocks.15.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
324 | base_model.model.vision_backbone.fused_featurizer.blocks.15.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
325 | base_model.model.vision_backbone.fused_featurizer.blocks.16.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
326 | base_model.model.vision_backbone.fused_featurizer.blocks.16.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
327 | base_model.model.vision_backbone.fused_featurizer.blocks.16.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
328 | base_model.model.vision_backbone.fused_featurizer.blocks.16.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
329 | base_model.model.vision_backbone.fused_featurizer.blocks.16.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
330 | base_model.model.vision_backbone.fused_featurizer.blocks.16.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
331 | base_model.model.vision_backbone.fused_featurizer.blocks.16.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
332 | base_model.model.vision_backbone.fused_featurizer.blocks.16.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
333 | base_model.model.vision_backbone.fused_featurizer.blocks.17.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
334 | base_model.model.vision_backbone.fused_featurizer.blocks.17.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
335 | base_model.model.vision_backbone.fused_featurizer.blocks.17.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
336 | base_model.model.vision_backbone.fused_featurizer.blocks.17.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
337 | base_model.model.vision_backbone.fused_featurizer.blocks.17.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
338 | base_model.model.vision_backbone.fused_featurizer.blocks.17.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
339 | base_model.model.vision_backbone.fused_featurizer.blocks.17.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
340 | base_model.model.vision_backbone.fused_featurizer.blocks.17.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
341 | base_model.model.vision_backbone.fused_featurizer.blocks.18.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
342 | base_model.model.vision_backbone.fused_featurizer.blocks.18.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
343 | base_model.model.vision_backbone.fused_featurizer.blocks.18.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
344 | base_model.model.vision_backbone.fused_featurizer.blocks.18.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
345 | base_model.model.vision_backbone.fused_featurizer.blocks.18.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
346 | base_model.model.vision_backbone.fused_featurizer.blocks.18.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
347 | base_model.model.vision_backbone.fused_featurizer.blocks.18.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
348 | base_model.model.vision_backbone.fused_featurizer.blocks.18.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
349 | base_model.model.vision_backbone.fused_featurizer.blocks.19.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
350 | base_model.model.vision_backbone.fused_featurizer.blocks.19.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
351 | base_model.model.vision_backbone.fused_featurizer.blocks.19.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
352 | base_model.model.vision_backbone.fused_featurizer.blocks.19.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
353 | base_model.model.vision_backbone.fused_featurizer.blocks.19.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
354 | base_model.model.vision_backbone.fused_featurizer.blocks.19.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
355 | base_model.model.vision_backbone.fused_featurizer.blocks.19.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
356 | base_model.model.vision_backbone.fused_featurizer.blocks.19.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
357 | base_model.model.vision_backbone.fused_featurizer.blocks.20.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
358 | base_model.model.vision_backbone.fused_featurizer.blocks.20.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
359 | base_model.model.vision_backbone.fused_featurizer.blocks.20.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
360 | base_model.model.vision_backbone.fused_featurizer.blocks.20.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
361 | base_model.model.vision_backbone.fused_featurizer.blocks.20.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
362 | base_model.model.vision_backbone.fused_featurizer.blocks.20.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
363 | base_model.model.vision_backbone.fused_featurizer.blocks.20.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
364 | base_model.model.vision_backbone.fused_featurizer.blocks.20.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
365 | base_model.model.vision_backbone.fused_featurizer.blocks.21.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
366 | base_model.model.vision_backbone.fused_featurizer.blocks.21.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
367 | base_model.model.vision_backbone.fused_featurizer.blocks.21.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
368 | base_model.model.vision_backbone.fused_featurizer.blocks.21.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
369 | base_model.model.vision_backbone.fused_featurizer.blocks.21.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
370 | base_model.model.vision_backbone.fused_featurizer.blocks.21.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
371 | base_model.model.vision_backbone.fused_featurizer.blocks.21.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
372 | base_model.model.vision_backbone.fused_featurizer.blocks.21.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
373 | base_model.model.vision_backbone.fused_featurizer.blocks.22.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
374 | base_model.model.vision_backbone.fused_featurizer.blocks.22.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
375 | base_model.model.vision_backbone.fused_featurizer.blocks.22.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
376 | base_model.model.vision_backbone.fused_featurizer.blocks.22.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
377 | base_model.model.vision_backbone.fused_featurizer.blocks.22.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
378 | base_model.model.vision_backbone.fused_featurizer.blocks.22.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
379 | base_model.model.vision_backbone.fused_featurizer.blocks.22.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
380 | base_model.model.vision_backbone.fused_featurizer.blocks.22.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
381 | base_model.model.vision_backbone.fused_featurizer.blocks.23.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
382 | base_model.model.vision_backbone.fused_featurizer.blocks.23.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
383 | base_model.model.vision_backbone.fused_featurizer.blocks.23.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
384 | base_model.model.vision_backbone.fused_featurizer.blocks.23.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
385 | base_model.model.vision_backbone.fused_featurizer.blocks.23.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
386 | base_model.model.vision_backbone.fused_featurizer.blocks.23.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
387 | base_model.model.vision_backbone.fused_featurizer.blocks.23.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
388 | base_model.model.vision_backbone.fused_featurizer.blocks.23.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
389 | base_model.model.vision_backbone.fused_featurizer.blocks.24.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
390 | base_model.model.vision_backbone.fused_featurizer.blocks.24.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
391 | base_model.model.vision_backbone.fused_featurizer.blocks.24.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
392 | base_model.model.vision_backbone.fused_featurizer.blocks.24.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
393 | base_model.model.vision_backbone.fused_featurizer.blocks.24.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
394 | base_model.model.vision_backbone.fused_featurizer.blocks.24.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
395 | base_model.model.vision_backbone.fused_featurizer.blocks.24.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
396 | base_model.model.vision_backbone.fused_featurizer.blocks.24.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
397 | base_model.model.vision_backbone.fused_featurizer.blocks.25.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
398 | base_model.model.vision_backbone.fused_featurizer.blocks.25.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
399 | base_model.model.vision_backbone.fused_featurizer.blocks.25.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
400 | base_model.model.vision_backbone.fused_featurizer.blocks.25.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
401 | base_model.model.vision_backbone.fused_featurizer.blocks.25.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
402 | base_model.model.vision_backbone.fused_featurizer.blocks.25.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
403 | base_model.model.vision_backbone.fused_featurizer.blocks.25.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
404 | base_model.model.vision_backbone.fused_featurizer.blocks.25.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
405 | base_model.model.vision_backbone.fused_featurizer.blocks.26.attn.qkv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
406 | base_model.model.vision_backbone.fused_featurizer.blocks.26.attn.qkv.lora_B.default.weight | shape=[3456, 32] | numel=110592 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
407 | base_model.model.vision_backbone.fused_featurizer.blocks.26.attn.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
408 | base_model.model.vision_backbone.fused_featurizer.blocks.26.attn.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
409 | base_model.model.vision_backbone.fused_featurizer.blocks.26.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
410 | base_model.model.vision_backbone.fused_featurizer.blocks.26.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
411 | base_model.model.vision_backbone.fused_featurizer.blocks.26.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
412 | base_model.model.vision_backbone.fused_featurizer.blocks.26.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
413 | base_model.model.vision_backbone.fused_featurizer.attn_pool.q.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
414 | base_model.model.vision_backbone.fused_featurizer.attn_pool.q.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
415 | base_model.model.vision_backbone.fused_featurizer.attn_pool.kv.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
416 | base_model.model.vision_backbone.fused_featurizer.attn_pool.kv.lora_B.default.weight | shape=[2304, 32] | numel=73728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
417 | base_model.model.vision_backbone.fused_featurizer.attn_pool.proj.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
418 | base_model.model.vision_backbone.fused_featurizer.attn_pool.proj.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
419 | base_model.model.vision_backbone.fused_featurizer.attn_pool.mlp.fc1.lora_A.default.weight | shape=[32, 1152] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
420 | base_model.model.vision_backbone.fused_featurizer.attn_pool.mlp.fc1.lora_B.default.weight | shape=[4304, 32] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
421 | base_model.model.vision_backbone.fused_featurizer.attn_pool.mlp.fc2.lora_A.default.weight | shape=[32, 4304] | numel=137728 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
422 | base_model.model.vision_backbone.fused_featurizer.attn_pool.mlp.fc2.lora_B.default.weight | shape=[1152, 32] | numel=36864 | dtype=torch.bfloat16 | bucket=SigLIP Vision Encoder | in_opt=True
423 | base_model.model.projector.fc1.lora_A.default.weight | shape=[32, 2176] | numel=69632 | dtype=torch.bfloat16 | bucket=Multimodal Projector | in_opt=True
424 | base_model.model.projector.fc1.lora_B.default.weight | shape=[8704, 32] | numel=278528 | dtype=torch.bfloat16 | bucket=Multimodal Projector | in_opt=True
425 | base_model.model.projector.fc2.lora_A.default.weight | shape=[32, 8704] | numel=278528 | dtype=torch.bfloat16 | bucket=Multimodal Projector | in_opt=True
426 | base_model.model.projector.fc2.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=Multimodal Projector | in_opt=True
427 | base_model.model.projector.fc3.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=Multimodal Projector | in_opt=True
428 | base_model.model.projector.fc3.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=Multimodal Projector | in_opt=True
429 | base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
430 | base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
431 | base_model.model.language_model.model.layers.0.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
432 | base_model.model.language_model.model.layers.0.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
433 | base_model.model.language_model.model.layers.0.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
434 | base_model.model.language_model.model.layers.0.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
435 | base_model.model.language_model.model.layers.0.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
436 | base_model.model.language_model.model.layers.0.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
437 | base_model.model.language_model.model.layers.0.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
438 | base_model.model.language_model.model.layers.0.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
439 | base_model.model.language_model.model.layers.0.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
440 | base_model.model.language_model.model.layers.0.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
441 | base_model.model.language_model.model.layers.0.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
442 | base_model.model.language_model.model.layers.0.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
443 | base_model.model.language_model.model.layers.1.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
444 | base_model.model.language_model.model.layers.1.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
445 | base_model.model.language_model.model.layers.1.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
446 | base_model.model.language_model.model.layers.1.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
447 | base_model.model.language_model.model.layers.1.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
448 | base_model.model.language_model.model.layers.1.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
449 | base_model.model.language_model.model.layers.1.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
450 | base_model.model.language_model.model.layers.1.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
451 | base_model.model.language_model.model.layers.1.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
452 | base_model.model.language_model.model.layers.1.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
453 | base_model.model.language_model.model.layers.1.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
454 | base_model.model.language_model.model.layers.1.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
455 | base_model.model.language_model.model.layers.1.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
456 | base_model.model.language_model.model.layers.1.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
457 | base_model.model.language_model.model.layers.2.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
458 | base_model.model.language_model.model.layers.2.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
459 | base_model.model.language_model.model.layers.2.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
460 | base_model.model.language_model.model.layers.2.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
461 | base_model.model.language_model.model.layers.2.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
462 | base_model.model.language_model.model.layers.2.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
463 | base_model.model.language_model.model.layers.2.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
464 | base_model.model.language_model.model.layers.2.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
465 | base_model.model.language_model.model.layers.2.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
466 | base_model.model.language_model.model.layers.2.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
467 | base_model.model.language_model.model.layers.2.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
468 | base_model.model.language_model.model.layers.2.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
469 | base_model.model.language_model.model.layers.2.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
470 | base_model.model.language_model.model.layers.2.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
471 | base_model.model.language_model.model.layers.3.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
472 | base_model.model.language_model.model.layers.3.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
473 | base_model.model.language_model.model.layers.3.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
474 | base_model.model.language_model.model.layers.3.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
475 | base_model.model.language_model.model.layers.3.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
476 | base_model.model.language_model.model.layers.3.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
477 | base_model.model.language_model.model.layers.3.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
478 | base_model.model.language_model.model.layers.3.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
479 | base_model.model.language_model.model.layers.3.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
480 | base_model.model.language_model.model.layers.3.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
481 | base_model.model.language_model.model.layers.3.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
482 | base_model.model.language_model.model.layers.3.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
483 | base_model.model.language_model.model.layers.3.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
484 | base_model.model.language_model.model.layers.3.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
485 | base_model.model.language_model.model.layers.4.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
486 | base_model.model.language_model.model.layers.4.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
487 | base_model.model.language_model.model.layers.4.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
488 | base_model.model.language_model.model.layers.4.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
489 | base_model.model.language_model.model.layers.4.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
490 | base_model.model.language_model.model.layers.4.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
491 | base_model.model.language_model.model.layers.4.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
492 | base_model.model.language_model.model.layers.4.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
493 | base_model.model.language_model.model.layers.4.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
494 | base_model.model.language_model.model.layers.4.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
495 | base_model.model.language_model.model.layers.4.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
496 | base_model.model.language_model.model.layers.4.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
497 | base_model.model.language_model.model.layers.4.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
498 | base_model.model.language_model.model.layers.4.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
499 | base_model.model.language_model.model.layers.5.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
500 | base_model.model.language_model.model.layers.5.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
501 | base_model.model.language_model.model.layers.5.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
502 | base_model.model.language_model.model.layers.5.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
503 | base_model.model.language_model.model.layers.5.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
504 | base_model.model.language_model.model.layers.5.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
505 | base_model.model.language_model.model.layers.5.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
506 | base_model.model.language_model.model.layers.5.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
507 | base_model.model.language_model.model.layers.5.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
508 | base_model.model.language_model.model.layers.5.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
509 | base_model.model.language_model.model.layers.5.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
510 | base_model.model.language_model.model.layers.5.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
511 | base_model.model.language_model.model.layers.5.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
512 | base_model.model.language_model.model.layers.5.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
513 | base_model.model.language_model.model.layers.6.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
514 | base_model.model.language_model.model.layers.6.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
515 | base_model.model.language_model.model.layers.6.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
516 | base_model.model.language_model.model.layers.6.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
517 | base_model.model.language_model.model.layers.6.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
518 | base_model.model.language_model.model.layers.6.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
519 | base_model.model.language_model.model.layers.6.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
520 | base_model.model.language_model.model.layers.6.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
521 | base_model.model.language_model.model.layers.6.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
522 | base_model.model.language_model.model.layers.6.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
523 | base_model.model.language_model.model.layers.6.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
524 | base_model.model.language_model.model.layers.6.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
525 | base_model.model.language_model.model.layers.6.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
526 | base_model.model.language_model.model.layers.6.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
527 | base_model.model.language_model.model.layers.7.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
528 | base_model.model.language_model.model.layers.7.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
529 | base_model.model.language_model.model.layers.7.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
530 | base_model.model.language_model.model.layers.7.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
531 | base_model.model.language_model.model.layers.7.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
532 | base_model.model.language_model.model.layers.7.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
533 | base_model.model.language_model.model.layers.7.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
534 | base_model.model.language_model.model.layers.7.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
535 | base_model.model.language_model.model.layers.7.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
536 | base_model.model.language_model.model.layers.7.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
537 | base_model.model.language_model.model.layers.7.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
538 | base_model.model.language_model.model.layers.7.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
539 | base_model.model.language_model.model.layers.7.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
540 | base_model.model.language_model.model.layers.7.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
541 | base_model.model.language_model.model.layers.8.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
542 | base_model.model.language_model.model.layers.8.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
543 | base_model.model.language_model.model.layers.8.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
544 | base_model.model.language_model.model.layers.8.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
545 | base_model.model.language_model.model.layers.8.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
546 | base_model.model.language_model.model.layers.8.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
547 | base_model.model.language_model.model.layers.8.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
548 | base_model.model.language_model.model.layers.8.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
549 | base_model.model.language_model.model.layers.8.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
550 | base_model.model.language_model.model.layers.8.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
551 | base_model.model.language_model.model.layers.8.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
552 | base_model.model.language_model.model.layers.8.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
553 | base_model.model.language_model.model.layers.8.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
554 | base_model.model.language_model.model.layers.8.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
555 | base_model.model.language_model.model.layers.9.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
556 | base_model.model.language_model.model.layers.9.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
557 | base_model.model.language_model.model.layers.9.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
558 | base_model.model.language_model.model.layers.9.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
559 | base_model.model.language_model.model.layers.9.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
560 | base_model.model.language_model.model.layers.9.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
561 | base_model.model.language_model.model.layers.9.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
562 | base_model.model.language_model.model.layers.9.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
563 | base_model.model.language_model.model.layers.9.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
564 | base_model.model.language_model.model.layers.9.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
565 | base_model.model.language_model.model.layers.9.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
566 | base_model.model.language_model.model.layers.9.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
567 | base_model.model.language_model.model.layers.9.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
568 | base_model.model.language_model.model.layers.9.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
569 | base_model.model.language_model.model.layers.10.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
570 | base_model.model.language_model.model.layers.10.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
571 | base_model.model.language_model.model.layers.10.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
572 | base_model.model.language_model.model.layers.10.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
573 | base_model.model.language_model.model.layers.10.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
574 | base_model.model.language_model.model.layers.10.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
575 | base_model.model.language_model.model.layers.10.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
576 | base_model.model.language_model.model.layers.10.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
577 | base_model.model.language_model.model.layers.10.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
578 | base_model.model.language_model.model.layers.10.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
579 | base_model.model.language_model.model.layers.10.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
580 | base_model.model.language_model.model.layers.10.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
581 | base_model.model.language_model.model.layers.10.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
582 | base_model.model.language_model.model.layers.10.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
583 | base_model.model.language_model.model.layers.11.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
584 | base_model.model.language_model.model.layers.11.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
585 | base_model.model.language_model.model.layers.11.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
586 | base_model.model.language_model.model.layers.11.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
587 | base_model.model.language_model.model.layers.11.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
588 | base_model.model.language_model.model.layers.11.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
589 | base_model.model.language_model.model.layers.11.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
590 | base_model.model.language_model.model.layers.11.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
591 | base_model.model.language_model.model.layers.11.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
592 | base_model.model.language_model.model.layers.11.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
593 | base_model.model.language_model.model.layers.11.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
594 | base_model.model.language_model.model.layers.11.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
595 | base_model.model.language_model.model.layers.11.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
596 | base_model.model.language_model.model.layers.11.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
597 | base_model.model.language_model.model.layers.12.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
598 | base_model.model.language_model.model.layers.12.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
599 | base_model.model.language_model.model.layers.12.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
600 | base_model.model.language_model.model.layers.12.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
601 | base_model.model.language_model.model.layers.12.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
602 | base_model.model.language_model.model.layers.12.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
603 | base_model.model.language_model.model.layers.12.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
604 | base_model.model.language_model.model.layers.12.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
605 | base_model.model.language_model.model.layers.12.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
606 | base_model.model.language_model.model.layers.12.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
607 | base_model.model.language_model.model.layers.12.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
608 | base_model.model.language_model.model.layers.12.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
609 | base_model.model.language_model.model.layers.12.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
610 | base_model.model.language_model.model.layers.12.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
611 | base_model.model.language_model.model.layers.13.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
612 | base_model.model.language_model.model.layers.13.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
613 | base_model.model.language_model.model.layers.13.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
614 | base_model.model.language_model.model.layers.13.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
615 | base_model.model.language_model.model.layers.13.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
616 | base_model.model.language_model.model.layers.13.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
617 | base_model.model.language_model.model.layers.13.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
618 | base_model.model.language_model.model.layers.13.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
619 | base_model.model.language_model.model.layers.13.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
620 | base_model.model.language_model.model.layers.13.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
621 | base_model.model.language_model.model.layers.13.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
622 | base_model.model.language_model.model.layers.13.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
623 | base_model.model.language_model.model.layers.13.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
624 | base_model.model.language_model.model.layers.13.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
625 | base_model.model.language_model.model.layers.14.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
626 | base_model.model.language_model.model.layers.14.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
627 | base_model.model.language_model.model.layers.14.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
628 | base_model.model.language_model.model.layers.14.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
629 | base_model.model.language_model.model.layers.14.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
630 | base_model.model.language_model.model.layers.14.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
631 | base_model.model.language_model.model.layers.14.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
632 | base_model.model.language_model.model.layers.14.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
633 | base_model.model.language_model.model.layers.14.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
634 | base_model.model.language_model.model.layers.14.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
635 | base_model.model.language_model.model.layers.14.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
636 | base_model.model.language_model.model.layers.14.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
637 | base_model.model.language_model.model.layers.14.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
638 | base_model.model.language_model.model.layers.14.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
639 | base_model.model.language_model.model.layers.15.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
640 | base_model.model.language_model.model.layers.15.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
641 | base_model.model.language_model.model.layers.15.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
642 | base_model.model.language_model.model.layers.15.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
643 | base_model.model.language_model.model.layers.15.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
644 | base_model.model.language_model.model.layers.15.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
645 | base_model.model.language_model.model.layers.15.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
646 | base_model.model.language_model.model.layers.15.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
647 | base_model.model.language_model.model.layers.15.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
648 | base_model.model.language_model.model.layers.15.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
649 | base_model.model.language_model.model.layers.15.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
650 | base_model.model.language_model.model.layers.15.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
651 | base_model.model.language_model.model.layers.15.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
652 | base_model.model.language_model.model.layers.15.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
653 | base_model.model.language_model.model.layers.16.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
654 | base_model.model.language_model.model.layers.16.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
655 | base_model.model.language_model.model.layers.16.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
656 | base_model.model.language_model.model.layers.16.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
657 | base_model.model.language_model.model.layers.16.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
658 | base_model.model.language_model.model.layers.16.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
659 | base_model.model.language_model.model.layers.16.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
660 | base_model.model.language_model.model.layers.16.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
661 | base_model.model.language_model.model.layers.16.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
662 | base_model.model.language_model.model.layers.16.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
663 | base_model.model.language_model.model.layers.16.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
664 | base_model.model.language_model.model.layers.16.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
665 | base_model.model.language_model.model.layers.16.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
666 | base_model.model.language_model.model.layers.16.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
667 | base_model.model.language_model.model.layers.17.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
668 | base_model.model.language_model.model.layers.17.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
669 | base_model.model.language_model.model.layers.17.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
670 | base_model.model.language_model.model.layers.17.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
671 | base_model.model.language_model.model.layers.17.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
672 | base_model.model.language_model.model.layers.17.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
673 | base_model.model.language_model.model.layers.17.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
674 | base_model.model.language_model.model.layers.17.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
675 | base_model.model.language_model.model.layers.17.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
676 | base_model.model.language_model.model.layers.17.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
677 | base_model.model.language_model.model.layers.17.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
678 | base_model.model.language_model.model.layers.17.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
679 | base_model.model.language_model.model.layers.17.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
680 | base_model.model.language_model.model.layers.17.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
681 | base_model.model.language_model.model.layers.18.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
682 | base_model.model.language_model.model.layers.18.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
683 | base_model.model.language_model.model.layers.18.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
684 | base_model.model.language_model.model.layers.18.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
685 | base_model.model.language_model.model.layers.18.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
686 | base_model.model.language_model.model.layers.18.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
687 | base_model.model.language_model.model.layers.18.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
688 | base_model.model.language_model.model.layers.18.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
689 | base_model.model.language_model.model.layers.18.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
690 | base_model.model.language_model.model.layers.18.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
691 | base_model.model.language_model.model.layers.18.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
692 | base_model.model.language_model.model.layers.18.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
693 | base_model.model.language_model.model.layers.18.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
694 | base_model.model.language_model.model.layers.18.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
695 | base_model.model.language_model.model.layers.19.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
696 | base_model.model.language_model.model.layers.19.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
697 | base_model.model.language_model.model.layers.19.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
698 | base_model.model.language_model.model.layers.19.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
699 | base_model.model.language_model.model.layers.19.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
700 | base_model.model.language_model.model.layers.19.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
701 | base_model.model.language_model.model.layers.19.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
702 | base_model.model.language_model.model.layers.19.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
703 | base_model.model.language_model.model.layers.19.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
704 | base_model.model.language_model.model.layers.19.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
705 | base_model.model.language_model.model.layers.19.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
706 | base_model.model.language_model.model.layers.19.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
707 | base_model.model.language_model.model.layers.19.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
708 | base_model.model.language_model.model.layers.19.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
709 | base_model.model.language_model.model.layers.20.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
710 | base_model.model.language_model.model.layers.20.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
711 | base_model.model.language_model.model.layers.20.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
712 | base_model.model.language_model.model.layers.20.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
713 | base_model.model.language_model.model.layers.20.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
714 | base_model.model.language_model.model.layers.20.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
715 | base_model.model.language_model.model.layers.20.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
716 | base_model.model.language_model.model.layers.20.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
717 | base_model.model.language_model.model.layers.20.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
718 | base_model.model.language_model.model.layers.20.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
719 | base_model.model.language_model.model.layers.20.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
720 | base_model.model.language_model.model.layers.20.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
721 | base_model.model.language_model.model.layers.20.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
722 | base_model.model.language_model.model.layers.20.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
723 | base_model.model.language_model.model.layers.21.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
724 | base_model.model.language_model.model.layers.21.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
725 | base_model.model.language_model.model.layers.21.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
726 | base_model.model.language_model.model.layers.21.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
727 | base_model.model.language_model.model.layers.21.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
728 | base_model.model.language_model.model.layers.21.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
729 | base_model.model.language_model.model.layers.21.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
730 | base_model.model.language_model.model.layers.21.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
731 | base_model.model.language_model.model.layers.21.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
732 | base_model.model.language_model.model.layers.21.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
733 | base_model.model.language_model.model.layers.21.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
734 | base_model.model.language_model.model.layers.21.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
735 | base_model.model.language_model.model.layers.21.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
736 | base_model.model.language_model.model.layers.21.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
737 | base_model.model.language_model.model.layers.22.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
738 | base_model.model.language_model.model.layers.22.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
739 | base_model.model.language_model.model.layers.22.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
740 | base_model.model.language_model.model.layers.22.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
741 | base_model.model.language_model.model.layers.22.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
742 | base_model.model.language_model.model.layers.22.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
743 | base_model.model.language_model.model.layers.22.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
744 | base_model.model.language_model.model.layers.22.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
745 | base_model.model.language_model.model.layers.22.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
746 | base_model.model.language_model.model.layers.22.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
747 | base_model.model.language_model.model.layers.22.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
748 | base_model.model.language_model.model.layers.22.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
749 | base_model.model.language_model.model.layers.22.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
750 | base_model.model.language_model.model.layers.22.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
751 | base_model.model.language_model.model.layers.23.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
752 | base_model.model.language_model.model.layers.23.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
753 | base_model.model.language_model.model.layers.23.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
754 | base_model.model.language_model.model.layers.23.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
755 | base_model.model.language_model.model.layers.23.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
756 | base_model.model.language_model.model.layers.23.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
757 | base_model.model.language_model.model.layers.23.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
758 | base_model.model.language_model.model.layers.23.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
759 | base_model.model.language_model.model.layers.23.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
760 | base_model.model.language_model.model.layers.23.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
761 | base_model.model.language_model.model.layers.23.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
762 | base_model.model.language_model.model.layers.23.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
763 | base_model.model.language_model.model.layers.23.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
764 | base_model.model.language_model.model.layers.23.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
765 | base_model.model.language_model.model.layers.24.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
766 | base_model.model.language_model.model.layers.24.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
767 | base_model.model.language_model.model.layers.24.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
768 | base_model.model.language_model.model.layers.24.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
769 | base_model.model.language_model.model.layers.24.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
770 | base_model.model.language_model.model.layers.24.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
771 | base_model.model.language_model.model.layers.24.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
772 | base_model.model.language_model.model.layers.24.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
773 | base_model.model.language_model.model.layers.24.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
774 | base_model.model.language_model.model.layers.24.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
775 | base_model.model.language_model.model.layers.24.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
776 | base_model.model.language_model.model.layers.24.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
777 | base_model.model.language_model.model.layers.24.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
778 | base_model.model.language_model.model.layers.24.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
779 | base_model.model.language_model.model.layers.25.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
780 | base_model.model.language_model.model.layers.25.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
781 | base_model.model.language_model.model.layers.25.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
782 | base_model.model.language_model.model.layers.25.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
783 | base_model.model.language_model.model.layers.25.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
784 | base_model.model.language_model.model.layers.25.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
785 | base_model.model.language_model.model.layers.25.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
786 | base_model.model.language_model.model.layers.25.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
787 | base_model.model.language_model.model.layers.25.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
788 | base_model.model.language_model.model.layers.25.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
789 | base_model.model.language_model.model.layers.25.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
790 | base_model.model.language_model.model.layers.25.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
791 | base_model.model.language_model.model.layers.25.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
792 | base_model.model.language_model.model.layers.25.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
793 | base_model.model.language_model.model.layers.26.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
794 | base_model.model.language_model.model.layers.26.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
795 | base_model.model.language_model.model.layers.26.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
796 | base_model.model.language_model.model.layers.26.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
797 | base_model.model.language_model.model.layers.26.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
798 | base_model.model.language_model.model.layers.26.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
799 | base_model.model.language_model.model.layers.26.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
800 | base_model.model.language_model.model.layers.26.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
801 | base_model.model.language_model.model.layers.26.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
802 | base_model.model.language_model.model.layers.26.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
803 | base_model.model.language_model.model.layers.26.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
804 | base_model.model.language_model.model.layers.26.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
805 | base_model.model.language_model.model.layers.26.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
806 | base_model.model.language_model.model.layers.26.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
807 | base_model.model.language_model.model.layers.27.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
808 | base_model.model.language_model.model.layers.27.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
809 | base_model.model.language_model.model.layers.27.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
810 | base_model.model.language_model.model.layers.27.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
811 | base_model.model.language_model.model.layers.27.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
812 | base_model.model.language_model.model.layers.27.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
813 | base_model.model.language_model.model.layers.27.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
814 | base_model.model.language_model.model.layers.27.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
815 | base_model.model.language_model.model.layers.27.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
816 | base_model.model.language_model.model.layers.27.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
817 | base_model.model.language_model.model.layers.27.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
818 | base_model.model.language_model.model.layers.27.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
819 | base_model.model.language_model.model.layers.27.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
820 | base_model.model.language_model.model.layers.27.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
821 | base_model.model.language_model.model.layers.28.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
822 | base_model.model.language_model.model.layers.28.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
823 | base_model.model.language_model.model.layers.28.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
824 | base_model.model.language_model.model.layers.28.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
825 | base_model.model.language_model.model.layers.28.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
826 | base_model.model.language_model.model.layers.28.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
827 | base_model.model.language_model.model.layers.28.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
828 | base_model.model.language_model.model.layers.28.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
829 | base_model.model.language_model.model.layers.28.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
830 | base_model.model.language_model.model.layers.28.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
831 | base_model.model.language_model.model.layers.28.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
832 | base_model.model.language_model.model.layers.28.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
833 | base_model.model.language_model.model.layers.28.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
834 | base_model.model.language_model.model.layers.28.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
835 | base_model.model.language_model.model.layers.29.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
836 | base_model.model.language_model.model.layers.29.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
837 | base_model.model.language_model.model.layers.29.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
838 | base_model.model.language_model.model.layers.29.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
839 | base_model.model.language_model.model.layers.29.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
840 | base_model.model.language_model.model.layers.29.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
841 | base_model.model.language_model.model.layers.29.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
842 | base_model.model.language_model.model.layers.29.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
843 | base_model.model.language_model.model.layers.29.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
844 | base_model.model.language_model.model.layers.29.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
845 | base_model.model.language_model.model.layers.29.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
846 | base_model.model.language_model.model.layers.29.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
847 | base_model.model.language_model.model.layers.29.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
848 | base_model.model.language_model.model.layers.29.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
849 | base_model.model.language_model.model.layers.30.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
850 | base_model.model.language_model.model.layers.30.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
851 | base_model.model.language_model.model.layers.30.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
852 | base_model.model.language_model.model.layers.30.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
853 | base_model.model.language_model.model.layers.30.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
854 | base_model.model.language_model.model.layers.30.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
855 | base_model.model.language_model.model.layers.30.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
856 | base_model.model.language_model.model.layers.30.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
857 | base_model.model.language_model.model.layers.30.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
858 | base_model.model.language_model.model.layers.30.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
859 | base_model.model.language_model.model.layers.30.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
860 | base_model.model.language_model.model.layers.30.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
861 | base_model.model.language_model.model.layers.30.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
862 | base_model.model.language_model.model.layers.30.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
863 | base_model.model.language_model.model.layers.31.self_attn.q_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
864 | base_model.model.language_model.model.layers.31.self_attn.q_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
865 | base_model.model.language_model.model.layers.31.self_attn.k_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
866 | base_model.model.language_model.model.layers.31.self_attn.k_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
867 | base_model.model.language_model.model.layers.31.self_attn.v_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
868 | base_model.model.language_model.model.layers.31.self_attn.v_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
869 | base_model.model.language_model.model.layers.31.self_attn.o_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
870 | base_model.model.language_model.model.layers.31.self_attn.o_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM Attention Q/K/V/O | in_opt=True
871 | base_model.model.language_model.model.layers.31.mlp.gate_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
872 | base_model.model.language_model.model.layers.31.mlp.gate_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
873 | base_model.model.language_model.model.layers.31.mlp.up_proj.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
874 | base_model.model.language_model.model.layers.31.mlp.up_proj.lora_B.default.weight | shape=[11008, 32] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
875 | base_model.model.language_model.model.layers.31.mlp.down_proj.lora_A.default.weight | shape=[32, 11008] | numel=352256 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
876 | base_model.model.language_model.model.layers.31.mlp.down_proj.lora_B.default.weight | shape=[4096, 32] | numel=131072 | dtype=torch.bfloat16 | bucket=LLM MLP Gate/Up/Down | in_opt=True
877 | base_model.model.language_model.lm_head.lora_A.default.weight | shape=[32, 4096] | numel=131072 | dtype=torch.bfloat16 | bucket=LM Head / Action Head | in_opt=True
878 | base_model.model.language_model.lm_head.lora_B.default.weight | shape=[32064, 32] | numel=1026048 | dtype=torch.bfloat16 | bucket=LM Head / Action Head | in_opt=True
```
