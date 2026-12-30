#!/usr/bin/env python3
"""Clean, Parity-Verified LIBERO-Long 10-Task OPD / GRPO / SRPO Training Engine (v3).

Migrates all Phase 0 audit fixes into a standalone training engine (leaving legacy
`libero10_srpo_opd_v2.py` untouched for historical reproducibility):

  1. Exact verified `simplevla_native` pipeline (matches `eval_teacher_alignment.py`
     90.00% n=300 SimpleVLA-RL Teacher):
       - JPEG q=95 roundtrip + PIL LANCZOS 224 + F.grid_sample(sqrt(0.9)).round().clamp(0,255)
       - Prompt: "In: What action should the robot take to {task.lower()}?\\nOut:" + token 29871
       - Keep STOP_INDEX(2) after 56 zero-embedded action slots
       - LIBERO settling: WAIT_STEPS=10, DUMMY=[0,0,0,0,0,0,-1.0], MAX_STEPS=512
       - Exact unnorm (+1e-8) & gripper binarize: np.sign(2*g - 1) * -1.0
     (Also supports `rlinf_native` preset for cross-teacher experiments.)
  2. Version-gated bidirectional 4D attention mask (`transformers < 4.43` uses 1.0/0.0;
     `transformers >= 4.43` uses additive 0.0/min_val) supporting BOTH same-prompt grouped
     batches AND arbitrary mixed-task right-padded multi-instruction batches without
     mask sign inversion.
  3. Unified action space (256 bins, 31744..32000), unified `T_opd` across Student and
     Teacher for both `sampled_rkl` (VLA-OPD Eq. 6-7 & Alg. 1 pure PG with stop_gradient,
     no PPO clip) and `exact_rkl` (full 256-bin analytical Reverse-KL), plus Stage-2
     `grpo` (PPO-clipped) and `srpo` (success GRPO + failure OPD).
  4. Balanced 10-task `G=8` scheduling (`10 tasks x 1 group x G=8 = 80 trajs/round`) with
     configurable `--env-batch-size` splitting for zero-SIGABRT EGL stability.
  5. Strict held-out test guard: refuses any `init_id` in `[40..49]` unless explicit
     `--allow-test-eval` is set.
"""
from __future__ import annotations

import argparse
import csv
import contextlib
import dataclasses

_nullcontext = contextlib.nullcontext
import gc
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

LO, HI = 31744, 32000
VOCAB_SIZE = 32000
ACTION_DIM = 7
NUM_CHUNKS = 8
N_ACT_TOKENS = ACTION_DIM * NUM_CHUNKS
STOP_INDEX = 2

PIPELINE_PRESETS = {
    "simplevla_native": {
        "jpeg_roundtrip": True,
        "preproc": "simplevla_jpeg_crop09",
        "prompt_space": "nospace",
        "keep_stop": True,
        "wait_steps": 10,
        "dummy_gripper": -1.0,
        "max_steps": 512,
    },
    "rlinf_native": {
        "jpeg_roundtrip": False,
        "preproc": "rlinf_nocrop_bicubic",
        "prompt_space": "space",
        "keep_stop": False,
        "wait_steps": 15,
        "dummy_gripper": 0.0,
        "max_steps": 512,
    },
}


@dataclasses.dataclass
class Trajectory:
    task_id: int
    init_id: int
    group_id: int
    instruction: str
    imgs: list[np.ndarray]        # processed uint8 RGB frames ready for tensor normalize/crop
    token_ids: np.ndarray         # [M, 8, 7] int64 in [31744, 31999]
    old_log_probs: np.ndarray     # [M, 8, 7] float32 at T_opd (strictly detached)
    valid_mask: np.ndarray        # [M, 8, 7] bool (True only for executed steps)
    student_ent: np.ndarray       # [M] float32
    reward: float                 # 1.0 success, 0.0 fail
    env_steps: int


def parse_int_list(spec: str) -> list[int]:
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def guard_no_test_inits(init_ids: list[int], label: str, allow_test: bool = False):
    if allow_test:
        return
    bad = [i for i in init_ids if 40 <= int(i) <= 49]
    if bad:
        raise ValueError(f"SAFETY GUARD: {label} contains protected test inits [40..49]: {bad}")


def _import_runtime():
    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TVF
    import transformers
    from PIL import Image
    from peft import LoraConfig, PeftModel, get_peft_model
    from torchvision.transforms import InterpolationMode
    from transformers import AutoTokenizer

    try:
        from openvla.modeling_prismatic import OpenVLAConfig, OpenVLAForActionPrediction
    except ImportError:
        from configuration_prismatic import OpenVLAConfig
        from modeling_prismatic import OpenVLAForActionPrediction

    OpenVLAForActionPrediction._supports_sdpa = True
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    tf_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    return (
        torch, F, TVF, InterpolationMode, Image, LoraConfig, PeftModel,
        get_peft_model, AutoTokenizer, OpenVLAConfig, OpenVLAForActionPrediction, tf_ver,
    )


def decode_env_actions(token_ids: np.ndarray, stats: dict) -> np.ndarray:
    """Exact SimpleVLA-RL / RLinf verified 256-bin decode + gripper binarize."""
    bins = np.linspace(-1.0, 1.0, 256)
    bc = (bins[:-1] + bins[1:]) / 2.0
    disc = np.clip(VOCAB_SIZE - token_ids - 1, 0, len(bc) - 1)
    norm = bc[disc]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    unnorm = np.where(mask, 0.5 * (norm + 1.0) * (high - low + 1e-8) + low, norm)
    env_act = unnorm.copy()
    env_act[..., -1] = np.sign(2.0 * env_act[..., -1] - 1.0) * -1.0
    return env_act


def obs_to_frame(obs: dict, pipeline: str) -> np.ndarray:
    """Convert raw LIBERO obs to the exact frame stored in trajectory buffers.

    - `simplevla_native`: agentview[::-1,::-1] -> JPEG(q=95) roundtrip -> PIL LANCZOS 224x224 uint8.
      (0.9 bilinear crop + round + clamp + dual normalize happens on GPU identically for rollout/teacher/train/eval.)
    - `rlinf_native`: agentview[::-1,::-1] raw 256x256 uint8 (TVF.resize BICUBIC 224 + normalize happens on GPU).
    """
    from PIL import Image

    raw = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    if pipeline == "simplevla_native":
        buf = io.BytesIO()
        Image.fromarray(raw).save(buf, "JPEG", quality=95)
        buf.seek(0)
        return np.asarray(Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS))
    if pipeline == "rlinf_native":
        return raw
    raise ValueError(f"Unknown pipeline: {pipeline}")


def make_libero10_envs(task_id: int, init_ids: list[int], pipeline: str, resolution: int = 256):
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    preset = PIPELINE_PRESETS[pipeline]
    wait_steps = int(preset["wait_steps"])
    dummy = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(preset["dummy_gripper"])]

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(task_id)
    _orig_torch_load = torch.load

    def _compat_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return _orig_torch_load(*a, **kw)

    torch.load = _compat_load
    try:
        inits = suite.get_task_init_states(task_id)
    finally:
        torch.load = _orig_torch_load

    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    envs, obs_list = [], []
    for iid in init_ids:
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(inits[iid % len(inits)])
        for _ in range(wait_steps):
            obs, _, _, _ = env.step(dummy)
        envs.append(env)
        obs_list.append(obs)
    return task.language, envs, obs_list


def _patch_bidirectional_llama(model) -> int:
    n_patched = 0
    for layer in model.language_model.model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.is_causal = False
            n_patched += 1
    assert n_patched == len(model.language_model.model.layers) and n_patched == 32
    return n_patched


def build_bidi_4d_mask(mm_mask_2d, dtype, device, tf_ver: tuple[int, int]):
    """Version-gated bidirectional 4D attention mask.

    - transformers < 4.43 (e.g. 4.40.1): LlamaModel._update_causal_mask converts
      (attention_mask == 0.0) * min_dtype, so 1.0 = attend, 0.0 = mask.
    - transformers >= 4.43 (e.g. 5.22.2, 5.27.1): additive mask, 0.0 = attend, min_val = mask.
    """
    import torch

    B, S = mm_mask_2d.shape
    pad_cols = (mm_mask_2d == 0)[:, None, None, :]
    if tf_ver < (4, 43):
        attn_4d = torch.ones((B, 1, S, S), device=device, dtype=dtype)
        attn_4d = attn_4d.masked_fill(pad_cols, 0.0)
    else:
        min_val = torch.finfo(dtype).min
        attn_4d = torch.zeros((B, 1, S, S), device=device, dtype=dtype)
        attn_4d = attn_4d.masked_fill(pad_cols, min_val)
    return attn_4d


class AlignedOFTWrapper:
    """Parity-verified OpenVLA-OFT wrapper for Student (LoRA) and Teacher (Frozen)."""

    def __init__(
        self,
        model_dir: str,
        pipeline: str,
        is_student: bool,
        device: str = "cuda",
        lora_rank: int = 32,
        lora_alpha: int = 32,
        lora_init_path: Optional[str] = None,
        lora_init_pt: Optional[str] = None,
        lora_fp32: bool = True,
        grad_ckpt: bool = True,
        allow_offload: bool = False,
    ):
        (
            torch, F, TVF, InterpolationMode, _, LoraConfig, PeftModel,
            get_peft_model, AutoTokenizer, OpenVLAConfig, OpenVLAForActionPrediction, tf_ver,
        ) = _import_runtime()
        self.torch = torch
        self.F = F
        self.TVF = TVF
        self.InterpolationMode = InterpolationMode
        self.tf_ver = tf_ver
        self.pipeline = pipeline
        self.preset = PIPELINE_PRESETS[pipeline]
        self.keep_stop = bool(self.preset["keep_stop"])
        self.prompt_space = str(self.preset["prompt_space"])
        self.model_dir = str(model_dir)
        self.is_student = is_student
        self.allow_offload = allow_offload
        self.device = torch.device(device)

        t0 = time.monotonic()
        root = Path(model_dir)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        cfg = OpenVLAConfig.from_pretrained(root)
        ds_path = root / "dataset_statistics.json"
        if ds_path.is_file():
            cfg.norm_stats.update(json.loads(ds_path.read_text()))
        cfg._attn_implementation = "sdpa"

        base_model, info = OpenVLAForActionPrediction.from_pretrained(
            root,
            config=cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
            low_cpu_mem_usage=False,
        )
        bad_unexp = [k for k in info["unexpected_keys"] if not k.startswith("value_head.")]
        assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"] and not bad_unexp, (
            f"Unexpected load info for {model_dir}: {info}"
        )
        _patch_bidirectional_llama(base_model)

        unnorm_key = "libero_10_no_noops" if "libero_10_no_noops" in base_model.norm_stats else "libero_10"
        self.unnorm_key = unnorm_key
        self.stats = base_model.get_action_stats(unnorm_key)
        self.tokenizer = AutoTokenizer.from_pretrained(root)
        pre = json.loads((root / "preprocessor_config.json").read_text())
        self.norm_params = pre["tvf_normalize_params"]
        self.resize_params = pre["tvf_resize_params"]
        self.crop_params = pre["tvf_crop_params"]

        if is_student:
            if lora_init_path:
                self.model = PeftModel.from_pretrained(base_model, lora_init_path, is_trainable=True)
            else:
                lora_cfg = LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=0.0,
                    target_modules="all-linear",
                    init_lora_weights="gaussian",
                )
                self.model = get_peft_model(base_model, lora_cfg)
            self.base = self.model.base_model.model
            _patch_bidirectional_llama(self.base)
            self.lora_fp32 = bool(lora_fp32)
            if self.lora_fp32:
                for p in self.model.parameters():
                    if p.requires_grad:
                        p.data = p.data.float()
                    else:
                        assert p.dtype == torch.bfloat16, f"Expected frozen base BF16, got {p.dtype}"
            if lora_init_pt:
                sd = torch.load(lora_init_pt, map_location="cpu", weights_only=True)
                loaded = 0
                named_p = dict(self.model.named_parameters())
                for k, v in sd.items():
                    assert k in named_p and named_p[k].requires_grad, f"Bad lora_init_pt key: {k}"
                    named_p[k].data.copy_(v.to(dtype=named_p[k].dtype))
                    loaded += 1
                assert loaded == sum(1 for p in self.model.parameters() if p.requires_grad), (
                    f"Partial lora_init_pt load: {loaded}"
                )
            self.n_lora_modules = sum(1 for _, m in self.model.named_modules() if hasattr(m, "lora_A"))
            self.n_trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            if self.lora_fp32:
                bad_dtypes = [n for n, p in self.model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
                assert not bad_dtypes, f"Non-FP32 trainable params: {bad_dtypes[:5]}"
                # Also verify PEFT keeps adapter weights in FP32 while autocast handles compute
            if grad_ckpt:
                lm_m = self.base.language_model.model
                bad_drop = [
                    (n, type(m).__name__, getattr(m, "p", None))
                    for n, m in lm_m.named_modules()
                    if isinstance(m, (torch.nn.Dropout, torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
                    and getattr(m, "p", 1.0) != 0.0
                ]
                assert not bad_drop and getattr(lm_m.config, "attention_dropout", 0.0) == 0.0, (
                    f"Unexpected dropout/BN in LlamaModel: {bad_drop}"
                )
                lm_m.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                self.base.language_model.config.use_cache = False
            self.grad_ckpt = bool(grad_ckpt)
            self.model.eval()
        else:
            self.model = base_model
            self.base = base_model
            self.model.eval().requires_grad_(False)
            self.grad_ckpt = False
            self.n_lora_modules = 0
            self.n_trainable_params = 0

        self.norm_mean_cpu = torch.tensor([d["mean"] for d in self.norm_params], dtype=torch.float32).view(1, 2, 3, 1, 1)
        self.norm_std_cpu = torch.tensor([d["std"] for d in self.norm_params], dtype=torch.float32).view(1, 2, 3, 1, 1)
        lin = torch.linspace(-(0.9 ** 0.5), 0.9 ** 0.5, 224)
        self.grid_cpu = torch.stack(torch.meshgrid(lin, lin, indexing="xy"), -1)[None]
        self._on_gpu = False
        self.norm_mean = self.norm_std = self.grid = None
        self.prompt_cache: dict[str, object] = {}

        role = "Student(LoRA)" if is_student else "Teacher(Frozen)"
        print(
            f"[{role}] loaded {root.name} ({pipeline}, tf={tf_ver}, offload={allow_offload}, "
            f"lora_fp32={getattr(self, 'lora_fp32', False)}) "
            f"in {time.monotonic() - t0:.1f}s (lora={self.n_lora_modules}, trainable={self.n_trainable_params:,})",
            flush=True,
        )

    def to_gpu(self):
        if not self._on_gpu:
            self.model.to(self.device)
            self.norm_mean = self.norm_mean_cpu.to(self.device)
            self.norm_std = self.norm_std_cpu.to(self.device)
            self.grid = self.grid_cpu.to(self.device)
            self._on_gpu = True

    def to_cpu(self):
        if not self.allow_offload:
            return
        if self._on_gpu:
            self.model.to("cpu")
            self.norm_mean = self.norm_std = self.grid = None
            self._on_gpu = False
            gc.collect()
            self.torch.cuda.empty_cache()

    def encode_prompt_cpu(self, instruction: str):
        if instruction not in self.prompt_cache:
            suffix = "\nOut: " if self.prompt_space == "space" else "\nOut:"
            text = f"In: What action should the robot take to {instruction.lower()}?{suffix}"
            ids = self.tokenizer(text, return_tensors="pt").input_ids.to(dtype=self.torch.long)
            assert int(ids[0, 0].item()) == 1, f"Missing BOS: {ids[0, :4]}"
            if int(ids[0, -1].item()) != 29871:
                ids = self.torch.cat([ids, ids.new_tensor([[29871]])], dim=1)
            self.prompt_cache[instruction] = ids
        return self.prompt_cache[instruction]

    def preprocess_frames(self, frames_u8: list[np.ndarray]):
        """Exact parity with `eval_teacher_alignment.py::ConfigurableOFTPolicy.preprocess_batch`."""
        torch = self.torch
        B = len(frames_u8)
        if self.pipeline == "simplevla_native":
            x = torch.as_tensor(np.stack(frames_u8), device=self.device).float().permute(0, 3, 1, 2)
            crop = self.F.grid_sample(x, self.grid.expand(B, -1, -1, -1), align_corners=True).round().clamp(0, 255) / 255.0
            return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()
        if self.pipeline == "rlinf_native":
            arr = np.stack([np.ascontiguousarray(r) for r in frames_u8], axis=0)
            img = torch.as_tensor(arr, device=self.device).permute(0, 3, 1, 2)  # [B,3,256,256] uint8
            imgs_t = []
            for idx in range(2):
                rp = self.resize_params[idx]
                interp = self.InterpolationMode.BICUBIC if rp["interpolation"] == 3 else self.InterpolationMode.BILINEAR
                x = self.TVF.resize(img, size=rp["size"], interpolation=interp, antialias=rp.get("antialias", True))
                x = self.TVF.center_crop(x, output_size=self.crop_params[idx]["output_size"])
                x = x.float() / 255.0
                x = self.TVF.normalize(x, mean=self.norm_params[idx]["mean"], std=self.norm_params[idx]["std"])
                imgs_t.append(x)
            return torch.cat(imgs_t, dim=1).bfloat16()
        raise ValueError(self.pipeline)

    def forward_chunk_logits(self, frames_u8: list[np.ndarray], prompt_ids_cpu, fixed_batch_size: int = 0):
        """Same-instruction batched forward (zero padding waste; exact parity with eval)."""
        assert self._on_gpu
        torch = self.torch
        orig_B = len(frames_u8)
        if fixed_batch_size > 0:
            if orig_B > fixed_batch_size:
                return torch.cat(
                    [self.forward_chunk_logits(frames_u8[s : s + fixed_batch_size], prompt_ids_cpu, fixed_batch_size)
                     for s in range(0, orig_B, fixed_batch_size)],
                    dim=0,
                )
            if orig_B < fixed_batch_size:
                frames_u8 = list(frames_u8) + [frames_u8[-1]] * (fixed_batch_size - orig_B)

        B = len(frames_u8)
        pix = self.preprocess_frames(frames_u8)
        p_ids = prompt_ids_cpu.to(self.device).expand(B, -1)
        n_prompt_tokens = p_ids.shape[1] - 1

        ph = torch.ones((B, N_ACT_TOKENS), device=self.device, dtype=p_ids.dtype)
        if self.keep_stop:
            stop = torch.full((B, 1), STOP_INDEX, device=self.device, dtype=p_ids.dtype)
            full_ids = torch.cat([p_ids, ph, stop], dim=1)
        else:
            full_ids = torch.cat([p_ids, ph], dim=1)

        lm = self.base.language_model
        text_emb = lm.model.embed_tokens(full_ids)
        act_mask = torch.zeros_like(full_ids, dtype=torch.bool)
        if self.keep_stop:
            act_mask[:, -(N_ACT_TOKENS + 1) : -1] = True
        else:
            act_mask[:, -N_ACT_TOKENS:] = True
        text_emb = text_emb * (~act_mask.unsqueeze(-1))

        use_ac = bool(getattr(self, "lora_fp32", False) and self.device.type == "cuda")
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_ac else _nullcontext()
        with ctx:
            vision_emb = self.base.projector(self.base.vision_backbone(pix))
            n_patches = vision_emb.shape[1]
            # Keep mm_emb BF16 so SDPA matches BF16 base weights cleanly
            mm_emb = torch.cat([text_emb[:, :1].to(vision_emb.dtype), vision_emb, text_emb[:, 1:].to(vision_emb.dtype)], dim=1)
            if torch.is_grad_enabled() and not mm_emb.requires_grad:
                mm_emb.requires_grad_(True)

            S = mm_emb.shape[1]
            mm_mask_2d = torch.ones((B, S), device=self.device, dtype=torch.long)
            pos_ids = (mm_mask_2d.cumsum(dim=1) - 1).clamp_min(0)
            attn_4d = build_bidi_4d_mask(mm_mask_2d, mm_emb.dtype, self.device, self.tf_ver)

            out = lm.model(
                inputs_embeds=mm_emb,
                attention_mask=attn_4d,
                position_ids=pos_ids,
                use_cache=False,
                return_dict=True,
            )
            start = n_patches + n_prompt_tokens
            act_hidden = out.last_hidden_state[:, start : start + N_ACT_TOKENS, :]
            act_logits = lm.lm_head(act_hidden).float()[:, :, LO:HI]
        return act_logits.view(B, NUM_CHUNKS, ACTION_DIM, 256)[:orig_B]

    def forward_chunk_logits_mixed(self, frames_u8: list[np.ndarray], instructions: list[str]):
        """True multi-task mixed-instruction padded forward (for mixed batches & parity tests).

        Right-pads variable-length prompts with explicit version-gated 4D attention mask
        so valid tokens NEVER attend to padded columns on either transformers 4.40.x or 5.x.
        """
        assert self._on_gpu and len(frames_u8) == len(instructions)
        torch = self.torch
        B = len(frames_u8)
        pix = self.preprocess_frames(frames_u8)
        use_ac = bool(getattr(self, "lora_fp32", False) and self.device.type == "cuda")
        with (torch.autocast("cuda", dtype=torch.bfloat16) if use_ac else _nullcontext()):
            vision_emb = self.base.projector(self.base.vision_backbone(pix))
            n_patches = vision_emb.shape[1]
            D = vision_emb.shape[-1]

            lm = self.base.language_model
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

            seqs_ids = []
            starts = []
            lengths = []
            for inst in instructions:
                p_ids = self.encode_prompt_cpu(inst).to(self.device)[0]  # [L_p]
                n_prompt_rest = int(p_ids.shape[0]) - 1
                ph = torch.ones((N_ACT_TOKENS,), device=self.device, dtype=p_ids.dtype)
                if self.keep_stop:
                    full = torch.cat([p_ids, ph, p_ids.new_tensor([STOP_INDEX])], dim=0)
                else:
                    full = torch.cat([p_ids, ph], dim=0)
                seqs_ids.append(full)
                starts.append(n_patches + n_prompt_rest)
                lengths.append(int(full.shape[0]) + n_patches)

            max_text_len = max(int(s.shape[0]) for s in seqs_ids)
            S_max = max_text_len + n_patches
            mm_emb = torch.zeros((B, S_max, D), device=self.device, dtype=vision_emb.dtype)
            mm_mask_2d = torch.zeros((B, S_max), device=self.device, dtype=torch.long)

            for i, full in enumerate(seqs_ids):
                t_emb = lm.model.embed_tokens(full.unsqueeze(0))[0]  # [L_t, D]
                act_m = torch.zeros_like(full, dtype=torch.bool)
                if self.keep_stop:
                    act_m[-(N_ACT_TOKENS + 1) : -1] = True
                else:
                    act_m[-N_ACT_TOKENS:] = True
                t_emb = t_emb * (~act_m.unsqueeze(-1))
                seq_i = torch.cat([t_emb[:1], vision_emb[i], t_emb[1:]], dim=0)  # [L_i, D]
                L_i = seq_i.shape[0]
                mm_emb[i, :L_i] = seq_i
                mm_mask_2d[i, :L_i] = 1

            if torch.is_grad_enabled() and not mm_emb.requires_grad:
                mm_emb.requires_grad_(True)

            pos_ids = (mm_mask_2d.cumsum(dim=1) - 1).clamp_min(0)
            attn_4d = build_bidi_4d_mask(mm_mask_2d, mm_emb.dtype, self.device, self.tf_ver)
            out = lm.model(
                inputs_embeds=mm_emb,
                attention_mask=attn_4d,
                position_ids=pos_ids,
                use_cache=False,
                return_dict=True,
            )
            act_hidden = torch.stack(
                [out.last_hidden_state[i, starts[i] : starts[i] + N_ACT_TOKENS, :] for i in range(B)],
                dim=0,
            )
            act_logits = lm.lm_head(act_hidden).float()[:, :, LO:HI]
        return act_logits.view(B, NUM_CHUNKS, ACTION_DIM, 256)

    def sample_chunk_batch(
        self,
        frames_u8: list[np.ndarray],
        prompt_ids_cpu,
        sample_temp: float,
        opd_temp: float,
        rng: Optional[np.random.Generator] = None,
        sub_batch: int = 0,
    ):
        """Sample actions at `sample_temp`, and record behavior `old_log_probs` at `opd_temp`."""
        torch = self.torch
        with torch.no_grad():
            logits = self.forward_chunk_logits(frames_u8, prompt_ids_cpu, fixed_batch_size=sub_batch)
            B = logits.shape[0]
            t_samp = float(sample_temp)
            t_opd = max(float(opd_temp), 1e-6)

            if t_samp == 0.0:
                idx = logits.argmax(dim=-1)
            else:
                probs_s = (logits / t_samp).softmax(dim=-1).reshape(-1, 256)
                if rng is not None:
                    u = torch.as_tensor(rng.random(probs_s.shape[0]), device=self.device, dtype=torch.float32)[:, None]
                    idx = (probs_s.cumsum(-1) < u).sum(-1).clamp_max(255).view(B, NUM_CHUNKS, ACTION_DIM)
                else:
                    idx = torch.multinomial(probs_s, num_samples=1).squeeze(-1).view(B, NUM_CHUNKS, ACTION_DIM)

            lp_opd_all = (logits / t_opd).log_softmax(dim=-1)
            taken_lp = lp_opd_all.gather(-1, idx[..., None]).squeeze(-1)
            ent = -(lp_opd_all.exp() * lp_opd_all).sum(dim=-1).mean(dim=(1, 2))

            toks = (idx + LO).cpu().numpy().astype(np.int64)
            env_act = decode_env_actions(toks.reshape(-1, ACTION_DIM), self.stats).reshape(B, NUM_CHUNKS, ACTION_DIM)
            return (
                env_act,
                toks,
                taken_lp.cpu().numpy().astype(np.float32),
                ent.cpu().numpy().astype(np.float32),
            )

    def score_chunks_full(
        self,
        frames_u8: list[np.ndarray],
        prompt_ids_cpu,
        token_ids: np.ndarray,
        opd_temp: float,
        batch_size: int = 16,
        return_logprobs_all: bool = False,
    ):
        torch = self.torch
        N = len(frames_u8)
        out_lp = np.empty((N, NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
        out_ent = np.empty((N,), dtype=np.float32)
        out_all = np.empty((N, NUM_CHUNKS, ACTION_DIM, 256), dtype=np.float16) if return_logprobs_all else None
        t_val = max(float(opd_temp), 1e-6)
        with torch.no_grad():
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                logits = self.forward_chunk_logits(frames_u8[s:e], prompt_ids_cpu, fixed_batch_size=batch_size)
                lp_all = (logits / t_val).log_softmax(dim=-1)
                idx = torch.as_tensor(token_ids[s:e] - LO, device=self.device, dtype=torch.long)[..., None]
                out_lp[s:e] = lp_all.gather(-1, idx).squeeze(-1).cpu().numpy()
                out_ent[s:e] = (-(lp_all.exp() * lp_all).sum(dim=-1).mean(dim=(1, 2))).cpu().numpy()
                if return_logprobs_all:
                    out_all[s:e] = lp_all.half().cpu().numpy()
        return out_lp, out_ent, out_all


def rollout_group(
    student: AlignedOFTWrapper,
    task_id: int,
    init_id: int,
    group_id: int,
    group_size: int,
    sample_temp: float,
    opd_temp: float,
    rng: np.random.Generator,
    env_batch_size: int = 4,
    rollout_sub_batch: int = 4,
    max_steps: int = 512,
) -> list[Trajectory]:
    """Collect `group_size` trajectories on `(task_id, init_id)` split into `env_batch_size` EGL chunks."""
    trajs_out: list[Trajectory] = []
    remaining = group_size
    while remaining > 0:
        cur_n = min(remaining, max(1, env_batch_size))
        instruction, envs, obs_list = make_libero10_envs(task_id, [init_id] * cur_n, pipeline=student.pipeline)
        prompt_ids_cpu = student.encode_prompt_cpu(instruction)

        imgs_acc = [[] for _ in range(cur_n)]
        toks_acc = [[] for _ in range(cur_n)]
        lps_acc = [[] for _ in range(cur_n)]
        vm_acc = [[] for _ in range(cur_n)]
        ents_acc = [[] for _ in range(cur_n)]
        done = [False] * cur_n
        succ = [False] * cur_n
        steps = [0] * cur_n

        try:
            while any(not d for d in done):
                active = [i for i, d in enumerate(done) if not d]
                batch_frames = [obs_to_frame(obs_list[i], student.pipeline) for i in active]
                env_acts, toks, lps, ents = student.sample_chunk_batch(
                    batch_frames,
                    prompt_ids_cpu,
                    sample_temp=sample_temp,
                    opd_temp=opd_temp,
                    rng=rng,
                    sub_batch=rollout_sub_batch,
                )
                for bi, i in enumerate(active):
                    act_seq = env_acts[bi]
                    executed_k = 0
                    for k in range(NUM_CHUNKS):
                        if done[i] or steps[i] >= max_steps:
                            done[i] = True
                            break
                        obs_list[i], _, env_done, _ = envs[i].step(act_seq[k].tolist())
                        steps[i] += 1
                        executed_k += 1
                        if envs[i].check_success():
                            succ[i] = True
                            done[i] = True
                            break
                        elif env_done or steps[i] >= max_steps:
                            done[i] = True
                            break
                    if steps[i] >= max_steps:
                        done[i] = True

                    vm = np.zeros((NUM_CHUNKS, ACTION_DIM), dtype=bool)
                    vm[:executed_k, :] = True
                    imgs_acc[i].append(batch_frames[bi])
                    toks_acc[i].append(toks[bi])
                    lps_acc[i].append(lps[bi])
                    vm_acc[i].append(vm)
                    ents_acc[i].append(float(ents[bi]))
        finally:
            for env in envs:
                try:
                    env.close()
                except Exception:
                    pass
            gc.collect()

        for i in range(cur_n):
            trajs_out.append(
                Trajectory(
                    task_id=task_id,
                    init_id=init_id,
                    group_id=group_id,
                    instruction=instruction,
                    imgs=imgs_acc[i],
                    token_ids=np.stack(toks_acc[i], axis=0),
                    old_log_probs=np.stack(lps_acc[i], axis=0),
                    valid_mask=np.stack(vm_acc[i], axis=0),
                    student_ent=np.asarray(ents_acc[i], dtype=np.float32),
                    reward=1.0 if succ[i] else 0.0,
                    env_steps=steps[i],
                )
            )
        remaining -= cur_n
    return trajs_out


def eval_student(
    student: AlignedOFTWrapper,
    tasks: list[int],
    eval_inits: list[int],
    temp: float,
    opd_temp: float,
    eval_batch_size: int = 1,
    seed: int = 0,
    fixed_sub_batch: int = 0,
    max_steps: int = 512,
) -> dict:
    student.model.eval()
    student.to_gpu()
    rng = np.random.default_rng(seed)
    per_task = {}
    total_ok = total_n = 0
    t0 = time.monotonic()

    for tid in tasks:
        ok_t = 0
        steps_t = []
        per_init_ok = {}
        per_init_steps = {}
        for s in range(0, len(eval_inits), max(1, eval_batch_size)):
            sub = eval_inits[s : s + max(1, eval_batch_size)]
            instruction, envs, obs_list = make_libero10_envs(tid, sub, pipeline=student.pipeline)
            prompt_ids_cpu = student.encode_prompt_cpu(instruction)
            n = len(sub)
            done = [False] * n
            succ = [False] * n
            st = [0] * n
            try:
                while any(not d for d in done):
                    active = [i for i, d in enumerate(done) if not d]
                    frames = [obs_to_frame(obs_list[i], student.pipeline) for i in active]
                    env_acts, _, _, _ = student.sample_chunk_batch(
                        frames, prompt_ids_cpu, sample_temp=temp, opd_temp=opd_temp,
                        rng=rng, sub_batch=fixed_sub_batch,
                    )
                    for bi, i in enumerate(active):
                        for k in range(NUM_CHUNKS):
                            if done[i] or st[i] >= max_steps:
                                done[i] = True
                                break
                            obs_list[i], _, env_done, _ = envs[i].step(env_acts[bi, k].tolist())
                            st[i] += 1
                            if envs[i].check_success():
                                succ[i] = True
                                done[i] = True
                                break
                            elif env_done or st[i] >= max_steps:
                                done[i] = True
                                break
                        if st[i] >= max_steps:
                            done[i] = True
            finally:
                for env in envs:
                    try:
                        env.close()
                    except Exception:
                        pass
                gc.collect()
            for loc_i, iid in enumerate(sub):
                per_init_ok[int(iid)] = int(succ[loc_i])
                per_init_steps[int(iid)] = int(st[loc_i])
            ok_t += sum(succ)
            steps_t.extend(st)
        per_task[tid] = {
            "ok": ok_t,
            "n": len(eval_inits),
            "sr": ok_t / max(len(eval_inits), 1),
            "mean_steps": float(np.mean(steps_t)),
            "per_init": per_init_ok,
            "per_init_steps": per_init_steps,
        }
        total_ok += ok_t
        total_n += len(eval_inits)

    return {
        "ok": total_ok,
        "n": total_n,
        "sr": total_ok / max(total_n, 1),
        "per_task": per_task,
        "wall_sec": time.monotonic() - t0,
    }


def build_balanced_schedule(
    tasks: list[int],
    train_inits: list[int],
    rounds: int,
    groups_per_round: int,
    seed: int,
) -> list[list[tuple[int, int]]]:
    """Guarantees EVERY round has exact `groups_per_round // len(tasks)` groups per task."""
    n_tasks = len(tasks)
    assert groups_per_round % n_tasks == 0, (
        f"groups_per_round ({groups_per_round}) must be divisible by len(tasks) ({n_tasks})"
    )
    per_task_g = groups_per_round // n_tasks
    rng = np.random.default_rng(seed + 999)
    # Epoch-by-epoch permutation across tasks so schedule prefixes are invariant to total rounds
    # (e.g., build_balanced_schedule(..., 50)[:30] == build_balanced_schedule(..., 30)).
    per_task_streams: dict[int, list[int]] = {tid: [] for tid in tasks}
    need = rounds * per_task_g
    while len(per_task_streams[tasks[0]]) < need:
        for tid in tasks:
            perm = rng.permutation(len(train_inits))
            per_task_streams[tid].extend([train_inits[int(k)] for k in perm])
    for tid in tasks:
        per_task_streams[tid] = per_task_streams[tid][:need]

    schedule = []
    for r in range(rounds):
        pairs = []
        for tid in tasks:
            for j in range(per_task_g):
                pairs.append((tid, per_task_streams[tid][r * per_task_g + j]))
        schedule.append(pairs)
    return schedule


def build_training_batch(
    trajs: list[Trajectory],
    mode: str,
    opd_loss: str,
    teacher: Optional[AlignedOFTWrapper],
    opd_temp: float,
    opd_clip: float,
    teacher_batch_size: int = 16,
    teacher_ent_gate: float = 0.0,
    random_gate: bool = False,
    gate_rng: Optional[np.random.Generator] = None,
) -> tuple[list[dict], dict]:
    # 1. Group-level GRPO advantages (always computed on full group before any routing)
    by_group: dict[int, list[int]] = {}
    for idx, tr in enumerate(trajs):
        by_group.setdefault(tr.group_id, []).append(idx)

    grpo_adv = np.zeros(len(trajs), dtype=np.float32)
    n_all_succ = n_mixed = n_all_fail = 0
    for gid, idxs in by_group.items():
        rews = np.array([trajs[i].reward for i in idxs], dtype=np.float32)
        mu, sd = float(rews.mean()), float(rews.std())
        if mu >= 1.0 - 1e-6:
            n_all_succ += 1
        elif mu <= 1e-6:
            n_all_fail += 1
        else:
            n_mixed += 1
        for i in idxs:
            grpo_adv[i] = ((trajs[i].reward - mu) / (sd + 1e-6)) if sd > 1e-6 else 0.0

    # 2. Query mask: full_opd queries 100%, srpo queries failed trajectories, grpo queries 0%
    query_masks = []
    for tr in trajs:
        M = len(tr.imgs)
        if mode == "full_opd":
            query_masks.append(np.ones(M, dtype=bool))
        elif mode == "srpo":
            query_masks.append(np.ones(M, dtype=bool) if tr.reward < 0.5 else np.zeros(M, dtype=bool))
        elif mode == "grpo":
            query_masks.append(np.zeros(M, dtype=bool))
        else:
            raise ValueError(mode)

    total_chunks = sum(len(tr.imgs) for tr in trajs)
    n_query_chunks = int(sum(int(m.sum()) for m in query_masks))
    need_full_dist = (opd_loss == "exact_rkl")

    # 3. Teacher scoring ONLY on queried chunks
    opd_adv_list: list[Optional[np.ndarray]] = [None] * len(trajs)
    tea_lp_all_map: dict[tuple[int, int], np.ndarray] = {}
    tea_ent_chunk_map: dict[tuple[int, int], float] = {}
    chunk_rkl_est_map: dict[tuple[int, int], float] = {}
    teacher_gpu_sec = 0.0
    raw_opd_vals, teacher_ents = [], []

    if n_query_chunks > 0:
        assert teacher is not None
        teacher.to_gpu()
        t0 = time.monotonic()
        by_inst: dict[str, list[tuple[int, int]]] = {}
        for ti, (tr, qm) in enumerate(zip(trajs, query_masks)):
            if qm.any():
                opd_adv_list[ti] = np.zeros((len(tr.imgs), NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
            for m in np.flatnonzero(qm):
                by_inst.setdefault(tr.instruction, []).append((ti, int(m)))

        for inst, pairs in by_inst.items():
            p_cpu = teacher.encode_prompt_cpu(inst)
            q_imgs = [trajs[ti].imgs[m] for ti, m in pairs]
            q_toks = np.stack([trajs[ti].token_ids[m] for ti, m in pairs], axis=0)
            t_lps, t_ents, t_all = teacher.score_chunks_full(
                q_imgs, p_cpu, q_toks, opd_temp=opd_temp,
                batch_size=teacher_batch_size, return_logprobs_all=need_full_dist,
            )
            teacher_ents.append(t_ents)
            for k_idx, (ti, m) in enumerate(pairs):
                raw_diff = t_lps[k_idx] - trajs[ti].old_log_probs[m]
                vm = trajs[ti].valid_mask[m]
                if vm.any():
                    raw_opd_vals.append(raw_diff[vm])
                opd_adv_list[ti][m] = (
                    np.clip(raw_diff, -opd_clip, opd_clip).astype(np.float32)
                    if opd_clip > 0.0
                    else raw_diff.astype(np.float32)
                )
                tea_ent_chunk_map[(ti, m)] = float(t_ents[k_idx])
                if need_full_dist:
                    tea_lp_all_map[(ti, m)] = t_all[k_idx]
                    # Also exact chunk RKL estimate using student old logits? Wait: use sampled -raw_diff fallback here
                chunk_rkl_est_map[(ti, m)] = float((-raw_diff[vm]).mean()) if vm.any() else 0.0

        teacher_gpu_sec = time.monotonic() - t0
        teacher.to_cpu()

    # 4. Assemble active chunk samples (+ exact teacher-entropy gating or budget-matched random gating)
    if random_gate:
        assert teacher_ent_gate > 0.0 and mode == "full_opd", "random_gate requires --mode full_opd and --teacher-ent-gate > 0"
        assert gate_rng is not None, "random_gate requires an independent gate_rng"

    eligible_pairs: list[tuple[int, int]] = []
    candidate_pairs: list[tuple[int, int]] = []
    for ti, tr in enumerate(trajs):
        qm = query_masks[ti]
        for m in range(len(tr.imgs)):
            if not qm[m]:
                continue
            t_ent_c = tea_ent_chunk_map.get((ti, m), None)
            if t_ent_c is None:
                continue
            if tr.valid_mask[m].any():
                candidate_pairs.append((ti, m))
                if teacher_ent_gate > 0.0 and t_ent_c < teacher_ent_gate:
                    eligible_pairs.append((ti, m))

    gate_k_target = len(eligible_pairs) if (teacher_ent_gate > 0.0 and mode == "full_opd") else len(candidate_pairs)
    random_selected_set: Optional[set[tuple[int, int]]] = None
    if random_gate and mode == "full_opd":
        if gate_k_target <= 0:
            random_selected_set = set()
        elif gate_k_target >= len(candidate_pairs):
            random_selected_set = set(candidate_pairs)
        else:
            pick_idx = gate_rng.choice(len(candidate_pairs), size=gate_k_target, replace=False)
            random_selected_set = {candidate_pairs[int(k)] for k in pick_idx}

    samples = []
    n_grpo_chunks = n_opd_chunks = 0
    selected_valid_toks = 0
    sel_ht_counts = {"lt1": 0, "1to2": 0, "ge2": 0}
    sel_t_ents: list[float] = []
    sel_s_ents: list[float] = []
    sel_per_task_raw: dict[int, dict[str, int]] = {}
    ht_buckets: dict[str, dict[str, list[float]]] = {
        k: {"s_ent": [], "t_ent": [], "rkl_est": [], "toks": []}
        for k in ("lt1", "1to2", "ge2")
    }
    for ti, tr in enumerate(trajs):
        qm = query_masks[ti]
        g_adv = float(grpo_adv[ti])
        td = sel_per_task_raw.setdefault(int(tr.task_id), {"sel": 0, "tot": 0, "sel_toks": 0, "tot_toks": 0})
        for m in range(len(tr.imgs)):
            n_tok_m = int(tr.valid_mask[m].sum())
            td["tot"] += 1
            td["tot_toks"] += n_tok_m
            t_ent_c = tea_ent_chunk_map.get((ti, m), None)
            bkey = None
            if t_ent_c is not None:
                bkey = "lt1" if t_ent_c < 1.0 else ("1to2" if t_ent_c < 2.0 else "ge2")
                ht_buckets[bkey]["s_ent"].append(float(tr.student_ent[m].mean()))
                ht_buckets[bkey]["t_ent"].append(float(t_ent_c))
                ht_buckets[bkey]["rkl_est"].append(float(chunk_rkl_est_map.get((ti, m), 0.0)))
                ht_buckets[bkey]["toks"].append(float(n_tok_m))
            gate_ok = True
            if teacher_ent_gate > 0.0 and mode == "full_opd":
                if random_gate:
                    gate_ok = ((ti, m) in random_selected_set)
                else:
                    gate_ok = (t_ent_c is not None) and (t_ent_c < teacher_ent_gate)
            if mode == "full_opd":
                use_g, use_o = False, bool(qm[m]) and gate_ok
            elif mode == "grpo":
                use_g, use_o = abs(g_adv) > 1e-8, False
            elif mode == "srpo":
                if tr.reward >= 0.5:
                    use_g, use_o = abs(g_adv) > 1e-8, False
                else:
                    use_g, use_o = False, bool(qm[m]) and gate_ok
            else:
                raise ValueError(mode)
            if not (use_g or use_o):
                continue
            if use_g:
                n_grpo_chunks += 1
            if use_o:
                n_opd_chunks += 1
            selected_valid_toks += n_tok_m
            td["sel"] += 1
            td["sel_toks"] += n_tok_m
            if bkey is not None:
                sel_ht_counts[bkey] += 1
                sel_t_ents.append(float(t_ent_c))
            sel_s_ents.append(float(tr.student_ent[m].mean()))
            samples.append({
                "img": tr.imgs[m],
                "instruction": tr.instruction,
                "token_ids": tr.token_ids[m],
                "old_log_probs": tr.old_log_probs[m],
                "valid_mask": tr.valid_mask[m],
                "n_valid_toks": float(n_tok_m),
                "adv_grpo": np.full((NUM_CHUNKS, ACTION_DIM), g_adv, dtype=np.float32) if use_g else None,
                "adv_opd": opd_adv_list[ti][m] if (use_o and opd_loss == "sampled_rkl") else None,
                "tea_lp_all": tea_lp_all_map.get((ti, m), None),
                "has_grpo": bool(use_g),
                "has_opd": bool(use_o),
                "reward": tr.reward,
            })

    total_valid_toks = int(sum(int(tr.valid_mask.sum()) for tr in trajs))
    per_task_roll = {}
    for tr in trajs:
        d = per_task_roll.setdefault(str(tr.task_id), {"ok": 0, "n": 0, "steps": 0})
        d["ok"] += int(tr.reward >= 0.5)
        d["n"] += 1
        d["steps"] += int(tr.env_steps)

    if raw_opd_vals:
        raw_cat = np.concatenate(raw_opd_vals)
        opd_stats = {
            "opd_raw_mean": float(raw_cat.mean()),
            "opd_reverse_kl_est": float((-raw_cat).mean()),
            "opd_raw_std": float(raw_cat.std()),
            "teacher_ent_mean": float(np.concatenate(teacher_ents).mean()),
        }
    else:
        opd_stats = {
            "opd_raw_mean": 0.0, "opd_reverse_kl_est": 0.0, "opd_raw_std": 0.0, "teacher_ent_mean": 0.0,
        }

    stats = {
        "n_trajs": len(trajs),
        "n_succ": int(sum(tr.reward >= 0.5 for tr in trajs)),
        "n_fail": int(sum(tr.reward < 0.5 for tr in trajs)),
        "rollout_sr": float(np.mean([tr.reward for tr in trajs])) if trajs else 0.0,
        "env_steps": int(sum(tr.env_steps for tr in trajs)),
        "max_traj_env_steps": int(max(tr.env_steps for tr in trajs)) if trajs else 0,
        "total_chunks": total_chunks,
        "total_valid_toks": total_valid_toks,
        "n_all_succ_groups": n_all_succ,
        "n_mixed_groups": n_mixed,
        "n_all_fail_groups": n_all_fail,
        "teacher_query_chunks": n_query_chunks,
        "teacher_saving_pct": 100.0 * (1.0 - n_query_chunks / max(total_chunks, 1)),
        "teacher_gpu_sec": teacher_gpu_sec,
        "n_active_chunks": len(samples),
        "n_grpo_chunks": n_grpo_chunks,
        "n_opd_chunks": n_opd_chunks,
        "student_ent_mean": float(np.mean([tr.student_ent.mean() for tr in trajs])) if trajs else 0.0,
        "teacher_ent_gate": float(teacher_ent_gate),
        "random_gate": bool(random_gate),
        "gate_k_target": int(gate_k_target),
        "gate_k_selected": int(len(samples)),
        "selected_valid_toks": int(selected_valid_toks),
        "selected_chunk_pct": round(100.0 * len(samples) / max(total_chunks, 1), 2),
        "selected_tok_pct": round(100.0 * selected_valid_toks / max(total_valid_toks, 1), 2),
        "selected_ht_group_counts": sel_ht_counts,
        "selected_t_ent_mean": round(float(np.mean(sel_t_ents)), 4) if sel_t_ents else None,
        "selected_s_ent_mean": round(float(np.mean(sel_s_ents)), 4) if sel_s_ents else None,
        "selected_per_task": {
            str(tid_k): {
                **td_v,
                "sel_chunk_pct": round(100.0 * td_v["sel"] / max(td_v["tot"], 1), 2),
                "sel_tok_pct": round(100.0 * td_v["sel_toks"] / max(td_v["tot_toks"], 1), 2),
            }
            for tid_k, td_v in sorted(sel_per_task_raw.items())
        },
        "by_ht_group": {
            bk: {
                "n": len(bv["t_ent"]),
                "pct": round(100.0 * len(bv["t_ent"]) / max(n_query_chunks, 1), 2),
                "s_ent": round(float(np.mean(bv["s_ent"])), 4) if bv["s_ent"] else None,
                "t_ent": round(float(np.mean(bv["t_ent"])), 4) if bv["t_ent"] else None,
                "rkl_est": round(float(np.mean(bv["rkl_est"])), 4) if bv["rkl_est"] else None,
            }
            for bk, bv in ht_buckets.items()
        },
        "per_task_rollout": per_task_roll,
        **opd_stats,
    }
    return samples, stats


def _grad_l2_norm(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return sq ** 0.5


def recompute_traj_old_log_probs(
    student: AlignedOFTWrapper,
    trajs: list[Trajectory],
    opd_temp: float,
    micro_batch_size: int,
):
    """Recompute trajectory old_log_probs at exact training micro_batch_size before teacher advantage calc."""
    torch = student.torch
    student.to_gpu()
    student.model.eval()
    t_val = max(float(opd_temp), 1e-6)
    by_inst: dict[str, list[tuple[int, int]]] = {}
    for ti, tr in enumerate(trajs):
        for m in range(len(tr.imgs)):
            by_inst.setdefault(tr.instruction, []).append((ti, m))
    with torch.no_grad():
        for inst, pairs in by_inst.items():
            p_cpu = student.encode_prompt_cpu(inst)
            for s in range(0, len(pairs), micro_batch_size):
                sub = pairs[s : s + micro_batch_size]
                imgs = [trajs[ti].imgs[m] for ti, m in sub]
                toks = torch.as_tensor(np.stack([trajs[ti].token_ids[m] for ti, m in sub]), device=student.device, dtype=torch.long)
                logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_batch_size)
                lp_all = (logits / t_val).log_softmax(dim=-1)
                rec_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1).cpu().numpy()
                for k, (ti, m) in enumerate(sub):
                    trajs[ti].old_log_probs[m] = rec_lp[k]


def update_round(
    student: AlignedOFTWrapper,
    optimizer,
    samples: list[dict],
    opd_temp: float,
    opd_loss: str,
    lam_opd: float,
    ppo_epochs: int,
    opt_steps_per_epoch: int,
    micro_batch_size: int,
    clip_low: float,
    clip_high: float,
    grad_clip: float,
    rng: np.random.Generator,
    round_total_valid_toks: int,
    recompute_old_lp: bool = False,
    batching: str = "grouped",
) -> dict:
    torch = student.torch
    if not samples:
        return {
            "opt_steps": 0, "loss": 0.0, "grpo_loss": 0.0, "opd_loss_val": 0.0,
            "approx_kl": 0.0, "max_kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0,
            "grpo_grad_norm": 0.0, "opd_grad_norm": 0.0, "grad_cosine": None,
            "step0_ratio_max_err": None, "train_gpu_sec": 0.0,
        }

    student.to_gpu()
    student.model.eval()
    if getattr(student, "grad_ckpt", False):
        # LlamaModel has 0.0 dropout & no BatchNorm (asserted at load); .train() activates gradient checkpointing!
        student.base.language_model.model.train()
    t0 = time.monotonic()
    t_val = max(float(opd_temp), 1e-6)
    try:
        return _update_round_inner(
            student, optimizer, samples, opd_temp, opd_loss, lam_opd, ppo_epochs,
            opt_steps_per_epoch, micro_batch_size, clip_low, clip_high, grad_clip,
            rng, round_total_valid_toks, recompute_old_lp, batching, t0, t_val,
        )
    finally:
        student.model.eval()


def _update_round_inner(
    student, optimizer, samples, opd_temp, opd_loss, lam_opd, ppo_epochs,
    opt_steps_per_epoch, micro_batch_size, clip_low, clip_high, grad_clip,
    rng, round_total_valid_toks, recompute_old_lp, batching, t0, t_val,
) -> dict:
    torch = student.torch

    if recompute_old_lp:
        by_inst_all: dict[str, list[int]] = {}
        for i, s in enumerate(samples):
            by_inst_all.setdefault(s["instruction"], []).append(i)
        with torch.no_grad():
            for inst, idxs in by_inst_all.items():
                p_cpu = student.encode_prompt_cpu(inst)
                for s in range(0, len(idxs), micro_batch_size):
                    sub = idxs[s : s + micro_batch_size]
                    logits = student.forward_chunk_logits([samples[i]["img"] for i in sub], p_cpu, fixed_batch_size=micro_batch_size)
                    lp_all = (logits / t_val).log_softmax(dim=-1)
                    toks = torch.as_tensor(np.stack([samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                    rec_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1).cpu().numpy()
                    for k, i in enumerate(sub):
                        samples[i]["old_log_probs"] = rec_lp[k]

    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    n_samples = len(samples)
    steps_per_ep = max(1, min(opt_steps_per_epoch, max(1, n_samples // max(1, micro_batch_size))))
    step_tok_denom = max(float(round_total_valid_toks) / float(steps_per_ep), 1.0)

    losses, grpo_losses, opd_losses = [], [], []
    kls, clip_fracs, gnorms = [], [], []
    grpo_gnorms, opd_gnorms, grad_cosines = [], [], []
    step0_ratio_max_err: Optional[float] = None
    total_opt_steps = 0

    for _ep in range(ppo_epochs):
        perm = rng.permutation(n_samples)
        chunks_split = np.array_split(perm, steps_per_ep)

        for idxs in chunks_split:
            if len(idxs) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)

            mb_kl_num = 0.0
            mb_clip_num = 0.0
            mb_clip_denom = 0
            mb_tok_cnt = 0
            kl_seen: set[int] = set()

            def _run_branch(branch_idxs: list[int], branch_kind: str, opd_scale: float = 1.0) -> float:
                nonlocal step0_ratio_max_err, mb_kl_num, mb_clip_num, mb_clip_denom, mb_tok_cnt
                b_loss = 0.0

                if batching == "mixed_padded":
                    batches = [(None, branch_idxs[s : s + micro_batch_size]) for s in range(0, len(branch_idxs), micro_batch_size)]
                else:
                    by_inst: dict[str, list[int]] = {}
                    for i in branch_idxs:
                        by_inst.setdefault(samples[i]["instruction"], []).append(int(i))
                    batches = []
                    for inst, inst_idxs in by_inst.items():
                        for s in range(0, len(inst_idxs), micro_batch_size):
                            batches.append((inst, inst_idxs[s : s + micro_batch_size]))

                for inst, sub_i in batches:
                    imgs = [samples[i]["img"] for i in sub_i]
                    toks = torch.as_tensor(np.stack([samples[i]["token_ids"] for i in sub_i]), device=student.device, dtype=torch.long)
                    old_lp = torch.as_tensor(np.stack([samples[i]["old_log_probs"] for i in sub_i]), device=student.device, dtype=torch.float32)
                    vm = torch.as_tensor(np.stack([samples[i]["valid_mask"] for i in sub_i]), device=student.device, dtype=torch.float32)

                    if inst is None:
                        logits = student.forward_chunk_logits_mixed(imgs, [samples[i]["instruction"] for i in sub_i])
                    else:
                        p_cpu = student.encode_prompt_cpu(inst)
                        logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_batch_size)

                    lp_all = (logits / t_val).log_softmax(dim=-1)
                    new_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1)

                    if branch_kind == "opd":
                        with torch.no_grad():
                            log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                            ratio = log_ratio.exp()
                        if opd_loss == "sampled_rkl":
                            adv_o = torch.as_tensor(np.stack([samples[i]["adv_opd"] for i in sub_i]), device=student.device, dtype=torch.float32)
                            tok_loss = (-opd_scale * new_lp * adv_o) * vm
                        elif opd_loss == "exact_rkl":
                            t_lp_all = torch.as_tensor(np.stack([samples[i]["tea_lp_all"] for i in sub_i]), device=student.device, dtype=torch.float32)
                            s_p = lp_all.exp()
                            tok_loss = (opd_scale * (s_p * (lp_all - t_lp_all)).sum(dim=-1)) * vm
                        else:
                            raise ValueError(opd_loss)
                    else:
                        log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                        ratio = log_ratio.exp()
                        adv_g = torch.as_tensor(np.stack([samples[i]["adv_grpo"] for i in sub_i]), device=student.device, dtype=torch.float32)
                        surr1 = ratio * adv_g
                        surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_g
                        tok_loss = -torch.minimum(surr1, surr2) * vm

                    if total_opt_steps == 0:
                        vm_bool = vm > 0.5
                        if vm_bool.any():
                            err = float((ratio.detach()[vm_bool] - 1.0).abs().max().item())
                            step0_ratio_max_err = err if step0_ratio_max_err is None else max(step0_ratio_max_err, err)

                    micro_loss = tok_loss.sum() / step_tok_denom
                    micro_loss.backward()
                    b_loss += float(micro_loss.detach().item())

                    with torch.no_grad():
                        r_det = ratio.detach()
                        lr_det = log_ratio.detach()
                        k3 = (r_det - 1.0 - lr_det) * vm
                        for loc_b, s_idx in enumerate(sub_i):
                            if s_idx not in kl_seen:
                                kl_seen.add(s_idx)
                                mb_kl_num += float(k3[loc_b].sum().item())
                                mb_tok_cnt += int(vm[loc_b].sum().item())
                        if branch_kind == "grpo":
                            clipped = (((r_det < 1.0 - clip_low) | (r_det > 1.0 + clip_high)).float()) * vm
                            mb_clip_num += float(clipped.sum().item())
                            mb_clip_denom += int(vm.sum().item())
                return b_loss

            opd_idxs = [int(i) for i in idxs if samples[i]["has_opd"]]
            grpo_idxs = [int(i) for i in idxs if samples[i]["has_grpo"]]

            mb_grpo_loss_val = mb_opd_loss_val = 0.0
            step_grpo_gn = step_opd_gn = 0.0
            step_cos = None

            if opd_idxs and grpo_idxs:
                mb_opd_loss_val = _run_branch(opd_idxs, "opd", opd_scale=lam_opd)
                step_opd_gn = _grad_l2_norm(lora_params)
                stashed = [p.grad.detach().cpu().clone() if p.grad is not None else None for p in lora_params]
                optimizer.zero_grad(set_to_none=True)

                mb_grpo_loss_val = _run_branch(grpo_idxs, "grpo")
                step_grpo_gn = _grad_l2_norm(lora_params)

                dot = 0.0
                for p, g_cpu in zip(lora_params, stashed):
                    if g_cpu is None:
                        continue
                    g_gpu = g_cpu.to(p.device)
                    if p.grad is None:
                        p.grad = g_gpu
                    else:
                        dot += float((p.grad.detach().float() * g_gpu.float()).sum().item())
                        p.grad.add_(g_gpu)
                    del g_gpu
                del stashed
                if step_grpo_gn > 1e-12 and step_opd_gn > 1e-12:
                    step_cos = dot / (step_grpo_gn * step_opd_gn)
            elif opd_idxs:
                mb_opd_loss_val = _run_branch(opd_idxs, "opd", opd_scale=lam_opd)
                step_opd_gn = _grad_l2_norm(lora_params)
            elif grpo_idxs:
                mb_grpo_loss_val = _run_branch(grpo_idxs, "grpo")
                step_grpo_gn = _grad_l2_norm(lora_params)
            else:
                continue

            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
            optimizer.step()
            total_opt_steps += 1

            losses.append(mb_grpo_loss_val + mb_opd_loss_val)
            grpo_losses.append(mb_grpo_loss_val)
            opd_losses.append(mb_opd_loss_val)
            kls.append(mb_kl_num / max(mb_tok_cnt, 1))
            clip_fracs.append(mb_clip_num / max(mb_clip_denom, 1) if mb_clip_denom > 0 else 0.0)
            gnorms.append(gn)
            grpo_gnorms.append(step_grpo_gn)
            opd_gnorms.append(step_opd_gn)
            if step_cos is not None:
                grad_cosines.append(step_cos)

    return {
        "opt_steps": total_opt_steps,
        "loss": float(np.mean(losses)) if losses else 0.0,
        "grpo_loss": float(np.mean(grpo_losses)) if grpo_losses else 0.0,
        "opd_loss_val": float(np.mean(opd_losses)) if opd_losses else 0.0,
        "approx_kl": float(np.mean(kls)) if kls else 0.0,
        "max_kl": float(np.max(kls)) if kls else 0.0,
        "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        "grad_norm": float(np.mean(gnorms)) if gnorms else 0.0,
        "grpo_grad_norm": float(np.mean(grpo_gnorms)) if grpo_gnorms else 0.0,
        "opd_grad_norm": float(np.mean(opd_gnorms)) if opd_gnorms else 0.0,
        "grad_cosine": float(np.mean(grad_cosines)) if grad_cosines else None,
        "step0_ratio_max_err": step0_ratio_max_err,
        "train_gpu_sec": time.monotonic() - t0,
    }


def compute_fixed_val_teacher_kl(
    student: AlignedOFTWrapper,
    diag_cache: dict,
    opd_temp: float,
    fixed_batch_size: int = 4,
) -> dict:
    torch = student.torch
    student.to_gpu()
    student.model.eval()
    rkl_vals, fkl_vals, am_vals, ent_vals, tent_vals = [], [], [], [], []
    t_val = max(float(opd_temp), 1e-6)
    with torch.no_grad():
        for inst, entry in diag_cache.items():
            p_cpu = student.encode_prompt_cpu(inst)
            imgs = entry["imgs"]
            tea_lp_all = entry["tea_lp_all"]
            for s in range(0, len(imgs), fixed_batch_size):
                e = min(s + fixed_batch_size, len(imgs))
                s_logits = student.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=fixed_batch_size)
                s_lp = (s_logits / t_val).log_softmax(dim=-1)
                s_p = s_lp.exp()
                t_lp = torch.as_tensor(tea_lp_all[s:e], device=student.device, dtype=torch.float32)
                t_p = t_lp.exp()
                rkl_vals.extend((s_p * (s_lp - t_lp)).sum(dim=-1).mean(dim=(1, 2)).cpu().numpy().tolist())
                fkl_vals.extend((t_p * (t_lp - s_lp)).sum(dim=-1).mean(dim=(1, 2)).cpu().numpy().tolist())
                am_vals.extend((s_lp.argmax(dim=-1) == t_lp.argmax(dim=-1)).float().mean(dim=(1, 2)).cpu().numpy().tolist())
                ent_vals.extend((-(s_p * s_lp).sum(dim=-1)).mean(dim=(1, 2)).cpu().numpy().tolist())
                tent_vals.extend((-(t_p * t_lp).sum(dim=-1)).mean(dim=(1, 2)).cpu().numpy().tolist())
    rkl_a, fkl_a, am_a, ent_a, tent_a = map(np.array, (rkl_vals, fkl_vals, am_vals, ent_vals, tent_vals))
    grouped = {}
    for gk, m in [("lt1", tent_a < 1.0), ("1to2", (tent_a >= 1.0) & (tent_a < 2.0)), ("ge2", tent_a >= 2.0)]:
        grouped[gk] = {
            "n": int(m.sum()),
            "rkl": round(float(rkl_a[m].mean()), 4) if m.any() else None,
            "fkl": round(float(fkl_a[m].mean()), 4) if m.any() else None,
            "am": round(float(am_a[m].mean()), 4) if m.any() else None,
            "s_ent": round(float(ent_a[m].mean()), 4) if m.any() else None,
            "t_ent": round(float(tent_a[m].mean()), 4) if m.any() else None,
        }
    return {
        "val_stu_tea_rkl": float(rkl_a.mean()),
        "val_stu_tea_fkl": float(fkl_a.mean()),
        "val_argmax_match": float(am_a.mean()),
        "val_stu_ent": float(ent_a.mean()),
        "val_ht_grouped": grouped,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="simplevla_native", choices=list(PIPELINE_PRESETS.keys()))
    ap.add_argument("--mode", default="full_opd", choices=["full_opd", "grpo", "srpo"])
    ap.add_argument("--opd-loss", default="exact_rkl", choices=["sampled_rkl", "exact_rkl"])
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--teacher-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--train-inits", default="0-29")
    ap.add_argument("--eval-inits", default="30-39")
    ap.add_argument("--test-inits", default="")
    ap.add_argument("--allow-test-eval", action="store_true")
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--groups-per-round", type=int, default=10)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--env-batch-size", type=int, default=4, help="Concurrent EGL envs per rollout sub-group")
    ap.add_argument("--rollout-sub-batch", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=1, help="Concurrent EGL envs per eval chunk (1=zero SIGABRT)")
    ap.add_argument("--train-max-steps", type=int, default=512)
    ap.add_argument("--train-temp", type=float, default=1.6, help="Student rollout sampling temperature")
    ap.add_argument("--opd-temp", type=float, default=1.6, help="Shared Student/Teacher OPD distribution temperature")
    ap.add_argument("--eval-temps", default="0.0,1.6")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-milestone-rounds", default="10,20,30,40,50,60")
    ap.add_argument("--save-optimizer", action="store_true", help="Save optimizer.pt alongside LoRA checkpoints")
    ap.add_argument("--start-round", type=int, default=1, help="1-indexed start round for resuming (schedule stays aligned to --seed)")
    ap.add_argument("--init-cum-trajs", type=int, default=0)
    ap.add_argument("--init-cum-env-steps", type=int, default=0)
    ap.add_argument("--init-cum-opt-steps", type=int, default=0)
    ap.add_argument("--init-cum-teacher-chunks", type=int, default=0)
    ap.add_argument("--init-cum-total-chunks", type=int, default=0)
    ap.add_argument("--init-cum-teacher-gpu-sec", type=float, default=0.0)
    ap.add_argument("--init-cum-e2e-wall-sec", type=float, default=0.0)
    ap.add_argument("--load-optimizer", default=None, help="Path to saved optimizer.pt to resume AdamW state without reset")
    ap.add_argument("--diag-val-kl", action="store_true")
    ap.add_argument("--diag-val-inits", default="30,31,32", help="Multi-init val states for fixed-state RKL curve")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-init", default=None)
    ap.add_argument("--lora-init-pt", default=None)
    ap.add_argument("--lora-bf16", action="store_true", help="Disable FP32 LoRA (legacy BF16 only for parity checks)")
    ap.add_argument("--min-student-ent", type=float, default=0.25)
    ap.add_argument("--min-disk-gb", type=float, default=8.0)
    ap.add_argument("--no-save-latest", action="store_true")
    ap.add_argument("--stop-on-collapse", action="store_true")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lam-opd", type=float, default=1.0)
    ap.add_argument("--opd-clip", type=float, default=0.0)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--opt-steps-per-epoch", type=int, default=4)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--teacher-batch-size", type=int, default=16)
    ap.add_argument("--batching", default="grouped", choices=["grouped", "mixed_padded"])
    ap.add_argument("--recompute-old-lp", action="store_true")
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--no-offload", action="store_true")
    ap.add_argument("--teacher-ent-gate", type=float, default=0.0, help="Keep only chunks with true teacher H_T < thresh (0=all)")
    ap.add_argument("--random-gate", action="store_true", help="Matched-budget random control: keep K uniformly random valid chunks where K=|{H_T < thresh}|")
    ap.add_argument("--random-gate-seed-offset", type=int, default=20261230, help="Independent RNG offset for --random-gate")
    ap.add_argument("--max-consec-zero-roll", type=int, default=3, help="Stop if N consecutive rounds get 0 successes (0=off)")
    ap.add_argument("--max-grad-norm", type=float, default=100.0, help="Stop if raw grad norm exceeds thresh (0=off)")
    ap.add_argument("--skip-r0-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch, *_ = _import_runtime()
    tasks = parse_int_list(args.tasks)
    train_inits = parse_int_list(args.train_inits)
    eval_inits = parse_int_list(args.eval_inits)
    test_inits = parse_int_list(args.test_inits) if args.test_inits else []
    diag_val_inits = parse_int_list(args.diag_val_inits) if args.diag_val_inits else eval_inits[:1]

    guard_no_test_inits(train_inits, "train_inits", allow_test=False)
    guard_no_test_inits(eval_inits, "eval_inits", allow_test=False)
    guard_no_test_inits(diag_val_inits, "diag_val_inits", allow_test=False)
    if test_inits:
        guard_no_test_inits(test_inits, "test_inits", allow_test=args.allow_test_eval)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dump = {
        **vars(args),
        "optimizer_reset": bool(args.start_round > 1 and not args.load_optimizer),
        "pipeline_preset": PIPELINE_PRESETS[args.pipeline],
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_dump, indent=2))
    if args.start_round > 1:
        print(
            f"[RESUME] start_round={args.start_round} total_rounds={args.rounds} lora_init={args.lora_init} "
            f"load_optimizer={args.load_optimizer} optimizer_reset={cfg_dump['optimizer_reset']}",
            flush=True,
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gate_rng = np.random.default_rng(args.seed + args.random_gate_seed_offset)
    if args.random_gate and (args.teacher_ent_gate <= 0.0 or args.mode != "full_opd"):
        raise ValueError("--random-gate requires --mode full_opd and --teacher-ent-gate > 0")

    student = AlignedOFTWrapper(
        args.student_dir,
        pipeline=args.pipeline,
        is_student=True,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_init_path=args.lora_init,
        lora_init_pt=args.lora_init_pt,
        lora_fp32=(not args.lora_bf16),
        grad_ckpt=True,
        allow_offload=(not args.no_offload),
    )
    teacher = None
    if args.mode != "grpo" or args.diag_val_kl:
        assert args.teacher_dir, "--teacher-dir required when mode != grpo or --diag-val-kl"
        teacher = AlignedOFTWrapper(
            args.teacher_dir,
            pipeline=args.pipeline,
            is_student=False,
            allow_offload=(not args.no_offload),
        )

    eval_max_steps = int(PIPELINE_PRESETS[args.pipeline]["max_steps"])
    diag_cache = None
    diag_teacher_chunks = 0
    if args.diag_val_kl and teacher is not None:
        student.to_gpu()
        diag_imgs_by_inst: dict[str, list[np.ndarray]] = {}
        d_rng = np.random.default_rng(777)
        for tid in tasks:
            for diid in diag_val_inits:
                d_trajs = rollout_group(
                    student, tid, init_id=diid, group_id=0, group_size=1,
                    sample_temp=args.train_temp, opd_temp=args.opd_temp, rng=d_rng,
                    env_batch_size=1, rollout_sub_batch=args.rollout_sub_batch, max_steps=eval_max_steps,
                )
                for tr in d_trajs:
                    step_idxs = np.linspace(0, len(tr.imgs) - 1, min(8, len(tr.imgs))).round().astype(int)
                    diag_imgs_by_inst.setdefault(tr.instruction, []).extend([tr.imgs[k] for k in step_idxs])
        student.to_cpu()
        teacher.to_gpu()
        diag_cache = {}
        for inst, imgs in diag_imgs_by_inst.items():
            p_cpu = teacher.encode_prompt_cpu(inst)
            dummy_toks = np.full((len(imgs), NUM_CHUNKS, ACTION_DIM), LO, dtype=np.int64)
            _, _, t_all = teacher.score_chunks_full(
                imgs, p_cpu, dummy_toks, opd_temp=args.opd_temp,
                batch_size=args.teacher_batch_size, return_logprobs_all=True,
            )
            diag_cache[inst] = {"imgs": imgs, "tea_lp_all": t_all.astype(np.float16)}
            diag_teacher_chunks += len(imgs)
        teacher.to_cpu()
        print(f"[DiagValKL] cached {diag_teacher_chunks} fixed 10-task multi-init val states ({len(diag_val_inits)} inits/task)", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in student.model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if args.load_optimizer:
        opt_sd = torch.load(args.load_optimizer, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(opt_sd)
        n_state = 0
        steps_seen = set()
        for group in optimizer.param_groups:
            group["lr"] = args.lr
            group["weight_decay"] = args.weight_decay
            for p in group["params"]:
                st = optimizer.state.get(p, None)
                if not st:
                    continue
                n_state += 1
                for k, v in list(st.items()):
                    if isinstance(v, torch.Tensor):
                        if k == "step":
                            steps_seen.add(float(v.item()))
                            st[k] = v.to(device="cpu", dtype=torch.float32)
                        else:
                            st[k] = v.to(device=p.device, dtype=p.dtype)
        print(f"[RESUME_OPT] loaded {args.load_optimizer}: restored {n_state} param states, steps={sorted(steps_seen)[:5]}, lr={args.lr}, wd={args.weight_decay}", flush=True)
    eval_temps = [float(x.strip()) for x in args.eval_temps.split(",") if x.strip()]
    milestone_rounds = set(parse_int_list(args.save_milestone_rounds)) if args.save_milestone_rounds else set()
    schedule = build_balanced_schedule(tasks, train_inits, args.rounds, args.groups_per_round, args.seed)

    metrics_path = out_dir / "metrics.jsonl"
    eval_csv = out_dir / "eval.csv"
    eval_ep_log_path = out_dir / "eval_episodes.jsonl"
    with eval_csv.open("w", newline="") as f:
        csv.writer(f).writerow([
            "round", "split", "cum_trajs", "cum_env_steps", "cum_opt_steps", "cum_teacher_chunks",
            "cum_total_chunks", "cum_teacher_gpu_sec", "cum_e2e_wall_sec", "temp", "ok", "n", "sr",
            "val_stu_tea_rkl", "val_stu_tea_fkl", "val_argmax_match", "val_stu_ent", "wall_sec",
        ])

    cum_trajs = int(args.init_cum_trajs)
    cum_env_steps = int(args.init_cum_env_steps)
    cum_opt_steps = int(args.init_cum_opt_steps)
    cum_teacher_chunks = int(args.init_cum_teacher_chunks)
    cum_total_chunks = int(args.init_cum_total_chunks)
    cum_teacher_gpu_sec = float(args.init_cum_teacher_gpu_sec)
    cum_e2e_wall_sec = float(args.init_cum_e2e_wall_sec)
    consec_zero_roll = 0

    def run_and_log_eval(r: int, split: str, init_list: list[int]):
        dkl = (
            compute_fixed_val_teacher_kl(student, diag_cache, args.opd_temp, fixed_batch_size=args.micro_batch_size)
            if (diag_cache is not None and split == "val")
            else {}
        )
        evs = {}
        eval_seed = 0  # deterministic greedy + consistent sampling seed aligned with Phase 0
        for et in eval_temps:
            ev = eval_student(
                student, tasks, init_list, temp=et, opd_temp=args.opd_temp,
                eval_batch_size=args.eval_batch_size, seed=eval_seed,
                fixed_sub_batch=0, max_steps=eval_max_steps,
            )
            evs[et] = ev
            with eval_csv.open("a", newline="") as f:
                csv.writer(f).writerow([
                    r, split, cum_trajs, cum_env_steps, cum_opt_steps, cum_teacher_chunks,
                    cum_total_chunks, f"{cum_teacher_gpu_sec:.1f}", f"{cum_e2e_wall_sec:.1f}",
                    et, ev["ok"], ev["n"], f"{ev['sr']:.4f}",
                    f"{dkl.get('val_stu_tea_rkl', float('nan')):.4f}",
                    f"{dkl.get('val_stu_tea_fkl', float('nan')):.4f}",
                    f"{dkl.get('val_argmax_match', float('nan')):.4f}",
                    f"{dkl.get('val_stu_ent', float('nan')):.4f}",
                    f"{ev['wall_sec']:.1f}",
                ])
            with eval_ep_log_path.open("a") as ef:
                for tid_e, tinfo in ev["per_task"].items():
                    for iid_e, ok_e in tinfo["per_init"].items():
                        ef.write(json.dumps({
                            "task_id": int(tid_e), "train_seed": int(args.seed), "round": int(r),
                            "split": split, "init_id": int(iid_e), "eval_seed": int(eval_seed),
                            "temperature": float(et), "mode": args.mode, "opd_loss": args.opd_loss,
                            "pipeline": args.pipeline, "success": int(ok_e),
                            "steps": int(tinfo["per_init_steps"][iid_e]),
                        }) + "\n")
            pt_s = " ".join(f"T{t}:{ev['per_task'][t]['ok']}/{ev['per_task'][t]['n']}" for t in tasks)
            if dkl and dkl.get("val_ht_grouped") and et == eval_temps[0]:
                with (out_dir / "eval_val_ht_grouped.jsonl").open("a") as gf:
                    gf.write(json.dumps({"round": int(r), "split": split, **dkl}) + "\n")
            g1 = dkl.get("val_ht_grouped", {}).get("lt1", {}) if dkl else {}
            g2 = dkl.get("val_ht_grouped", {}).get("ge2", {}) if dkl else {}
            kl_s = (
                f" RKL={dkl['val_stu_tea_rkl']:.3f} FKL={dkl['val_stu_tea_fkl']:.3f} "
                f"am={100*dkl['val_argmax_match']:.1f}% ent={dkl['val_stu_ent']:.3f}"
                f" LT1(rkl={g1.get('rkl')},am={round(100*(g1.get('am') or 0),1)}%,ent={g1.get('s_ent')})"
                f" GE2(rkl={g2.get('rkl')},ent={g2.get('s_ent')})"
                if dkl else ""
            )
            print(
                f"  ==> [R{r:02d} {split.upper()} T={et}] SR={ev['ok']}/{ev['n']} ({100*ev['sr']:.1f}%){kl_s} [{pt_s}] ({ev['wall_sec']:.1f}s)",
                flush=True,
            )
        if args.stop_on_collapse and dkl:
            if (not math.isfinite(dkl["val_stu_tea_rkl"])) or (dkl["val_stu_ent"] < args.min_student_ent):
                reason = f"val_guard:rkl={dkl['val_stu_tea_rkl']},ent={dkl['val_stu_ent']}"
                print(f"[STOP_GUARD] R{r:02d} VAL triggered: {reason}", flush=True)
                (out_dir / "stopped_guard.json").write_text(json.dumps({"round": r, "reason": reason, "dkl": dkl}, indent=2))
                sys.exit(42)
        return evs

    if not args.skip_r0_eval:
        run_and_log_eval(0, "val", eval_inits)

    for r in range(args.start_round, args.rounds + 1):
        t_r0 = time.monotonic()
        student.to_gpu()
        student.model.eval()
        t_roll0 = time.monotonic()

        round_pairs = schedule[r - 1]
        trajs = []
        for g_idx, (tid, iid) in enumerate(round_pairs):
            trajs.extend(
                rollout_group(
                    student, tid, iid, g_idx, args.group_size,
                    sample_temp=args.train_temp, opd_temp=args.opd_temp, rng=rng,
                    env_batch_size=args.env_batch_size,
                    rollout_sub_batch=args.rollout_sub_batch,
                    max_steps=args.train_max_steps,
                )
            )
        rollout_sec = time.monotonic() - t_roll0

        if args.recompute_old_lp:
            recompute_traj_old_log_probs(student, trajs, opd_temp=args.opd_temp, micro_batch_size=args.micro_batch_size)

        if args.mode != "grpo":
            student.to_cpu()

        samples, bstats = build_training_batch(
            trajs, mode=args.mode, opd_loss=args.opd_loss, teacher=teacher,
            opd_temp=args.opd_temp, opd_clip=args.opd_clip,
            teacher_batch_size=args.teacher_batch_size,
            teacher_ent_gate=args.teacher_ent_gate,
            random_gate=args.random_gate,
            gate_rng=gate_rng,
        )
        tok_denom_round = bstats["selected_valid_toks"] if (args.teacher_ent_gate > 0.0 and len(samples) > 0) else bstats["total_valid_toks"]
        if len(samples) == 0:
            ustats = {"opt_steps": 0, "loss": 0.0, "grpo_loss": 0.0, "opd_loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0, "grpo_grad_norm": 0.0, "opd_grad_norm": 0.0, "grad_cosine": None, "step0_ratio_max_err": None, "update_sec": 0.0}
        else:
            ustats = update_round(
                student, optimizer, samples,
                opd_temp=args.opd_temp, opd_loss=args.opd_loss, lam_opd=args.lam_opd,
                ppo_epochs=args.ppo_epochs, opt_steps_per_epoch=args.opt_steps_per_epoch,
                micro_batch_size=args.micro_batch_size, clip_low=args.clip_low, clip_high=args.clip_high,
                grad_clip=args.grad_clip, rng=rng, round_total_valid_toks=tok_denom_round,
                recompute_old_lp=False, batching=args.batching,
            )
        consec_zero_roll = (consec_zero_roll + 1) if bstats["n_succ"] == 0 else 0

        cum_trajs += bstats["n_trajs"]
        cum_env_steps += bstats["env_steps"]
        cum_opt_steps += ustats["opt_steps"]
        cum_teacher_chunks += bstats["teacher_query_chunks"]
        cum_total_chunks += bstats["total_chunks"]
        cum_teacher_gpu_sec += bstats["teacher_gpu_sec"]
        round_wall = time.monotonic() - t_r0
        cum_e2e_wall_sec += round_wall
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        rec = {
            "round": r, "pipeline": args.pipeline, "mode": args.mode, "opd_loss": args.opd_loss,
            "seed": args.seed, "pairs": round_pairs,
            "rollout_sec": rollout_sec, "round_wall_sec": round_wall, "peak_vram_gb": round(peak_vram_gb, 2),
            "cum_trajs": cum_trajs, "cum_env_steps": cum_env_steps, "cum_opt_steps": cum_opt_steps,
            "cum_teacher_chunks": cum_teacher_chunks, "cum_total_chunks": cum_total_chunks,
            "cum_teacher_gpu_sec": cum_teacher_gpu_sec, "cum_e2e_wall_sec": cum_e2e_wall_sec,
            **bstats, **ustats,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        st0_s = "null" if ustats["step0_ratio_max_err"] is None else f"{ustats['step0_ratio_max_err']:.6f}"
        cos_s = "null" if ustats["grad_cosine"] is None else f"{ustats['grad_cosine']:.3f}"
        print(
            f"[R{r:02d}/{args.rounds} {args.mode}/{args.opd_loss}] roll={bstats['n_succ']}/{bstats['n_trajs']} "
            f"grp={bstats['n_all_succ_groups']}/{bstats['n_mixed_groups']}/{bstats['n_all_fail_groups']} "
            f"teaQ={bstats['teacher_query_chunks']}/{bstats['total_chunks']}({bstats['teacher_saving_pct']:.1f}%save) "
            f"st={ustats['opt_steps']} kl={ustats['approx_kl']:.5f} st0={st0_s} "
            f"gn={ustats['grad_norm']:.3f} gn_g={ustats['grpo_grad_norm']:.3f} gn_o={ustats['opd_grad_norm']:.3f} "
            f"cos={cos_s} opd_rkl={bstats['opd_reverse_kl_est']:.3f} s_ent={bstats['student_ent_mean']:.3f} "
            f"t_ent={bstats['teacher_ent_mean']:.3f} sel={bstats['selected_chunk_pct']:.1f}%({'R' if args.random_gate else 'E'}:{bstats['gate_k_selected']}/{bstats['gate_k_target']},sel_t_ent={bstats['selected_t_ent_mean']}) "f"LT1(s={bstats['by_ht_group']['lt1']['s_ent']},r={bstats['by_ht_group']['lt1']['rkl_est']}) "f"GE2(s={bstats['by_ht_group']['ge2']['s_ent']},r={bstats['by_ht_group']['ge2']['rkl_est']}) "f"vram={peak_vram_gb:.1f}G wall={round_wall:.1f}s",
            flush=True,
        )

        # Online stop guards: NaN/Inf or entropy collapse
        if args.stop_on_collapse:
            bad_nan = (
                not math.isfinite(ustats["loss"])
                or not math.isfinite(ustats["approx_kl"])
                or not math.isfinite(ustats["grad_norm"])
                or not math.isfinite(bstats["student_ent_mean"])
            )
            bad_gn = (args.max_grad_norm > 0.0) and (ustats["grad_norm"] > args.max_grad_norm)
            bad_zero = (args.max_consec_zero_roll > 0) and (consec_zero_roll >= args.max_consec_zero_roll)
            if bad_nan or (bstats["student_ent_mean"] < args.min_student_ent) or bad_gn or bad_zero:
                reason = (
                    "nan_or_inf" if bad_nan else
                    (f"grad_norm_explode:{ustats['grad_norm']:.2f}>{args.max_grad_norm}" if bad_gn else
                     (f"consec_zero_roll:{consec_zero_roll}>={args.max_consec_zero_roll}" if bad_zero else
                      f"student_ent_collapse:{bstats['student_ent_mean']:.4f}<{args.min_student_ent}"))
                )
                print(f"[STOP_GUARD] R{r:02d} triggered: {reason}", flush=True)
                (out_dir / "stopped_guard.json").write_text(json.dumps({"round": r, "reason": reason, "metrics": rec}, indent=2))
                sys.exit(42)

        free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
        if free_gb < args.min_disk_gb:
            reason = f"low_disk:{free_gb:.2f}G<{args.min_disk_gb}G"
            print(f"[DISK_GUARD] R{r:02d} triggered: {reason}", flush=True)
            (out_dir / "stopped_disk.json").write_text(json.dumps({"round": r, "reason": reason}, indent=2))
            sys.exit(43)

        if (r % args.eval_every == 0) or (r == args.rounds):
            evs = run_and_log_eval(r, "val", eval_inits)
            if not args.no_save_latest:
                student.model.save_pretrained(out_dir / "ckpt_latest")
                if args.save_optimizer:
                    torch.save(optimizer.state_dict(), out_dir / "ckpt_latest" / "optimizer.pt")
        if r in milestone_rounds:
            ck_dir = out_dir / f"ckpt_r{r:02d}"
            student.model.save_pretrained(ck_dir)
            if args.save_optimizer:
                torch.save(optimizer.state_dict(), ck_dir / "optimizer.pt")

    (out_dir / "done_budget.json").write_text(
        json.dumps({
            "rounds": args.rounds, "cum_trajs": cum_trajs, "cum_env_steps": cum_env_steps,
            "cum_opt_steps": cum_opt_steps, "cum_teacher_chunks": cum_teacher_chunks,
            "cum_e2e_wall_sec": cum_e2e_wall_sec,
        }, indent=2) + "\n"
    )
    print(f"DONE_V3 mode={args.mode} opd_loss={args.opd_loss} seed={args.seed} cum_trajs={cum_trajs} cum_env_steps={cum_env_steps}", flush=True)


if __name__ == "__main__":
    main()
