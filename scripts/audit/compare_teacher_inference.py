#!/usr/bin/env python3
"""Phase 0-C Frozen-Observation Numerical Parity Suite (RLinf vs SimpleVLA-RL vs Our Wrapper).

Runs multiple inference pipeline variants on the EXACT SAME model weights and EXACT SAME frozen
LIBERO-Long observations (30 states across all 10 tasks: early / mid / late, safe init 0 only;
NEVER touches test inits [40..49]).

Variants compared on RLinf-OpenVLAOFT-GRPO-LIBERO-long (bf16, --no-offload, eval()):
  1. rlinf_official_bidi:
       Exact RLinf `rlinf` inference path:
         - Raw 256x256 uint8 agentview[::-1, ::-1] (NO JPEG, NO 0.9 center crop)
         - TVF.resize([224,224], interpolation=BICUBIC, antialias=True) -> TVF.center_crop([224,224])
           -> / 255.0 -> TVF.normalize(tvf_normalize_params)
         - Left-padded tokenizer (max_length=128), BOS moved to idx 0, PADs between patches & prompt
         - STOP_INDEX(2) stripped, 56 zero action embeddings
         - multimodal_position_ids = mm_attention_mask.cumsum(1) - 1
         - Full bidirectional attention over non-PAD tokens (exact match to moojink/transformers-openvla-oft LlamaSdpaAttention!)
  2. rlinf_official_causal:
       Identical to (1) EXCEPT stock causal attention (`is_causal=True`, standard causal mask).
       Directly proves whether RLinf Teacher was trained with bidirectional or causal attention.
  3. rlinf_no_pad_bidi:
       Identical to (1) EXCEPT no left-padding (isolates left-padding / PAD-token numerical effect).
  4. ours_current:
       Exact current `OpenVLAOFTModelWrapper` / `RLinfOFTTeacher`:
         - PIL LANCZOS 256->224 (NO JPEG) -> F.grid_sample(sqrt(0.9), align_corners=True).round() / 255.0 -> normalize
         - No left-padding, STOP_INDEX(2) stripped, 4D all-zeros bidirectional mask.
  5. ours_no_crop_lanczos_bidi:
       PIL LANCZOS 256->224 WITHOUT 0.9 crop (isolates 0.9 center crop vs resize interpolation kernel!).
  6. simplevla_keep_stop_bidi:
       SimpleVLA-RL preprocessing (JPEG q=95 + PIL LANCZOS 224 + 0.9 bilinear crop) AND STOP_INDEX(2) KEPT
       at the end of sequence (isolates STOP_INDEX(2) + JPEG/crop difference between SimpleVLA-RL & RLinf).
  7. rlinf_keep_stop_bidi:
       Exact RLinf NO-crop preprocessing + NO pad + bidirectional, EXCEPT STOP_INDEX(2) KEPT (isolates STOP_INDEX alone).

Layer-by-layer forward hooks record:
  - pixel_values, vision_backbone output, projector output, LLM action hidden states, action logits [8,7,256]
  - Forward/Reverse KL & TV at T=1.0 and T=1.6
  - Argmax token match rate, normalized/unnormalized action MAE/MaxAE, gripper match rate, 8x7 chunk match rate.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
from PIL import Image
from torchvision.transforms import InterpolationMode
from transformers import AutoTokenizer

LO, HI = 31744, 32000
VOCAB_SIZE = 32000
ACTION_DIM = 7
NUM_CHUNKS = 8
N_ACT = ACTION_DIM * NUM_CHUNKS
STOP_INDEX = 2


def sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def decode_tokens_rlinf(toks: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bins = np.linspace(-1.0, 1.0, 256)
    bc = (bins[:-1] + bins[1:]) / 2.0
    disc = np.clip(VOCAB_SIZE - toks - 1, 0, len(bc) - 1)
    norm = bc[disc]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    unnorm = np.where(mask, 0.5 * (norm + 1.0) * (high - low + 1e-8) + low, norm)
    env_act = unnorm.copy()
    env_act[..., -1] = np.sign(2.0 * env_act[..., -1] - 1.0) * -1.0
    return norm, unnorm, env_act


def decode_tokens_ours(toks: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bins = np.linspace(-1.0, 1.0, 256)
    bc = (bins[:-1] + bins[1:]) / 2.0
    disc = np.clip(VOCAB_SIZE - toks - 1, 0, len(bc) - 1)
    norm = bc[disc]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    unnorm = np.where(mask, low + 0.5 * (norm + 1.0) * (high - low), norm)
    env_act = unnorm.copy()
    env_act[..., 6] = np.where(env_act[..., 6] > 0.5, -1.0, 1.0)
    return norm, unnorm, env_act


class PreprocEngines:
    """Exact implementations of every image preprocessing pipeline."""

    def __init__(self, model_dir: Path, device: torch.device):
        pre = json.loads((model_dir / "preprocessor_config.json").read_text())
        self.norm_params = pre["tvf_normalize_params"]
        self.resize_params = pre["tvf_resize_params"]
        self.crop_params = pre["tvf_crop_params"]
        self.device = device
        self.norm_mean = torch.tensor(
            [d["mean"] for d in self.norm_params], device=device, dtype=torch.float32
        ).view(1, 2, 3, 1, 1)
        self.norm_std = torch.tensor(
            [d["std"] for d in self.norm_params], device=device, dtype=torch.float32
        ).view(1, 2, 3, 1, 1)
        lin = torch.linspace(-(0.9 ** 0.5), 0.9 ** 0.5, 224, device=device)
        self.grid = torch.stack(torch.meshgrid(lin, lin, indexing="xy"), -1)[None]

    def rlinf_official(self, raw_rgb256: np.ndarray) -> torch.Tensor:
        """Exact mirror of RLinf `PrismaticImageProcessor.apply_transform` on raw 256x256 uint8."""
        # [1, 3, 256, 256] uint8 on GPU (matching RLinf predict_action_batch)
        img = torch.as_tensor(np.ascontiguousarray(raw_rgb256), device=self.device).permute(2, 0, 1).unsqueeze(0)
        imgs_t = []
        for idx in range(2):
            rp = self.resize_params[idx]
            interp = InterpolationMode.BICUBIC if rp["interpolation"] == 3 else InterpolationMode.BILINEAR
            x = TVF.resize(img, size=rp["size"], interpolation=interp, antialias=rp.get("antialias", True))
            x = TVF.center_crop(x, output_size=self.crop_params[idx]["output_size"])
            x = x.float() / 255.0
            x = TVF.normalize(x, mean=self.norm_params[idx]["mean"], std=self.norm_params[idx]["std"])
            imgs_t.append(x)
        return torch.cat(imgs_t, dim=1).bfloat16()  # [1, 6, 224, 224]

    def ours_current(self, raw_rgb256: np.ndarray) -> torch.Tensor:
        """Exact mirror of our `obs_to_rgb224(jpeg=False)` + `OpenVLAOFTModelWrapper.preprocess_imgs`."""
        im224 = np.asarray(Image.fromarray(raw_rgb256).resize((224, 224), Image.Resampling.LANCZOS))
        x = torch.as_tensor(im224, device=self.device).float().permute(2, 0, 1).unsqueeze(0)
        crop = F.grid_sample(x, self.grid, align_corners=True).round() / 255.0
        return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

    def ours_no_crop_lanczos(self, raw_rgb256: np.ndarray) -> torch.Tensor:
        """PIL LANCZOS 256->224 WITHOUT 0.9 crop."""
        im224 = np.asarray(Image.fromarray(raw_rgb256).resize((224, 224), Image.Resampling.LANCZOS))
        x = torch.as_tensor(im224, device=self.device).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        return ((x[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

    def simplevla_jpeg_crop(self, raw_rgb256: np.ndarray) -> torch.Tensor:
        """SimpleVLA-RL style: JPEG q=95 -> PIL LANCZOS 224 -> 0.9 area bilinear crop -> uint8 -> normalize."""
        buf = io.BytesIO()
        Image.fromarray(raw_rgb256).save(buf, "JPEG", quality=95)
        buf.seek(0)
        im224 = np.asarray(Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS))
        x = torch.as_tensor(im224, device=self.device).float().permute(2, 0, 1).unsqueeze(0)
        crop = F.grid_sample(x, self.grid, align_corners=True).round().clamp(0, 255) / 255.0
        return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()


def set_llama_causal(model, is_causal: bool):
    for layer in model.language_model.model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.is_causal = is_causal


def build_prompt_rlinf_leftpad(tokenizer, instruction: str, max_length: int, device: torch.device):
    """Exact mirror of RLinf `MultiInputPrismaticProcessor.__call__`."""
    text = f"In: What action should the robot take to {instruction.lower()}?\nOut: "
    enc = tokenizer(text, return_tensors="pt", padding="max_length", max_length=max_length)
    input_ids = enc["input_ids"].clone()
    attention_mask = enc["attention_mask"].clone()
    first_nz = torch.argmax(attention_mask, dim=1).unsqueeze(1)
    assert int(input_ids.gather(1, first_nz).item()) == tokenizer.bos_token_id
    assert int(input_ids[0, -1].item()) == 29871
    input_ids.scatter_(1, first_nz, tokenizer.pad_token_id)
    attention_mask.scatter_(1, first_nz, 0)
    input_ids[:, 0] = tokenizer.bos_token_id
    attention_mask[:, 0] = 1
    return input_ids.to(device=device, dtype=torch.long), attention_mask.to(device=device, dtype=torch.long)


def build_prompt_unpadded(tokenizer, instruction: str, trailing_space: bool, device: torch.device):
    suffix = "\nOut: " if trailing_space else "\nOut:"
    text = f"In: What action should the robot take to {instruction.lower()}?{suffix}"
    ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    if int(ids[0, -1]) != 29871:
        ids = torch.cat([ids, ids.new_tensor([[29871]])], dim=1)
    mask = torch.ones_like(ids, dtype=torch.long)
    return ids, mask


@torch.inference_mode()
def run_variant_forward(
    model,
    tokenizer,
    preproc: PreprocEngines,
    raw_rgb256: np.ndarray,
    instruction: str,
    variant: str,
    device: torch.device,
) -> dict:
    # Select image preprocessing
    if variant in ("rlinf_official_bidi", "rlinf_official_causal", "rlinf_no_pad_bidi", "rlinf_keep_stop_bidi"):
        pix = preproc.rlinf_official(raw_rgb256)
    elif variant == "ours_current":
        pix = preproc.ours_current(raw_rgb256)
    elif variant == "ours_no_crop_lanczos_bidi":
        pix = preproc.ours_no_crop_lanczos(raw_rgb256)
    elif variant == "simplevla_keep_stop_bidi":
        pix = preproc.simplevla_jpeg_crop(raw_rgb256)
    else:
        raise ValueError(variant)

    # Select prompt padding & stop token
    use_left_pad = variant in ("rlinf_official_bidi", "rlinf_official_causal")
    keep_stop = variant in ("simplevla_keep_stop_bidi", "rlinf_keep_stop_bidi")
    is_causal = variant == "rlinf_official_causal"

    if use_left_pad:
        p_ids, p_mask = build_prompt_rlinf_leftpad(tokenizer, instruction, max_length=128, device=device)
    else:
        p_ids, p_mask = build_prompt_unpadded(
            tokenizer, instruction, trailing_space=(variant != "simplevla_keep_stop_bidi"), device=device
        )

    n_prompt_tokens = p_ids.shape[-1] - 1
    # Append 56 placeholders + STOP_INDEX(2)
    ph = torch.ones((1, N_ACT), device=device, dtype=p_ids.dtype)
    stop = torch.full((1, 1), STOP_INDEX, device=device, dtype=p_ids.dtype)
    full_ids = torch.cat([p_ids, ph, stop], dim=1)
    full_mask = torch.cat([p_mask, torch.ones((1, N_ACT + 1), device=device, dtype=p_mask.dtype)], dim=1)

    if not keep_stop:
        full_ids = full_ids[:, :-1]
        full_mask = full_mask[:, :-1]

    # Build embeddings with exact hook capture
    lm = model.language_model
    text_emb = lm.model.embed_tokens(full_ids)
    # Zero out the 56 action placeholders
    act_mask = torch.zeros_like(full_ids, dtype=torch.bool)
    if keep_stop:
        act_mask[:, -(N_ACT + 1):-1] = True
    else:
        act_mask[:, -N_ACT:] = True
    text_emb = text_emb * (~act_mask.unsqueeze(-1))

    vision_out = model.vision_backbone(pix)               # [1, 256, D_v]
    proj_out = model.projector(vision_out)                # [1, 256, 4096]
    n_patches = proj_out.shape[1]

    mm_emb = torch.cat([text_emb[:, :1], proj_out, text_emb[:, 1:]], dim=1)
    patch_mask = torch.ones((1, n_patches), device=device, dtype=full_mask.dtype)
    mm_mask_2d = torch.cat([full_mask[:, :1], patch_mask, full_mask[:, 1:]], dim=1)
    pos_ids = (mm_mask_2d.cumsum(dim=1) - 1).clamp_min(0)
    S = mm_emb.shape[1]

    import transformers as _tf
    _tf_ver = tuple(int(x) for x in _tf.__version__.split(".")[:2])
    if _tf_ver < (4, 43):
        # transformers 4.40.1 LlamaModel._update_causal_mask expects 4D binary mask: 1.0=attend, 0.0=mask
        if is_causal:
            set_llama_causal(model, True)
            attn_4d = torch.tril(torch.ones((S, S), device=device, dtype=mm_emb.dtype))[None, None, :, :].clone()
            attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], 0.0)
        else:
            set_llama_causal(model, False)
            attn_4d = torch.ones((1, 1, S, S), device=device, dtype=mm_emb.dtype)
            attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], 0.0)
    else:
        min_val = torch.finfo(mm_emb.dtype).min
        if is_causal:
            set_llama_causal(model, True)
            tri = torch.triu(torch.full((S, S), min_val, device=device, dtype=mm_emb.dtype), diagonal=1)
            attn_4d = tri[None, None, :, :].clone()
            attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], min_val)
        else:
            set_llama_causal(model, False)
            attn_4d = torch.zeros((1, 1, S, S), device=device, dtype=mm_emb.dtype)
            attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], min_val)

    out = lm.model(
        inputs_embeds=mm_emb,
        attention_mask=attn_4d,
        position_ids=pos_ids,
        use_cache=False,
        return_dict=True,
    )
    start = n_patches + n_prompt_tokens
    act_hidden = out.last_hidden_state[:, start : start + N_ACT, :]  # [1, 56, 4096]
    act_logits = lm.lm_head(act_hidden).float()[:, :, LO:HI].view(NUM_CHUNKS, ACTION_DIM, 256)

    # Extract non-pad active tokens/positions for exact active-token comparison
    active_sel = mm_mask_2d[0] == 1
    active_pos = pos_ids[0, active_sel].cpu().numpy()
    active_ids = full_ids[0, full_mask[0] == 1].cpu().numpy()

    return {
        "pixel_values": pix[0].float().cpu().numpy(),
        "vision_out": vision_out[0].float().cpu().numpy(),
        "proj_out": proj_out[0].float().cpu().numpy(),
        "act_hidden": act_hidden[0].float().cpu().numpy(),
        "act_logits": act_logits.cpu().numpy(),  # [8, 7, 256] fp32
        "full_input_ids": full_ids[0].cpu().numpy(),
        "full_mm_mask_2d": mm_mask_2d[0].cpu().numpy(),
        "full_pos_ids": pos_ids[0].cpu().numpy(),
        "active_input_ids": active_ids,
        "active_pos_ids": active_pos,
    }


def compare_pair(ref: dict, cand: dict, stats: dict, cand_uses_ours_decode: bool) -> dict:
    pv_diff = np.abs(cand["pixel_values"] - ref["pixel_values"])
    v_diff = np.abs(cand["vision_out"] - ref["vision_out"])
    p_diff = np.abs(cand["proj_out"] - ref["proj_out"])
    h_diff = np.abs(cand["act_hidden"] - ref["act_hidden"])
    l_diff = np.abs(cand["act_logits"] - ref["act_logits"])

    def dist_metrics(temp: float):
        lr = ref["act_logits"] / temp
        lc = cand["act_logits"] / temp
        lpr = lr - np.log(np.exp(lr - lr.max(-1, keepdims=True)).sum(-1, keepdims=True)) - lr.max(-1, keepdims=True)
        lpc = lc - np.log(np.exp(lc - lc.max(-1, keepdims=True)).sum(-1, keepdims=True)) - lc.max(-1, keepdims=True)
        pr = np.exp(lpr)
        pc = np.exp(lpc)
        kl_ref_cand = float(np.maximum((pr * (lpr - lpc)).sum(-1), 0.0).mean())
        kl_cand_ref = float(np.maximum((pc * (lpc - lpr)).sum(-1), 0.0).mean())
        tv = float((0.5 * np.abs(pr - pc).sum(-1)).mean())
        ent_r = float((-(pr * lpr).sum(-1)).mean())
        ent_c = float((-(pc * lpc).sum(-1)).mean())
        return {
            "kl_ref_to_cand": kl_ref_cand,
            "kl_cand_to_ref": kl_cand_ref,
            "tv": tv,
            "ent_ref": ent_r,
            "ent_cand": ent_c,
        }

    tok_r = ref["act_logits"].argmax(-1) + LO  # [8, 7]
    tok_c = cand["act_logits"].argmax(-1) + LO
    nr, ur, er = decode_tokens_rlinf(tok_r, stats)
    nc, uc, ec = decode_tokens_ours(tok_c, stats) if cand_uses_ours_decode else decode_tokens_rlinf(tok_c, stats)

    raw_ids_eq = bool(np.array_equal(ref["full_input_ids"], cand["full_input_ids"]))
    raw_mask_eq = bool(np.array_equal(ref["full_mm_mask_2d"], cand["full_mm_mask_2d"]))
    raw_pos_eq = bool(np.array_equal(ref["full_pos_ids"], cand["full_pos_ids"]))
    act_ids_eq = bool(np.array_equal(ref["active_input_ids"], cand["active_input_ids"]))
    act_pos_eq = bool(np.array_equal(ref["active_pos_ids"], cand["active_pos_ids"]))

    return {
        "pixel_values_max_ae": float(pv_diff.max()),
        "pixel_values_mean_ae": float(pv_diff.mean()),
        "input_ids_exact_match": raw_ids_eq,
        "attention_mask_exact_match": raw_mask_eq,
        "position_ids_exact_match": raw_pos_eq,
        "active_input_ids_exact_match": act_ids_eq,
        "active_position_ids_exact_match": act_pos_eq,
        "vision_out_max_ae": float(v_diff.max()),
        "vision_out_mean_ae": float(v_diff.mean()),
        "projector_out_max_ae": float(p_diff.max()),
        "projector_out_mean_ae": float(p_diff.mean()),
        "llm_hidden_max_ae": float(h_diff.max()),
        "llm_hidden_mean_ae": float(h_diff.mean()),
        "logits_max_ae": float(l_diff.max()),
        "logits_mean_ae": float(l_diff.mean()),
        "dist_T1p0": dist_metrics(1.0),
        "dist_T1p6": dist_metrics(1.6),
        "argmax_match_rate": float(np.mean(tok_r == tok_c)),
        "argmax_step0_match_rate": float(np.mean(tok_r[0] == tok_c[0])),
        "argmax_gripper_match_rate": float(np.mean(tok_r[:, 6] == tok_c[:, 6])),
        "norm_action_max_ae": float(np.max(np.abs(nc - nr))),
        "norm_action_mean_ae": float(np.mean(np.abs(nc - nr))),
        "unnorm_action_max_ae": float(np.max(np.abs(uc - ur))),
        "unnorm_action_mean_ae": float(np.mean(np.abs(uc - ur))),
        "gripper_env_match_rate": float(np.mean(ec[:, 6] == er[:, 6])),
        "chunk_8x7_exact_match": bool(np.allclose(ec, er, atol=1e-6)),
        "chunk_8x7_max_ae": float(np.max(np.abs(ec - er))),
        "chunk_8x7_mean_ae": float(np.mean(np.abs(ec - er))),
    }


def collect_frozen_observations(model, tokenizer, preproc: PreprocEngines, stats: dict, device: torch.device) -> list[dict]:
    """Collect 30 real LIBERO-Long observations across all 10 tasks (early/mid/late on safe init 0)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    _orig_load = torch.load
    def _compat_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return _orig_load(*a, **kw)

    obs_bank = []
    for tid in range(10):
        task = suite.get_task(tid)
        torch.load = _compat_load
        try:
            inits = suite.get_task_init_states(tid)
        finally:
            torch.load = _orig_load
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            env.seed(0)
            env.reset()
            o = env.set_init_state(inits[0])
            # RLinf settling: 15 steps with zero action
            for _ in range(15):
                o, _, _, _ = env.step([0.0] * 7)
            frames = [(0, o["agentview_image"][::-1, ::-1].copy())]
            # Roll forward with greedy rlinf_official_bidi to capture genuine mid & late trajectory states
            step = 0
            while step < 264:
                raw_rgb = o["agentview_image"][::-1, ::-1].copy()
                res = run_variant_forward(model, tokenizer, preproc, raw_rgb, task.language, "rlinf_official_bidi", device)
                toks = res["act_logits"].argmax(-1) + LO
                _, _, env_chunk = decode_tokens_rlinf(toks, stats)
                done = False
                for k in range(NUM_CHUNKS):
                    o, _, d, _ = env.step(env_chunk[k].tolist())
                    step += 1
                    if env.check_success() or d:
                        done = True
                        break
                frames.append((step, o["agentview_image"][::-1, ::-1].copy()))
                if done:
                    break
            # Pick early (idx 0), mid (len//2), late (-1)
            pick_idxs = [0, max(1, len(frames) // 2), len(frames) - 1]
            labels = ["early", "mid", "late"]
            for stg, pi in zip(labels, pick_idxs):
                st_step, rgb = frames[pi]
                obs_bank.append({
                    "task_id": tid,
                    "task_name": task.name,
                    "language": task.language,
                    "init_id": 0,
                    "stage": stg,
                    "env_step": int(st_step),
                    "obs_sha256": sha256_bytes(rgb),
                    "raw_rgb256": rgb,
                })
            print(f"[ObsBank] T{tid}: collected {len(frames)} checkpoints -> picked steps {[frames[i][0] for i in pick_idxs]}", flush=True)
        finally:
            env.close()
    return obs_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--openvla-code-root", default="/home/sunjz/srpo_oft/work")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    for p in (args.openvla_code_root, str(Path(args.model_dir))):
        if p not in sys.path:
            sys.path.insert(0, p)

    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)

    # Import OpenVLAForActionPrediction from the model checkpoint or work/openvla
    try:
        from openvla.modeling_prismatic import OpenVLAConfig, OpenVLAForActionPrediction
    except ImportError:
        from configuration_prismatic import OpenVLAConfig
        from modeling_prismatic import OpenVLAForActionPrediction
    OpenVLAForActionPrediction._supports_sdpa = True

    model_dir = Path(args.model_dir)
    device = torch.device("cuda")
    cfg = OpenVLAConfig.from_pretrained(model_dir)
    ds_path = model_dir / "dataset_statistics.json"
    if ds_path.is_file():
        cfg.norm_stats.update(json.loads(ds_path.read_text()))
    cfg._attn_implementation = "sdpa"

    model, info = OpenVLAForActionPrediction.from_pretrained(
        model_dir,
        config=cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
        low_cpu_mem_usage=False,
    )
    print(f"[Load] {model_dir.name} loaded in {time.monotonic()-t0:.1f}s | info={info}", flush=True)
    model.eval().requires_grad_(False).to(device)
    unnorm_key = "libero_10_no_noops" if "libero_10_no_noops" in model.norm_stats else "libero_10"
    stats = model.get_action_stats(unnorm_key)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    preproc = PreprocEngines(model_dir, device)

    obs_bank = collect_frozen_observations(model, tokenizer, preproc, stats, device)

    variants = [
        "rlinf_official_bidi",
        "rlinf_official_causal",
        "rlinf_no_pad_bidi",
        "ours_no_crop_lanczos_bidi",
        "ours_current",
        "rlinf_keep_stop_bidi",
        "simplevla_keep_stop_bidi",
    ]
    per_obs = []
    agg = {v: [] for v in variants if v != "rlinf_official_bidi"}

    for idx, item in enumerate(obs_bank):
        outputs = {}
        for v in variants:
            outputs[v] = run_variant_forward(
                model, tokenizer, preproc, item["raw_rgb256"], item["language"], v, device
            )
        ref = outputs["rlinf_official_bidi"]
        row = {
            "obs_idx": idx,
            "task_id": item["task_id"],
            "task_name": item["task_name"],
            "init_id": item["init_id"],
            "stage": item["stage"],
            "env_step": item["env_step"],
            "obs_sha256": item["obs_sha256"],
            "comparisons_vs_rlinf_official_bidi": {},
        }
        for v in variants:
            if v == "rlinf_official_bidi":
                continue
            comp = compare_pair(ref, outputs[v], stats, cand_uses_ours_decode=(v == "ours_current"))
            row["comparisons_vs_rlinf_official_bidi"][v] = comp
            agg[v].append(comp)
        per_obs.append(row)

    summary = {
        "model_dir": str(model_dir),
        "n_observations": len(obs_bank),
        "tasks_covered": sorted({x["task_id"] for x in obs_bank}),
        "stages_covered": sorted({x["stage"] for x in obs_bank}),
        "loading_info": info,
        "reference_variant": "rlinf_official_bidi",
        "variants_summary": {},
    }
    for v, comps in agg.items():
        def mean_of(path_keys):
            vals = []
            for c in comps:
                cur = c
                for k in path_keys:
                    cur = cur[k]
                vals.append(float(cur))
            return float(np.mean(vals))

        def max_of(path_keys):
            vals = []
            for c in comps:
                cur = c
                for k in path_keys:
                    cur = cur[k]
                vals.append(float(cur))
            return float(np.max(vals))

        summary["variants_summary"][v] = {
            "pixel_values_max_ae": max_of(["pixel_values_max_ae"]),
            "pixel_values_mean_ae": mean_of(["pixel_values_mean_ae"]),
            "input_ids_exact_match_rate": mean_of(["input_ids_exact_match"]),
            "attention_mask_exact_match_rate": mean_of(["attention_mask_exact_match"]),
            "position_ids_exact_match_rate": mean_of(["position_ids_exact_match"]),
            "active_input_ids_exact_match_rate": mean_of(["active_input_ids_exact_match"]),
            "active_position_ids_exact_match_rate": mean_of(["active_position_ids_exact_match"]),
            "vision_out_max_ae": max_of(["vision_out_max_ae"]),
            "vision_out_mean_ae": mean_of(["vision_out_mean_ae"]),
            "projector_out_max_ae": max_of(["projector_out_max_ae"]),
            "projector_out_mean_ae": mean_of(["projector_out_mean_ae"]),
            "llm_hidden_max_ae": max_of(["llm_hidden_max_ae"]),
            "llm_hidden_mean_ae": mean_of(["llm_hidden_mean_ae"]),
            "logits_max_ae": max_of(["logits_max_ae"]),
            "logits_mean_ae": mean_of(["logits_mean_ae"]),
            "T1p0_kl_ref_to_cand": mean_of(["dist_T1p0", "kl_ref_to_cand"]),
            "T1p0_kl_cand_to_ref": mean_of(["dist_T1p0", "kl_cand_to_ref"]),
            "T1p0_tv": mean_of(["dist_T1p0", "tv"]),
            "T1p0_ent_ref": mean_of(["dist_T1p0", "ent_ref"]),
            "T1p0_ent_cand": mean_of(["dist_T1p0", "ent_cand"]),
            "T1p6_kl_ref_to_cand": mean_of(["dist_T1p6", "kl_ref_to_cand"]),
            "T1p6_kl_cand_to_ref": mean_of(["dist_T1p6", "kl_cand_to_ref"]),
            "T1p6_tv": mean_of(["dist_T1p6", "tv"]),
            "T1p6_ent_ref": mean_of(["dist_T1p6", "ent_ref"]),
            "T1p6_ent_cand": mean_of(["dist_T1p6", "ent_cand"]),
            "argmax_match_rate": mean_of(["argmax_match_rate"]),
            "argmax_step0_match_rate": mean_of(["argmax_step0_match_rate"]),
            "argmax_gripper_match_rate": mean_of(["argmax_gripper_match_rate"]),
            "norm_action_max_ae": max_of(["norm_action_max_ae"]),
            "norm_action_mean_ae": mean_of(["norm_action_mean_ae"]),
            "unnorm_action_max_ae": max_of(["unnorm_action_max_ae"]),
            "unnorm_action_mean_ae": mean_of(["unnorm_action_mean_ae"]),
            "gripper_env_match_rate": mean_of(["gripper_env_match_rate"]),
            "chunk_8x7_exact_match_rate": mean_of(["chunk_8x7_exact_match"]),
            "chunk_8x7_max_ae": max_of(["chunk_8x7_max_ae"]),
            "chunk_8x7_mean_ae": mean_of(["chunk_8x7_mean_ae"]),
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "parity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "parity_per_obs.json").write_text(json.dumps(per_obs, indent=2), encoding="utf-8")
    print("\n=== PHASE 0-C SUMMARY (vs rlinf_official_bidi) ===", flush=True)
    for v, s in summary["variants_summary"].items():
        print(
            f"  {v:28s} | pix_mae={s['pixel_values_mean_ae']:.4f} vis_mae={s['vision_out_mean_ae']:.4f} "
            f"hid_mae={s['llm_hidden_mean_ae']:.4f} log_mae={s['logits_mean_ae']:.4f} | "
            f"T1.6_KL={s['T1p6_kl_ref_to_cand']:.4f} TV={s['T1p6_tv']:.4f} | "
            f"argmax={100*s['argmax_match_rate']:.1f}% grip={100*s['gripper_env_match_rate']:.1f}% "
            f"ent(ref/cand)={s['T1p6_ent_ref']:.3f}/{s['T1p6_ent_cand']:.3f}",
            flush=True,
        )
    print(f"Total elapsed: {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
