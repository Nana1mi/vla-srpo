"""Unified On-Policy RL + Routed Distillation Engine v2 for LIBERO-Long (OpenVLA-OFT Discrete 8-Chunk).

Preserves Phase 2A (`libero10_srpo_opd.py`) untouched; introduces all Phase 2A audit fixes:
  1. Strict Equal-Budget Temporal Routing (`stall_entropy`, `stall_random` w/o replacement, `stall_uniform`):
     All three share identical success/failure routing, dead-tail trimming, per-trajectory K_i,
     `fail_grpo_weight`, and trajectory-length normalization — varying ONLY which K_i chunks are queried.
  2. Valid Action Mask (`valid_action_mask [M, 8, 7]`): Masks unexecuted tail steps of final chunk
     from loss, KL, clip_frac, and OPD advantage statistics.
  3. Pre-Step KL Early Stop (zero 1-step lag): Checks `mb_kl > kl_stop` BEFORE `optimizer.step()`,
     discarding the overshooting update and recording `skipped_mb_kl`.
  4. Every-Round Step-0 Ratio Audit: Computes `step0_ratio_max_err` on EVERY round before step 0,
     recording `None` (JSON `null`) whenever `opt_steps == 0` (never silently `0.0`).
  5. Fixed-Size Rollout Sub-Batching (`--rollout-micro-batch`): Eliminates `B=8 vs B=4` BF16 kernel
     drift between rollout and Phase 3 training, plus optional `--recompute-old-lp` diagnostic.
  6. True Student-Teacher 256-bin Categorical Reverse-KL / Forward-KL Diagnostic on fixed validation
     states (with `diag_teacher_chunks` tracked strictly separately from training `cum_teacher_chunks`).
  7. Pluggable OPD Loss (`sampled_ppo`, `exact_rkl`, `exact_fkl`) & Independent Val/Test Split
     (`--eval-inits 30-39 --test-inits 40-49`, reporting final checkpoint & last-3-eval mean).
  8. Built-in CPU `--unit-test-routing` verifying exact budget parity across all temporal selectors.
"""
import argparse
import csv
import gc
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

for candidate in (
    Path('v2'),
    Path('work'),
    Path('native'),
    Path('native/deps'),
    Path(__file__).resolve().parent,
):
    if candidate.exists():
        sp = str(candidate.resolve())
        if sp not in sys.path:
            sys.path.insert(0, sp)

import numpy as np

LO, HI = 31744, 32000
ACTION_DIM = 7
NUM_CHUNKS = 8
N_ACT_TOKENS = ACTION_DIM * NUM_CHUNKS  # 56
DUMMY = [0.0] * 6 + [-1.0]
WAIT_STEPS = 10
MAX_STEPS = 520


@dataclass
class Trajectory:
    task_id: int
    init_id: int
    group_id: int
    instruction: str
    imgs: list[np.ndarray]          # M x [224, 224, 3] uint8
    token_ids: np.ndarray           # [M, 8, 7] int64
    old_log_probs: np.ndarray       # [M, 8, 7] float32
    valid_mask: np.ndarray          # [M, 8, 7] bool (True for actually executed env steps!)
    student_ent: np.ndarray         # [M] float32
    vis_diff: np.ndarray            # [M] float32
    act_disp: np.ndarray            # [M] float32
    reward: float                   # 0.0 or 1.0
    env_steps: int


def parse_int_list(spec: str) -> list[int]:
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def select_temporal_chunks(
    traj: Trajectory,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    strategy: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Level-2 Pre-Query Temporal Frame Selection on a failed trajectory (ZERO teacher queries used).

    All three equal-budget strategies (`stall_entropy`, `stall_random`, `stall_uniform`) select
    EXACTLY `k_keep = min(active_end, max(min_chunks_per_fail, ceil(active_end * frame_keep_frac)))`
    chunks from the exact same non-stalled active prefix `[0, active_end)`.
    """
    M = len(traj.imgs)
    mask = np.zeros(M, dtype=bool)
    if M == 0:
        return mask

    # Step 1: Trim stagnant dead-tail chunks from the end of a timed-out failure trajectory
    active_end = M
    while active_end > max(min_chunks_per_fail, 4) and traj.vis_diff[active_end - 1] < stall_vis_thresh:
        active_end -= 1

    active_idx = np.arange(active_end)
    k_keep = max(min_chunks_per_fail, int(math.ceil(len(active_idx) * frame_keep_frac)))
    k_keep = min(k_keep, len(active_idx))

    if strategy == 'stall_only':
        mask[:active_end] = True
    elif strategy == 'stall_entropy':
        scores = traj.student_ent[active_idx]
        top = active_idx[np.argsort(scores, kind='mergesort')[-k_keep:]]
        mask[top] = True
    elif strategy == 'stall_random':
        chosen = rng.choice(active_idx, size=k_keep, replace=False)
        mask[chosen] = True
    elif strategy == 'stall_uniform':
        if k_keep == 1:
            chosen = np.array([0], dtype=int)
        else:
            chosen = np.linspace(0, active_end - 1, k_keep).round().astype(int)
        assert len(np.unique(chosen)) == k_keep, f'Uniform collision: active_end={active_end}, k_keep={k_keep}'
        mask[chosen] = True
    else:
        raise ValueError(f'Unknown temporal strategy: {strategy}')
    return mask


def compute_routing_masks(
    trajs: list[Trajectory],
    mode: str,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    temporal_strategy: str,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Determines exact boolean teacher query masks strictly BEFORE loading Teacher."""
    query_masks: list[np.ndarray] = []
    for tr in trajs:
        M = len(tr.imgs)
        if mode == 'grpo':
            qm = np.zeros(M, dtype=bool)
        elif mode in ('full_opd', 'grpo_full_opd'):
            qm = np.ones(M, dtype=bool)
        elif mode in ('hard_routing', 'grpo_fail_opd'):
            qm = np.ones(M, dtype=bool) if tr.reward < 0.5 else np.zeros(M, dtype=bool)
        elif mode == 'temporal_frame_routing':
            if tr.reward >= 0.5:
                qm = np.zeros(M, dtype=bool)
            else:
                qm = select_temporal_chunks(
                    tr,
                    frame_keep_frac=frame_keep_frac,
                    stall_vis_thresh=stall_vis_thresh,
                    min_chunks_per_fail=min_chunks_per_fail,
                    strategy=temporal_strategy,
                    rng=rng,
                )
        else:
            raise ValueError(f'Unknown mode: {mode}')
        query_masks.append(qm)
    return query_masks


def unit_test_routing():
    """CPU-only verification of strict equal-budget routing across stall_entropy, stall_random, stall_uniform."""
    print('=== UNIT TEST: STRICT EQUAL-BUDGET ROUTING & VALID MASK VERIFICATION ===')
    rng_data = np.random.default_rng(123)
    trajs = []
    # Group 0: 2 successes (30 chunks, last chunk only 3/8 executed!) + 6 failures (65 chunks, 10 stalled tail chunks)
    for i in range(8):
        is_succ = i < 2
        M = 30 if is_succ else 65
        imgs = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(M)]
        toks = rng_data.integers(LO, HI, size=(M, 8, 7), dtype=np.int64)
        lps = -rng_data.random((M, 8, 7), dtype=np.float32)
        vm = np.ones((M, 8, 7), dtype=bool)
        if is_succ:
            vm[-1, 3:, :] = False  # Only 3 of 8 actions executed in final chunk!
        ent = rng_data.random(M).astype(np.float32)
        vd = np.full(M, 5.0, dtype=np.float32)
        if not is_succ:
            vd[-10:] = 0.5  # 10 dead-tail stalled chunks (< 1.5 threshold)
        trajs.append(Trajectory(
            task_id=5, init_id=12, group_id=0, instruction='test',
            imgs=imgs, token_ids=toks, old_log_probs=lps, valid_mask=vm,
            student_ent=ent, vis_diff=vd, act_disp=np.ones(M, dtype=np.float32),
            reward=1.0 if is_succ else 0.0, env_steps=(29 * 8 + 3) if is_succ else 520,
        ))

    # Compare all 3 equal-budget temporal strategies
    results = {}
    for strat in ('stall_entropy', 'stall_random', 'stall_uniform'):
        qms = compute_routing_masks(
            trajs, mode='temporal_frame_routing', frame_keep_frac=0.4,
            stall_vis_thresh=1.5, min_chunks_per_fail=4, temporal_strategy=strat,
            rng=np.random.default_rng(42),
        )
        per_traj_k = [int(m.sum()) for m in qms]
        succ_q = sum(int(qms[i].sum()) for i in range(8) if trajs[i].reward >= 0.5)
        fail_q = sum(int(qms[i].sum()) for i in range(8) if trajs[i].reward < 0.5)
        tail_q = sum(int(qms[i][-10:].sum()) for i in range(8) if trajs[i].reward < 0.5)
        results[strat] = (per_traj_k, succ_q, fail_q, tail_q, qms)
        print(f'  [{strat:14s}] total_q={succ_q+fail_q:3d}/450  succ_q={succ_q}  fail_q={fail_q:3d}  stalled_tail_q={tail_q}  per_traj_K={per_traj_k}')

    # Strict assertions
    k_ent, sq_ent, fq_ent, tq_ent, qm_ent = results['stall_entropy']
    k_rnd, sq_rnd, fq_rnd, tq_rnd, qm_rnd = results['stall_random']
    k_uni, sq_uni, fq_uni, tq_uni, qm_uni = results['stall_uniform']
    assert k_ent == k_rnd == k_uni, f'Per-traj K mismatch: {k_ent} vs {k_rnd} vs {k_uni}'
    assert sq_ent == sq_rnd == sq_uni == 0, 'Success trajectories queried!'
    assert tq_ent == tq_rnd == tq_uni == 0, 'Stalled dead-tail chunks queried!'
    assert fq_ent == fq_rnd == fq_uni == 6 * int(math.ceil(55 * 0.4)), 'Unexpected K_i formula!'
    # Ensure they actually pick DIFFERENT subsets of chunks
    assert not all(np.array_equal(a, b) for a, b in zip(qm_ent, qm_rnd)), 'Entropy == Random!'
    assert not all(np.array_equal(a, b) for a, b in zip(qm_ent, qm_uni)), 'Entropy == Uniform!'
    # Check valid_mask counts on final chunk of success traj
    assert int(trajs[0].valid_mask[-1].sum()) == 3 * 7 and int(trajs[0].valid_mask.sum()) == (29 * 8 + 3) * 7
    print('ALL ROUTING BUDGET PARITY & VALID MASK ASSERTIONS PASSED!')


# Lazy-load heavy torch/transformers/peft imports so --unit-test-routing runs anywhere cleanly
def _import_runtime():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import LlamaTokenizerFast
    from openvla.modeling_prismatic import OpenVLAConfig, OpenVLAForActionPrediction

    OpenVLAForActionPrediction._supports_sdpa = True
    return torch, F, Image, LoraConfig, PeftModel, get_peft_model, LlamaTokenizerFast, OpenVLAConfig, OpenVLAForActionPrediction


def decode_action_tokens(token_ids: np.ndarray, stats: dict) -> np.ndarray:
    bins = np.linspace(-1.0, 1.0, 256)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    disc = np.clip(32000 - token_ids - 1, 0, len(bin_centers) - 1)
    norm = bin_centers[disc]
    low = np.asarray(stats['q01'], dtype=np.float64)
    high = np.asarray(stats['q99'], dtype=np.float64)
    mask = np.asarray(stats['mask'], dtype=bool)
    return np.where(mask, low + 0.5 * (norm + 1.0) * (high - low), norm)


def libero_env_action(raw_action: np.ndarray) -> np.ndarray:
    a = raw_action.astype(np.float64).copy()
    a[..., 6] = np.where(a[..., 6] > 0.5, -1.0, 1.0)
    return a


def obs_to_rgb224(obs: dict, jpeg_roundtrip: bool = False) -> np.ndarray:
    from PIL import Image

    img = obs['agentview_image'][::-1, ::-1]
    if jpeg_roundtrip:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, 'JPEG', quality=95)
        buf.seek(0)
        return np.asarray(Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS))
    return np.asarray(Image.fromarray(img).resize((224, 224), Image.Resampling.LANCZOS))


def make_libero10_envs(task_id: int, init_ids: list[int], resolution: int = 256):
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()['libero_10']()
    task = suite.get_task(task_id)
    _orig_torch_load = torch.load

    def _compat_load(*a, **kw):
        kw.setdefault('weights_only', False)
        return _orig_torch_load(*a, **kw)

    torch.load = _compat_load
    try:
        inits = suite.get_task_init_states(task_id)
    finally:
        torch.load = _orig_torch_load

    bddl = os.path.join(get_libero_path('bddl_files'), task.problem_folder, task.bddl_file)
    envs, obs_list = [], []
    for iid in init_ids:
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(inits[iid % len(inits)])
        for _ in range(WAIT_STEPS):
            obs, _, _, _ = env.step(DUMMY)
        envs.append(env)
        obs_list.append(obs)
    return task.language, envs, obs_list


def _patch_bidirectional_llama(model) -> int:
    n_patched = 0
    for layer in model.language_model.model.layers:
        if hasattr(layer, 'self_attn'):
            layer.self_attn.is_causal = False
            n_patched += 1
    assert n_patched == len(model.language_model.model.layers) and n_patched == 32
    return n_patched


class OpenVLAOFTModelWrapper:
    def __init__(
        self,
        model_dir: str,
        is_student: bool,
        device: str = 'cuda',
        lora_rank: int = 32,
        lora_alpha: int = 16,
        lora_init_path: Optional[str] = None,
        grad_ckpt: bool = True,
    ):
        torch, F, _, LoraConfig, PeftModel, get_peft_model, LlamaTokenizerFast, OpenVLAConfig, OpenVLAForActionPrediction = _import_runtime()
        self.torch = torch
        self.F = F
        t0 = time.monotonic()
        self.model_dir = str(model_dir)
        self.is_student = is_student
        self.device = torch.device(device)

        root = Path(model_dir)
        cfg = OpenVLAConfig.from_pretrained(root)
        ds_path = root / 'dataset_statistics.json'
        if ds_path.is_file():
            cfg.norm_stats.update(json.loads(ds_path.read_text()))
        cfg._attn_implementation = 'sdpa'

        base_model, info = OpenVLAForActionPrediction.from_pretrained(
            root, config=cfg, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            output_loading_info=True, low_cpu_mem_usage=False,
        )
        assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'], f'Load error: {info}'
        bad_unexp = [k for k in info['unexpected_keys'] if not k.startswith('value_head.')]
        assert not bad_unexp, f'Unexpected keys: {bad_unexp}'
        _patch_bidirectional_llama(base_model)

        unnorm_key = 'libero_10_no_noops' if 'libero_10_no_noops' in base_model.norm_stats else 'libero_10'
        self.stats = base_model.get_action_stats(unnorm_key)
        self.tokenizer = LlamaTokenizerFast.from_pretrained(root)
        pre = json.loads((root / 'preprocessor_config.json').read_text())

        if is_student:
            if lora_init_path:
                self.model = PeftModel.from_pretrained(base_model, lora_init_path, is_trainable=True)
            else:
                lora_cfg = LoraConfig(
                    r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0,
                    target_modules='all-linear', init_lora_weights='gaussian',
                )
                self.model = get_peft_model(base_model, lora_cfg)
            self.base = self.model.base_model.model
            _patch_bidirectional_llama(self.base)
            self.n_lora_modules = sum(1 for _, m in self.model.named_modules() if hasattr(m, 'lora_A'))
            self.n_trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            if grad_ckpt:
                self.base.language_model.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={'use_reentrant': False}
                )
                self.base.language_model.config.use_cache = False
            self.model.eval()
        else:
            self.model = base_model
            self.base = base_model
            self.model.eval().requires_grad_(False)
            self.n_lora_modules = 0
            self.n_trainable_params = 0

        norm = pre['tvf_normalize_params']
        self.norm_mean_cpu = torch.tensor([d['mean'] for d in norm], dtype=torch.float32).view(1, 2, 3, 1, 1)
        self.norm_std_cpu = torch.tensor([d['std'] for d in norm], dtype=torch.float32).view(1, 2, 3, 1, 1)
        lin = torch.linspace(-(0.9 ** 0.5), 0.9 ** 0.5, 224)
        self.grid_cpu = torch.stack(torch.meshgrid(lin, lin, indexing='xy'), -1)[None]
        self._on_gpu = False
        self.norm_mean = self.norm_std = self.grid = None
        self.prompt_cache = {}
        role = 'Student(LoRA)' if is_student else 'Teacher(Frozen)'
        print(f'[{role}] loaded {model_dir} in {time.monotonic() - t0:.1f}s (lora={self.n_lora_modules}, trainable={self.n_trainable_params:,})', flush=True)

    def to_gpu(self):
        if not self._on_gpu:
            self.model.to(self.device)
            self.norm_mean = self.norm_mean_cpu.to(self.device)
            self.norm_std = self.norm_std_cpu.to(self.device)
            self.grid = self.grid_cpu.to(self.device)
            self._on_gpu = True

    def to_cpu(self):
        if self._on_gpu:
            self.model.to('cpu')
            self.norm_mean = self.norm_std = self.grid = None
            self._on_gpu = False
            gc.collect()
            self.torch.cuda.empty_cache()

    def encode_prompt_cpu(self, instruction: str):
        if instruction not in self.prompt_cache:
            ids = self.tokenizer(
                f'In: What action should the robot take to {instruction.lower()}?\nOut: ',
                return_tensors='pt',
            ).input_ids
            assert int(ids[0, 0]) == 1
            if int(ids[0, -1]) != 29871:
                ids = self.torch.cat((ids, ids.new_tensor([[29871]])), dim=1)
            self.prompt_cache[instruction] = ids
        return self.prompt_cache[instruction]

    def preprocess_imgs(self, imgs_u8: list[np.ndarray]):
        x = self.torch.as_tensor(np.stack(imgs_u8), device=self.device).float().permute(0, 3, 1, 2)
        crop = self.F.grid_sample(x, self.grid.expand(len(x), -1, -1, -1), align_corners=True).round() / 255.0
        return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

    def forward_chunk_logits(self, imgs_u8: list[np.ndarray], prompt_ids_cpu, fixed_batch_size: int = 0):
        assert self._on_gpu
        torch = self.torch
        orig_B = len(imgs_u8)
        if fixed_batch_size > 0:
            if orig_B > fixed_batch_size:
                parts = [
                    self.forward_chunk_logits(imgs_u8[s:s + fixed_batch_size], prompt_ids_cpu, fixed_batch_size=fixed_batch_size)
                    for s in range(0, orig_B, fixed_batch_size)
                ]
                return torch.cat(parts, dim=0)
            if orig_B < fixed_batch_size:
                imgs_u8 = list(imgs_u8) + [imgs_u8[-1]] * (fixed_batch_size - orig_B)
        B = len(imgs_u8)
        pix = self.preprocess_imgs(imgs_u8)
        p_ids = prompt_ids_cpu.to(self.device).expand(B, -1)
        n_prompt_tokens = p_ids.shape[1] - 1

        lm = self.base.language_model
        text_emb = lm.model.embed_tokens(p_ids)
        vision_emb = self.base.projector(self.base.vision_backbone(pix))
        n_patches = vision_emb.shape[1]
        zero_act_emb = torch.zeros((B, N_ACT_TOKENS, text_emb.shape[-1]), device=self.device, dtype=text_emb.dtype)
        mm_emb = torch.cat([text_emb[:, :1], vision_emb, text_emb[:, 1:], zero_act_emb], dim=1)
        if torch.is_grad_enabled() and not mm_emb.requires_grad:
            mm_emb.requires_grad_(True)

        S = mm_emb.shape[1]
        bidi_mask = torch.zeros((B, 1, S, S), device=self.device, dtype=mm_emb.dtype)
        pos_ids = torch.arange(S, device=self.device).unsqueeze(0).expand(B, -1)
        out = lm.model(inputs_embeds=mm_emb, attention_mask=bidi_mask, position_ids=pos_ids, use_cache=False, return_dict=True)
        start = n_patches + n_prompt_tokens
        act_hidden = out.last_hidden_state[:, start:start + N_ACT_TOKENS, :]
        act_logits = lm.lm_head(act_hidden).float()[:, :, LO:HI]
        return act_logits.view(B, NUM_CHUNKS, ACTION_DIM, 256)[:orig_B]

    def sample_chunk_batch(self, imgs_u8: list[np.ndarray], prompt_ids_cpu, temp: float, rng: Optional[np.random.Generator] = None, sub_batch: int = 0):
        torch = self.torch
        with torch.no_grad():
            logits = self.forward_chunk_logits(imgs_u8, prompt_ids_cpu, fixed_batch_size=sub_batch)
            B = logits.shape[0]
            t_val = float(temp)
            if t_val == 0.0:
                lp_all = logits.log_softmax(dim=-1)
                idx = logits.argmax(dim=-1)
                taken_lp = lp_all.gather(-1, idx[..., None]).squeeze(-1)
                ent = -(lp_all.exp() * lp_all).sum(dim=-1).mean(dim=(1, 2))
            else:
                lp_all = (logits / t_val).log_softmax(dim=-1)
                probs = lp_all.exp()
                flat_p = probs.reshape(-1, 256)
                if rng is not None:
                    u = torch.as_tensor(rng.random(flat_p.shape[0]), device=self.device, dtype=torch.float32)[:, None]
                    idx = (flat_p.cumsum(-1) < u).sum(-1).clamp_max(255).view(B, NUM_CHUNKS, ACTION_DIM)
                else:
                    idx = torch.multinomial(flat_p, num_samples=1).squeeze(-1).view(B, NUM_CHUNKS, ACTION_DIM)
                taken_lp = lp_all.gather(-1, idx[..., None]).squeeze(-1)
                ent = -(probs * lp_all).sum(dim=-1).mean(dim=(1, 2))
            toks = (idx + LO).cpu().numpy().astype(np.int64)
            raw_act = decode_action_tokens(toks.reshape(-1, ACTION_DIM), self.stats).reshape(B, NUM_CHUNKS, ACTION_DIM)
            env_act = libero_env_action(raw_act)
            return env_act, toks, taken_lp.cpu().numpy().astype(np.float32), ent.cpu().numpy().astype(np.float32)

    def score_chunks_full(self, imgs_u8: list[np.ndarray], prompt_ids_cpu, token_ids: np.ndarray, temp: float, batch_size: int = 16, return_logprobs_all: bool = False):
        torch = self.torch
        N = len(imgs_u8)
        out_lp = np.empty((N, NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
        out_ent = np.empty((N,), dtype=np.float32)
        out_all = np.empty((N, NUM_CHUNKS, ACTION_DIM, 256), dtype=np.float16) if return_logprobs_all else None
        t_val = max(float(temp), 1e-6)
        with torch.no_grad():
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                logits = self.forward_chunk_logits(imgs_u8[s:e], prompt_ids_cpu, fixed_batch_size=batch_size)
                lp_all = (logits / t_val).log_softmax(dim=-1)
                idx = torch.as_tensor(token_ids[s:e] - LO, device=self.device, dtype=torch.long)[..., None]
                out_lp[s:e] = lp_all.gather(-1, idx).squeeze(-1).cpu().numpy()
                out_ent[s:e] = (-(lp_all.exp() * lp_all).sum(dim=-1).mean(dim=(1, 2))).cpu().numpy()
                if return_logprobs_all:
                    out_all[s:e] = lp_all.half().cpu().numpy()
        return out_lp, out_ent, out_all


def rollout_group(
    student: OpenVLAOFTModelWrapper,
    task_id: int,
    init_id: int,
    group_id: int,
    group_size: int,
    temp: float,
    rng: np.random.Generator,
    rollout_sub_batch: int = 4,
) -> list[Trajectory]:
    instruction, envs, obs_list = make_libero10_envs(task_id, [init_id] * group_size)
    prompt_ids_cpu = student.encode_prompt_cpu(instruction)

    imgs_acc = [[] for _ in range(group_size)]
    toks_acc = [[] for _ in range(group_size)]
    lps_acc = [[] for _ in range(group_size)]
    vm_acc = [[] for _ in range(group_size)]
    ents_acc = [[] for _ in range(group_size)]
    vdiff_acc = [[] for _ in range(group_size)]
    adisp_acc = [[] for _ in range(group_size)]
    prev_img = [None] * group_size
    done = [False] * group_size
    succ = [False] * group_size
    steps = [0] * group_size

    try:
        while any(not d for d in done):
            active = [i for i, d in enumerate(done) if not d]
            batch_imgs = [obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
            env_acts, toks, lps, ents = student.sample_chunk_batch(
                batch_imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=rollout_sub_batch,
            )
            for bi, i in enumerate(active):
                cur_img = batch_imgs[bi]
                vd = 255.0 if prev_img[i] is None else float(np.abs(cur_img.astype(np.float32) - prev_img[i].astype(np.float32)).mean())
                prev_img[i] = cur_img
                act_seq = env_acts[bi]
                disp = float(np.linalg.norm(act_seq[:, :3], axis=-1).mean())

                executed_k = 0
                for k in range(NUM_CHUNKS):
                    if done[i] or steps[i] >= MAX_STEPS:
                        done[i] = True
                        break
                    obs_list[i], _, env_done, _ = envs[i].step(act_seq[k].tolist())
                    steps[i] += 1
                    executed_k += 1
                    if envs[i].check_success():
                        succ[i] = True
                        done[i] = True
                        break
                    elif env_done or steps[i] >= MAX_STEPS:
                        done[i] = True
                        break
                if steps[i] >= MAX_STEPS:
                    done[i] = True

                vm = np.zeros((NUM_CHUNKS, ACTION_DIM), dtype=bool)
                vm[:executed_k, :] = True

                imgs_acc[i].append(cur_img)
                toks_acc[i].append(toks[bi])
                lps_acc[i].append(lps[bi])
                vm_acc[i].append(vm)
                ents_acc[i].append(float(ents[bi]))
                vdiff_acc[i].append(vd)
                adisp_acc[i].append(disp)
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass

    return [
        Trajectory(
            task_id=task_id, init_id=init_id, group_id=group_id, instruction=instruction,
            imgs=imgs_acc[i],
            token_ids=np.stack(toks_acc[i], axis=0),
            old_log_probs=np.stack(lps_acc[i], axis=0),
            valid_mask=np.stack(vm_acc[i], axis=0),
            student_ent=np.asarray(ents_acc[i], dtype=np.float32),
            vis_diff=np.asarray(vdiff_acc[i], dtype=np.float32),
            act_disp=np.asarray(adisp_acc[i], dtype=np.float32),
            reward=1.0 if succ[i] else 0.0,
            env_steps=steps[i],
        )
        for i in range(group_size)
    ]


def eval_student(student: OpenVLAOFTModelWrapper, tasks: list[int], eval_inits: list[int], temp: float, batch_size: int = 10, seed: int = 12345, fixed_sub_batch: int = 4) -> dict:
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
        for s in range(0, len(eval_inits), batch_size):
            sub = eval_inits[s:s + batch_size]
            instruction, envs, obs_list = make_libero10_envs(tid, sub)
            prompt_ids_cpu = student.encode_prompt_cpu(instruction)
            n = len(sub)
            done = [False] * n
            succ = [False] * n
            st = [0] * n
            try:
                while any(not d for d in done):
                    active = [i for i, d in enumerate(done) if not d]
                    imgs = [obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                    env_acts, _, _, _ = student.sample_chunk_batch(imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=fixed_sub_batch)
                    for bi, i in enumerate(active):
                        for k in range(NUM_CHUNKS):
                            if done[i] or st[i] >= MAX_STEPS:
                                done[i] = True
                                break
                            obs_list[i], _, env_done, _ = envs[i].step(env_acts[bi, k].tolist())
                            st[i] += 1
                            if envs[i].check_success():
                                succ[i] = True
                                done[i] = True
                                break
                            elif env_done or st[i] >= MAX_STEPS:
                                done[i] = True
                                break
                        if st[i] >= MAX_STEPS:
                            done[i] = True
            finally:
                for env in envs:
                    try:
                        env.close()
                    except Exception:
                        pass
            for loc_i, iid in enumerate(sub):
                per_init_ok[int(iid)] = int(succ[loc_i])
            ok_t += sum(succ)
            steps_t.extend(st)
        per_task[tid] = {'ok': ok_t, 'n': len(eval_inits), 'sr': ok_t / max(len(eval_inits), 1), 'mean_steps': float(np.mean(steps_t)), 'per_init': per_init_ok}
        total_ok += ok_t
        total_n += len(eval_inits)

    return {'temp': temp, 'ok': total_ok, 'n': total_n, 'sr': total_ok / max(total_n, 1), 'per_task': per_task, 'wall_sec': time.monotonic() - t0}


def build_training_batch(
    trajs: list[Trajectory],
    mode: str,
    teacher: Optional[OpenVLAOFTModelWrapper],
    teacher_temp: float,
    lam_opd: float,
    opd_clip: float,
    opd_loss: str,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    temporal_strategy: str,
    fail_grpo_weight: float,
    rng: np.random.Generator,
    teacher_batch_size: int = 16,
) -> tuple[list[dict], dict]:
    # 1. Group-First GRPO advantage BEFORE routing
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

    # 2. Pre-Query Routing Masks
    query_masks = compute_routing_masks(
        trajs, mode=mode, frame_keep_frac=frame_keep_frac,
        stall_vis_thresh=stall_vis_thresh, min_chunks_per_fail=min_chunks_per_fail,
        temporal_strategy=temporal_strategy, rng=rng,
    )
    total_chunks = sum(len(tr.imgs) for tr in trajs)
    total_fail_chunks = sum(len(tr.imgs) for tr in trajs if tr.reward < 0.5)
    total_succ_chunks = total_chunks - total_fail_chunks
    n_query_chunks = int(sum(int(m.sum()) for m in query_masks))
    n_query_trajs = int(sum(1 for m in query_masks if m.any()))
    need_full_dist = opd_loss in ('exact_rkl', 'exact_fkl')

    # 3. Phase 2 Offloaded Teacher Scoring ONLY on queried chunks
    opd_adv_list: list[Optional[np.ndarray]] = [None] * len(trajs)
    tea_lp_all_map: dict[tuple[int, int], np.ndarray] = {}
    teacher_gpu_sec = 0.0
    raw_opd_vals, teacher_ents = [], []

    if n_query_chunks > 0:
        assert teacher is not None
        teacher.to_gpu()
        t_tea_0 = time.monotonic()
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
                q_imgs, p_cpu, q_toks, temp=teacher_temp, batch_size=teacher_batch_size, return_logprobs_all=need_full_dist,
            )
            teacher_ents.append(t_ents)
            for k_idx, (ti, m) in enumerate(pairs):
                raw_diff = t_lps[k_idx] - trajs[ti].old_log_probs[m]
                vm = trajs[ti].valid_mask[m]
                if vm.any():
                    raw_opd_vals.append(raw_diff[vm])
                opd_adv_list[ti][m] = np.clip(raw_diff, -opd_clip, opd_clip)
                if need_full_dist:
                    tea_lp_all_map[(ti, m)] = t_all[k_idx]

        teacher_gpu_sec = time.monotonic() - t_tea_0
        teacher.to_cpu()

    # 4. Assemble active chunk samples with strict trajectory-level length normalization
    per_traj_chunks: list[list[dict]] = []
    n_grpo_chunks = n_opd_chunks = 0

    for ti, tr in enumerate(trajs):
        M = len(tr.imgs)
        qm = query_masks[ti]
        g_adv = float(grpo_adv[ti])
        t_items = []
        for m in range(M):
            has_opd = bool(qm[m])
            if mode == 'grpo':
                use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
            elif mode == 'full_opd':
                use_g, use_o, gw = False, has_opd, 0.0
            elif mode == 'grpo_full_opd':
                use_g, use_o, gw = abs(g_adv) > 1e-8, has_opd, 1.0
            elif mode == 'hard_routing':
                if tr.reward >= 0.5:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
                else:
                    use_g, use_o, gw = False, has_opd, 0.0
            elif mode == 'grpo_fail_opd':
                if tr.reward >= 0.5:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
                else:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, has_opd, 1.0
            elif mode == 'temporal_frame_routing':
                if tr.reward >= 0.5:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
                else:
                    use_g = (abs(g_adv) > 1e-8) and (fail_grpo_weight > 0.0)
                    use_o = has_opd
                    gw = fail_grpo_weight
            else:
                raise ValueError(mode)

            if not (use_g or use_o):
                continue

            adv_pg = np.zeros((NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
            if use_g:
                adv_pg += gw * g_adv
                n_grpo_chunks += 1
            if use_o:
                n_opd_chunks += 1
                if opd_loss == 'sampled_ppo':
                    adv_pg += lam_opd * opd_adv_list[ti][m]

            t_items.append({
                'img': tr.imgs[m],
                'instruction': tr.instruction,
                'token_ids': tr.token_ids[m],
                'old_log_probs': tr.old_log_probs[m],
                'valid_mask': tr.valid_mask[m],
                'adv_pg': adv_pg,
                'has_pg': use_g or (use_o and opd_loss == 'sampled_ppo'),
                'has_exact_opd': use_o and need_full_dist,
                'tea_lp_all': tea_lp_all_map.get((ti, m), None),
                'reward': tr.reward,
            })
        if t_items:
            per_traj_chunks.append(t_items)

    samples = []
    n_active_trajs = len(per_traj_chunks)
    for t_items in per_traj_chunks:
        w = 1.0 / (n_active_trajs * len(t_items))
        for it in t_items:
            it['weight'] = w
            samples.append(it)

    if raw_opd_vals:
        raw_cat = np.concatenate(raw_opd_vals)
        opd_stats = {
            'opd_raw_mean': float(raw_cat.mean()),
            'opd_raw_std': float(raw_cat.std()),
            'opd_raw_p05': float(np.percentile(raw_cat, 5)),
            'opd_raw_p50': float(np.percentile(raw_cat, 50)),
            'opd_raw_p95': float(np.percentile(raw_cat, 95)),
            'opd_pos_frac': float((raw_cat > 0).mean()),
            'opd_clip_frac': float((np.abs(raw_cat) >= opd_clip).mean()),
            'teacher_ent_mean': float(np.concatenate(teacher_ents).mean()),
        }
    else:
        opd_stats = {
            'opd_raw_mean': 0.0, 'opd_raw_std': 0.0, 'opd_raw_p05': 0.0, 'opd_raw_p50': 0.0,
            'opd_raw_p95': 0.0, 'opd_pos_frac': 0.0, 'opd_clip_frac': 0.0, 'teacher_ent_mean': 0.0,
        }

    stats = {
        'n_trajs': len(trajs),
        'n_succ': int(sum(tr.reward >= 0.5 for tr in trajs)),
        'n_fail': int(sum(tr.reward < 0.5 for tr in trajs)),
        'rollout_sr': float(np.mean([tr.reward for tr in trajs])),
        'env_steps': int(sum(tr.env_steps for tr in trajs)),
        'total_chunks': total_chunks,
        'succ_chunks': total_succ_chunks,
        'fail_chunks': total_fail_chunks,
        'n_all_succ_groups': n_all_succ,
        'n_mixed_groups': n_mixed,
        'n_all_fail_groups': n_all_fail,
        'teacher_query_chunks': n_query_chunks,
        'teacher_query_trajs': n_query_trajs,
        'teacher_query_frac': n_query_chunks / max(total_chunks, 1),
        'teacher_saving_pct': 100.0 * (1.0 - n_query_chunks / max(total_chunks, 1)),
        'teacher_gpu_sec': teacher_gpu_sec,
        'n_active_trajs': n_active_trajs,
        'n_active_chunks': len(samples),
        'n_grpo_chunks': n_grpo_chunks,
        'n_opd_chunks': n_opd_chunks,
        'student_ent_mean': float(np.mean([tr.student_ent.mean() for tr in trajs])),
        **opd_stats,
    }
    return samples, stats


def ppo_update_round(
    student: OpenVLAOFTModelWrapper,
    optimizer,
    samples: list[dict],
    train_temp: float,
    opd_loss: str,
    lam_opd: float,
    ppo_epochs: int,
    opt_steps_per_epoch: int,
    micro_batch_size: int,
    clip_low: float,
    clip_high: float,
    kl_stop: float,
    grad_clip: float,
    rng: np.random.Generator,
    recompute_old_lp: bool = False,
) -> dict:
    """Phase 3: Reload Student to GPU and run clipped PPO/GRPO + optional exact KL updates.

    Fixes:
      - Valid action mask applied to loss, KL, clip_frac, and step-0 ratio.
      - Pre-step KL early stop (zero 1-step lag!): checks `mb_kl > kl_stop` BEFORE `optimizer.step()`.
      - Checks `step0_ratio_max_err` on EVERY round before step 0 (`None` when `opt_steps == 0`).
    """
    torch = student.torch
    if not samples:
        return {
            'opt_steps': 0, 'loss': 0.0, 'approx_kl': 0.0, 'max_kl': 0.0, 'skipped_mb_kl': None,
            'clip_frac': 0.0, 'grad_norm': 0.0, 'step0_ratio_max_err': None, 'kl_stopped': False, 'train_gpu_sec': 0.0,
        }

    student.to_gpu()
    student.model.eval()
    t0 = time.monotonic()
    t_val = max(float(train_temp), 1e-6)

    # Optional: recompute old_log_probs at exact micro_batch_size for strict zero-drift ratio while preserving behavior_log_probs
    if recompute_old_lp:
        by_inst_all: dict[str, list[int]] = {}
        for i, s in enumerate(samples):
            by_inst_all.setdefault(s['instruction'], []).append(i)
        with torch.no_grad():
            for inst, idxs in by_inst_all.items():
                p_cpu = student.encode_prompt_cpu(inst)
                for s in range(0, len(idxs), micro_batch_size):
                    sub = idxs[s:s + micro_batch_size]
                    logits = student.forward_chunk_logits([samples[i]['img'] for i in sub], p_cpu, fixed_batch_size=micro_batch_size)
                    lp_all = (logits / t_val).log_softmax(dim=-1)
                    toks = torch.as_tensor(np.stack([samples[i]['token_ids'] for i in sub]), device=student.device, dtype=torch.long)
                    rec_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1).cpu().numpy()
                    for k, i in enumerate(sub):
                        samples[i]['old_log_probs'] = rec_lp[k]

    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    n_samples = len(samples)
    steps_per_ep = max(1, min(opt_steps_per_epoch, max(1, n_samples // micro_batch_size)))

    losses, kls, clip_fracs, gnorms = [], [], [], []
    step0_ratio_max_err: Optional[float] = None
    kl_stopped = False
    skipped_mb_kl: Optional[float] = None
    total_opt_steps = 0

    for ep in range(ppo_epochs):
        perm = rng.permutation(n_samples)
        chunks_split = np.array_split(perm, steps_per_ep)

        for idxs in chunks_split:
            if len(idxs) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            mb_weight_sum = sum(samples[i]['weight'] for i in idxs)
            if mb_weight_sum <= 0:
                continue

            by_inst: dict[str, list[int]] = {}
            for i in idxs:
                by_inst.setdefault(samples[i]['instruction'], []).append(int(i))

            mb_loss_val = 0.0
            mb_kl_num = 0.0
            mb_clip_num = 0.0
            mb_tok_cnt = 0

            for inst, inst_idxs in by_inst.items():
                p_cpu = student.encode_prompt_cpu(inst)
                for s in range(0, len(inst_idxs), micro_batch_size):
                    sub_i = inst_idxs[s:s + micro_batch_size]
                    imgs = [samples[i]['img'] for i in sub_i]
                    toks = torch.as_tensor(np.stack([samples[i]['token_ids'] for i in sub_i]), device=student.device, dtype=torch.long)
                    old_lp = torch.as_tensor(np.stack([samples[i]['old_log_probs'] for i in sub_i]), device=student.device, dtype=torch.float32)
                    vm = torch.as_tensor(np.stack([samples[i]['valid_mask'] for i in sub_i]), device=student.device, dtype=torch.float32)
                    adv_pg = torch.as_tensor(np.stack([samples[i]['adv_pg'] for i in sub_i]), device=student.device, dtype=torch.float32)
                    w = torch.as_tensor([samples[i]['weight'] / mb_weight_sum for i in sub_i], device=student.device, dtype=torch.float32)

                    logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_batch_size)
                    lp_all = (logits / t_val).log_softmax(dim=-1)
                    new_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1)

                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = log_ratio.exp()

                    if total_opt_steps == 0:
                        vm_bool = vm > 0.5
                        if vm_bool.any():
                            err = float((ratio[vm_bool] - 1.0).abs().max().item())
                            step0_ratio_max_err = err if step0_ratio_max_err is None else max(step0_ratio_max_err, err)

                    # Masked PPO/GRPO surrogate loss
                    surr1 = ratio * adv_pg
                    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_pg
                    vm_denom = vm.sum(dim=(1, 2)).clamp_min(1.0)
                    per_chunk_loss = -(torch.minimum(surr1, surr2) * vm).sum(dim=(1, 2)) / vm_denom

                    # Optional exact full-vocab categorical Reverse-KL or Forward-KL on routed chunks
                    if opd_loss in ('exact_rkl', 'exact_fkl'):
                        exact_flags = [samples[i]['has_exact_opd'] for i in sub_i]
                        if any(exact_flags):
                            ex_loss = torch.zeros_like(per_chunk_loss)
                            for loc_b, i in enumerate(sub_i):
                                if not samples[i]['has_exact_opd']:
                                    continue
                                t_lp_all = torch.as_tensor(samples[i]['tea_lp_all'], device=student.device, dtype=torch.float32)
                                s_lp = lp_all[loc_b]
                                if opd_loss == 'exact_rkl':
                                    s_p = s_lp.exp()
                                    tok_kl = (s_p * (s_lp - t_lp_all)).sum(dim=-1)
                                else:
                                    t_p = t_lp_all.exp()
                                    tok_kl = (t_p * (t_lp_all - s_lp)).sum(dim=-1)
                                ex_loss[loc_b] = lam_opd * (tok_kl * vm[loc_b]).sum() / vm_denom[loc_b]
                            per_chunk_loss = per_chunk_loss + ex_loss

                    micro_loss = (per_chunk_loss * w).sum()
                    micro_loss.backward()

                    mb_loss_val += float(micro_loss.detach().item())
                    with torch.no_grad():
                        k3 = (ratio - 1.0 - log_ratio) * vm
                        mb_kl_num += float(k3.sum().item())
                        clipped = (((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float()) * vm
                        mb_clip_num += float(clipped.sum().item())
                        mb_tok_cnt += int(vm.sum().item())

            mb_kl = mb_kl_num / max(mb_tok_cnt, 1)
            mb_cf = mb_clip_num / max(mb_tok_cnt, 1)

            # PRE-STEP KL EARLY STOP (Zero 1-step lag!)
            if total_opt_steps >= 1 and mb_kl > kl_stop:
                optimizer.zero_grad(set_to_none=True)
                kl_stopped = True
                skipped_mb_kl = mb_kl
                break

            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
            optimizer.step()
            total_opt_steps += 1
            losses.append(mb_loss_val)
            kls.append(mb_kl)
            clip_fracs.append(mb_cf)
            gnorms.append(gn)

        if kl_stopped:
            break

    return {
        'opt_steps': total_opt_steps,
        'loss': float(np.mean(losses)) if losses else 0.0,
        'approx_kl': float(np.mean(kls)) if kls else 0.0,
        'max_kl': float(np.max(kls)) if kls else 0.0,
        'skipped_mb_kl': skipped_mb_kl,
        'clip_frac': float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        'grad_norm': float(np.mean(gnorms)) if gnorms else 0.0,
        'step0_ratio_max_err': step0_ratio_max_err,
        'kl_stopped': kl_stopped,
        'train_gpu_sec': time.monotonic() - t0,
    }


def compute_fixed_val_teacher_kl(student: OpenVLAOFTModelWrapper, diag_cache: dict, train_temp: float, fixed_batch_size: int = 4) -> dict:
    """Computes exact 256-bin categorical D_KL(p_S || p_T) and D_KL(p_T || p_S) on fixed validation states."""
    torch = student.torch
    student.to_gpu()
    student.model.eval()
    rkl_vals, fkl_vals, am_vals, ent_vals = [], [], [], []
    with torch.no_grad():
        for inst, entry in diag_cache.items():
            p_cpu = student.encode_prompt_cpu(inst)
            imgs = entry['imgs']
            tea_lp_all = entry['tea_lp_all']  # [N, 8, 7, 256] float32 on CPU
            for s in range(0, len(imgs), fixed_batch_size):
                e = min(s + fixed_batch_size, len(imgs))
                s_logits = student.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=fixed_batch_size)
                s_lp = (s_logits / train_temp).log_softmax(dim=-1)
                s_p = s_lp.exp()
                t_lp = torch.as_tensor(tea_lp_all[s:e], device=student.device, dtype=torch.float32)
                t_p = t_lp.exp()
                rkl_vals.append((s_p * (s_lp - t_lp)).sum(dim=-1).mean().item())
                fkl_vals.append((t_p * (t_lp - s_lp)).sum(dim=-1).mean().item())
                am_vals.append((s_lp.argmax(dim=-1) == t_lp.argmax(dim=-1)).float().mean().item())
                ent_vals.append((-(s_p * s_lp).sum(dim=-1)).mean().item())
    return {
        'val_stu_tea_rkl': float(np.mean(rkl_vals)),
        'val_stu_tea_fkl': float(np.mean(fkl_vals)),
        'val_argmax_match': float(np.mean(am_vals)),
        'val_stu_ent': float(np.mean(ent_vals)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unit-test-routing', action='store_true')
    ap.add_argument('--mode', default='grpo', choices=[
        'grpo', 'full_opd', 'grpo_full_opd', 'hard_routing', 'grpo_fail_opd', 'temporal_frame_routing',
    ])
    ap.add_argument('--student-dir', default='')
    ap.add_argument('--teacher-dir', default='')
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--tasks', default='5')
    ap.add_argument('--train-inits', default='0-29')
    ap.add_argument('--eval-inits', default='30-39', help='Held-out validation inits')
    ap.add_argument('--test-inits', default='40-49', help='Independent held-out test inits evaluated ONLY at final round')
    ap.add_argument('--rounds', type=int, default=12)
    ap.add_argument('--groups-per-round', type=int, default=4)
    ap.add_argument('--group-size', type=int, default=8)
    ap.add_argument('--rollout-sub-batch', type=int, default=4)
    ap.add_argument('--train-temp', type=float, default=0.7)
    ap.add_argument('--teacher-temp', type=float, default=1.0)
    ap.add_argument('--eval-temp', type=float, default=0.0)
    ap.add_argument('--eval-every', type=int, default=2)
    ap.add_argument('--eval-batch-size', type=int, default=10)
    ap.add_argument('--lora-rank', type=int, default=32)
    ap.add_argument('--lora-alpha', type=int, default=16)
    ap.add_argument('--lora-init', default=None)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--lam-opd', type=float, default=0.25)
    ap.add_argument('--opd-clip', type=float, default=5.0)
    ap.add_argument('--opd-loss', default='sampled_ppo', choices=['sampled_ppo', 'exact_rkl', 'exact_fkl'])
    ap.add_argument('--ppo-epochs', type=int, default=1)
    ap.add_argument('--opt-steps-per-epoch', type=int, default=4)
    ap.add_argument('--micro-batch-size', type=int, default=4)
    ap.add_argument('--teacher-batch-size', type=int, default=16)
    ap.add_argument('--clip-low', type=float, default=0.2)
    ap.add_argument('--clip-high', type=float, default=0.28)
    ap.add_argument('--kl-stop', type=float, default=0.025)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--recompute-old-lp', action='store_true')
    ap.add_argument('--frame-keep-frac', type=float, default=0.4)
    ap.add_argument('--stall-vis-thresh', type=float, default=1.5)
    ap.add_argument('--min-chunks-per-fail', type=int, default=4)
    ap.add_argument('--temporal-strategy', default='stall_entropy', choices=['stall_only', 'stall_entropy', 'stall_random', 'stall_uniform'])
    ap.add_argument('--fail-grpo-weight', type=float, default=0.0)
    ap.add_argument('--diag-val-kl', action='store_true', help='Compute fixed-state exact 256-bin student-teacher RKL at eval rounds (tracked separately)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    if args.unit_test_routing:
        unit_test_routing()
        return

    torch, *_ = _import_runtime()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))

    tasks = parse_int_list(args.tasks)
    train_inits = parse_int_list(args.train_inits)
    eval_inits = parse_int_list(args.eval_inits)
    test_inits = parse_int_list(args.test_inits) if args.test_inits else []

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    student = OpenVLAOFTModelWrapper(
        args.student_dir, is_student=True, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_init_path=args.lora_init, grad_ckpt=True,
    )
    teacher = None
    if args.mode != 'grpo' or args.diag_val_kl:
        teacher = OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False)

    # Optional fixed validation state bank for true 256-bin D_KL(p_S || p_T) tracking (counted ONLY in diag_teacher_chunks!)
    diag_cache = None
    diag_teacher_chunks = 0
    if args.diag_val_kl and teacher is not None:
        student.to_gpu()
        diag_imgs_by_inst: dict[str, list[np.ndarray]] = {}
        for tid in tasks:
            d_trajs = rollout_group(student, tid, init_id=eval_inits[0], group_id=0, group_size=2, temp=args.train_temp, rng=np.random.default_rng(777), rollout_sub_batch=args.rollout_sub_batch)
            for tr in d_trajs:
                step_idxs = np.linspace(0, len(tr.imgs) - 1, min(16, len(tr.imgs))).round().astype(int)
                diag_imgs_by_inst.setdefault(tr.instruction, []).extend([tr.imgs[k] for k in step_idxs])
        student.to_cpu()
        teacher.to_gpu()
        diag_cache = {}
        for inst, imgs in diag_imgs_by_inst.items():
            p_cpu = teacher.encode_prompt_cpu(inst)
            dummy_toks = np.full((len(imgs), NUM_CHUNKS, ACTION_DIM), LO, dtype=np.int64)
            _, _, t_all = teacher.score_chunks_full(imgs, p_cpu, dummy_toks, temp=args.teacher_temp, batch_size=args.teacher_batch_size, return_logprobs_all=True)
            diag_cache[inst] = {'imgs': imgs, 'tea_lp_all': t_all.astype(np.float32)}
            diag_teacher_chunks += len(imgs)
        teacher.to_cpu()
        print(f'[DiagValKL] cached {diag_teacher_chunks} fixed val states (excluded from training budget)', flush=True)

    optimizer = torch.optim.AdamW([p for p in student.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    metrics_path = out_dir / 'metrics.jsonl'
    eval_csv = out_dir / 'eval.csv'
    with eval_csv.open('w', newline='') as f:
        csv.writer(f).writerow([
            'round', 'split', 'cum_env_steps', 'cum_teacher_chunks', 'cum_total_chunks', 'diag_teacher_chunks',
            'cum_teacher_gpu_sec', 'temp', 'ok', 'n', 'sr', 'val_stu_tea_rkl', 'val_stu_tea_fkl', 'val_argmax_match', 'wall_sec',
        ])

    pair_pool = [(t, i) for t in tasks for i in train_inits]
    sched_rng = np.random.default_rng(args.seed + 999)
    schedule = []
    while len(schedule) < args.rounds * args.groups_per_round:
        order = sched_rng.permutation(len(pair_pool))
        schedule.extend([pair_pool[k] for k in order])

    cum_env_steps = cum_teacher_chunks = cum_total_chunks = 0
    cum_teacher_gpu_sec = 0.0
    val_sr_hist = []

    def log_eval(r: int, split: str, init_list: list[int]):
        ev = eval_student(student, tasks, init_list, temp=args.eval_temp, batch_size=args.eval_batch_size, seed=args.seed + 10000, fixed_sub_batch=args.micro_batch_size)
        dkl = compute_fixed_val_teacher_kl(student, diag_cache, args.train_temp, fixed_batch_size=args.micro_batch_size) if (diag_cache is not None and split == 'val') else {}
        with eval_csv.open('a', newline='') as f:
            csv.writer(f).writerow([
                r, split, cum_env_steps, cum_teacher_chunks, cum_total_chunks, diag_teacher_chunks,
                f'{cum_teacher_gpu_sec:.1f}', args.eval_temp, ev['ok'], ev['n'], f'{ev["sr"]:.4f}',
                f'{dkl.get("val_stu_tea_rkl", float("nan")):.4f}',
                f'{dkl.get("val_stu_tea_fkl", float("nan")):.4f}',
                f'{dkl.get("val_argmax_match", float("nan")):.4f}',
                f'{ev["wall_sec"]:.1f}',
            ])
        extra_s = f' RKL={dkl["val_stu_tea_rkl"]:.3f} FKL={dkl["val_stu_tea_fkl"]:.3f} am={100*dkl["val_argmax_match"]:.1f}%' if dkl else ''
        print(f'  ==> [R{r:02d} {split.upper()} T={args.eval_temp}] SR={ev["ok"]}/{ev["n"]} ({100*ev["sr"]:.1f}%){extra_s} ({ev["wall_sec"]:.1f}s)', flush=True)
        return ev

    log_eval(0, 'val', eval_inits)

    for r in range(1, args.rounds + 1):
        t_r0 = time.monotonic()
        student.to_gpu()
        student.model.eval()
        t_roll0 = time.monotonic()
        round_pairs = schedule[(r - 1) * args.groups_per_round : r * args.groups_per_round]
        trajs = []
        for g_idx, (tid, iid) in enumerate(round_pairs):
            trajs.extend(rollout_group(
                student, tid, iid, g_idx, args.group_size, args.train_temp, rng, rollout_sub_batch=args.rollout_sub_batch,
            ))
        rollout_sec = time.monotonic() - t_roll0

        if args.mode != 'grpo':
            student.to_cpu()

        samples, bstats = build_training_batch(
            trajs, mode=args.mode, teacher=teacher, teacher_temp=args.teacher_temp,
            lam_opd=args.lam_opd, opd_clip=args.opd_clip, opd_loss=args.opd_loss,
            frame_keep_frac=args.frame_keep_frac, stall_vis_thresh=args.stall_vis_thresh,
            min_chunks_per_fail=args.min_chunks_per_fail, temporal_strategy=args.temporal_strategy,
            fail_grpo_weight=args.fail_grpo_weight, rng=rng, teacher_batch_size=args.teacher_batch_size,
        )

        ustats = ppo_update_round(
            student, optimizer, samples, train_temp=args.train_temp, opd_loss=args.opd_loss,
            lam_opd=args.lam_opd, ppo_epochs=args.ppo_epochs, opt_steps_per_epoch=args.opt_steps_per_epoch,
            micro_batch_size=args.micro_batch_size, clip_low=args.clip_low, clip_high=args.clip_high,
            kl_stop=args.kl_stop, grad_clip=args.grad_clip, rng=rng, recompute_old_lp=args.recompute_old_lp,
        )

        cum_env_steps += bstats['env_steps']
        cum_teacher_chunks += bstats['teacher_query_chunks']
        cum_total_chunks += bstats['total_chunks']
        cum_teacher_gpu_sec += bstats['teacher_gpu_sec']
        round_wall = time.monotonic() - t_r0

        rec = {
            'round': r, 'mode': args.mode, 'temporal_strategy': args.temporal_strategy, 'opd_loss': args.opd_loss,
            'pairs': round_pairs, 'rollout_sec': rollout_sec, 'round_wall_sec': round_wall,
            'cum_env_steps': cum_env_steps, 'cum_teacher_chunks': cum_teacher_chunks,
            'cum_total_chunks': cum_total_chunks, 'diag_teacher_chunks': diag_teacher_chunks,
            'cum_teacher_saving_pct': 100.0 * (1.0 - cum_teacher_chunks / max(cum_total_chunks, 1)),
            'cum_teacher_gpu_sec': cum_teacher_gpu_sec,
            **bstats, **ustats,
        }
        with metrics_path.open('a') as f:
            f.write(json.dumps(rec) + '\n')

        st0_s = 'null' if ustats['step0_ratio_max_err'] is None else f'{ustats["step0_ratio_max_err"]:.5f}'
        print(
            f'[R{r:02d}/{args.rounds} {args.mode}/{args.temporal_strategy}] roll={bstats["n_succ"]}/{bstats["n_trajs"]} '
            f'grp={bstats["n_all_succ_groups"]}/{bstats["n_mixed_groups"]}/{bstats["n_all_fail_groups"]} '
            f'tea={bstats["teacher_query_chunks"]}/{bstats["total_chunks"]}({bstats["teacher_saving_pct"]:.1f}%) '
            f'st={ustats["opt_steps"]} kl={ustats["approx_kl"]:.4f} stop={int(ustats["kl_stopped"])} '
            f'st0={st0_s} gn={ustats["grad_norm"]:.3f} wall={round_wall:.1f}s',
            flush=True,
        )

        if (r % args.eval_every == 0) or (r == args.rounds):
            ev = log_eval(r, 'val', eval_inits)
            val_sr_hist.append(ev['sr'])
            student.model.save_pretrained(out_dir / 'ckpt_latest')

    if test_inits:
        log_eval(args.rounds, 'test_final', test_inits)
    last3 = float(np.mean(val_sr_hist[-3:])) if val_sr_hist else 0.0
    print(f'DONE mode={args.mode} final_val={100*val_sr_hist[-1]:.1f}% last3_val={100*last3:.1f}% cum_tea_save={100*(1-cum_teacher_chunks/max(cum_total_chunks,1)):.1f}%', flush=True)


if __name__ == '__main__':
    main()
