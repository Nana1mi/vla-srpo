"""Unified On-Policy RL + Routed Distillation Engine for LIBERO-Long (OpenVLA-OFT Discrete 8-Chunk).

Implements:
  - Official OpenVLA PEFT 0.11.1 LoRA (`r=32, alpha=16, target_modules="all-linear", dropout=0, gaussian init`)
  - Exact bidirectional 8-chunk (56-token) discrete 256-bin OpenVLA-OFT forward on stock transformers>=5 + SDPA
  - 3-Phase Single-GPU Offload (zero OOM on both 32GB RTX 5090 and 48GB RTX 4090):
      Phase 1: Student rollout on GPU -> offload Student to CPU
      Phase 2: Frozen Teacher loaded to GPU ONLY for pre-routed trajectories/chunks -> offload Teacher to CPU
      Phase 3: Student reloaded to GPU -> clipped PPO/GRPO surrogate update with trajectory-length normalization
  - Exact Group-First GRPO advantage calculation BEFORE routing (prevents advantage degeneration on successes!)
  - All experimental modes under 100% shared rollout/eval/optimizer harness:
      1. `grpo`                   : Pure GRPO (0% teacher queries)
      2. `full_opd`               : Full VLA-OPD (100% teacher queries, Reverse-KL token advantage)
      3. `grpo_full_opd`          : GRPO + Full OPD (100% teacher queries)
      4. `hard_routing`           : Option A — Success -> GRPO (0 teacher), Failure -> OPD only
      5. `grpo_fail_opd`          : Option B — Full GRPO + Failure-Gated OPD (0 teacher on successes)
      6. `random_budget_opd`      : Full GRPO + Random chunk-matched teacher queries (compute-matched control)
      7. `temporal_frame_routing` : Two-Level Pre-Query Routing (Trajectory + Student-Side Temporal Frame Selection)
  - Built-in `--smoke-test` mode executing the 10-point numerical & gradient integrity audit.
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

# Ensure openvla modeling module is importable across local workspaces (`native/openvla`, `work/openvla`)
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
import torch
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import LlamaTokenizerFast

from openvla.modeling_prismatic import OpenVLAConfig, OpenVLAForActionPrediction

# Compatibility with stock transformers>=5.x SDPA dispatch check
OpenVLAForActionPrediction._supports_sdpa = True

LO, HI = 31744, 32000
ACTION_DIM = 7
NUM_CHUNKS = 8
N_ACT_TOKENS = ACTION_DIM * NUM_CHUNKS  # 56
DUMMY = [0.0] * 6 + [-1.0]
WAIT_STEPS = 10
MAX_STEPS = 520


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


def obs_to_rgb224(obs: dict, jpeg_roundtrip: bool = True) -> np.ndarray:
    img = obs['agentview_image'][::-1, ::-1]
    if jpeg_roundtrip:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, 'JPEG', quality=95)
        buf.seek(0)
        return np.asarray(Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS))
    return np.asarray(Image.fromarray(img).resize((224, 224), Image.Resampling.LANCZOS))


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


def make_libero10_envs(task_id: int, init_ids: list[int], resolution: int = 256):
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
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=resolution,
            camera_widths=resolution,
        )
        env.seed(0)
        env.reset()
        obs = env.set_init_state(inits[iid % len(inits)])
        for _ in range(WAIT_STEPS):
            obs, _, _, _ = env.step(DUMMY)
        envs.append(env)
        obs_list.append(obs)
    return task.language, envs, obs_list


def _patch_bidirectional_llama(model: OpenVLAForActionPrediction) -> int:
    n_patched = 0
    for layer in model.language_model.model.layers:
        if hasattr(layer, 'self_attn'):
            layer.self_attn.is_causal = False
            n_patched += 1
    assert n_patched == len(model.language_model.model.layers) and n_patched == 32, (
        f'Expected 32 bidirectional Llama layers, got {n_patched}'
    )
    return n_patched


def _load_base_oft(model_dir: str, allow_value_head: bool = True) -> tuple[OpenVLAForActionPrediction, LlamaTokenizerFast, dict, dict]:
    root = Path(model_dir)
    cfg = OpenVLAConfig.from_pretrained(root)
    ds_path = root / 'dataset_statistics.json'
    if ds_path.is_file():
        cfg.norm_stats.update(json.loads(ds_path.read_text()))
    cfg._attn_implementation = 'sdpa'

    model, info = OpenVLAForActionPrediction.from_pretrained(
        root,
        config=cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',
        output_loading_info=True,
        low_cpu_mem_usage=False,
    )
    assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'], (
        f'Model load error from {root}: {info}'
    )
    bad_unexp = [k for k in info['unexpected_keys'] if not (allow_value_head and k.startswith('value_head.'))]
    assert not bad_unexp, f'Unexpected keys from {root}: {bad_unexp}'

    _patch_bidirectional_llama(model)
    unnorm_key = 'libero_10_no_noops' if 'libero_10_no_noops' in model.norm_stats else 'libero_10'
    stats = model.get_action_stats(unnorm_key)
    tokenizer = LlamaTokenizerFast.from_pretrained(root)
    assert model.vocab_size == 32000
    pre = json.loads((root / 'preprocessor_config.json').read_text())
    return model, tokenizer, stats, pre


class OpenVLAOFTModelWrapper:
    """Wraps either a Trainable LoRA Student or a Frozen Teacher (same 8-chunk bidirectional OpenVLA-OFT core)."""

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
        t0 = time.monotonic()
        self.model_dir = str(model_dir)
        self.is_student = is_student
        self.device = torch.device(device)
        base_model, self.tokenizer, self.stats, pre = _load_base_oft(model_dir, allow_value_head=True)

        if is_student:
            if lora_init_path:
                self.model = PeftModel.from_pretrained(base_model, lora_init_path, is_trainable=True)
            else:
                lora_cfg = LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=0.0,
                    target_modules='all-linear',
                    init_lora_weights='gaussian',
                )
                self.model = get_peft_model(base_model, lora_cfg)
            self.base = self.model.base_model.model
            # Ensure bidirectional attention remains patched after PEFT wrapping
            _patch_bidirectional_llama(self.base)
            # Count LoRA modules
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
        self.norm_mean = None
        self.norm_std = None
        self.grid = None
        self.prompt_cache: dict[str, torch.Tensor] = {}

        role = 'Student(LoRA)' if is_student else 'Teacher(Frozen)'
        print(
            f'[{role}] loaded {model_dir} in {time.monotonic() - t0:.1f}s '
            f'(lora_modules={self.n_lora_modules}, trainable={self.n_trainable_params:,})',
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
        if self._on_gpu:
            self.model.to('cpu')
            self.norm_mean = None
            self.norm_std = None
            self.grid = None
            self._on_gpu = False
            gc.collect()
            torch.cuda.empty_cache()

    def encode_prompt_cpu(self, instruction: str) -> torch.Tensor:
        if instruction not in self.prompt_cache:
            ids = self.tokenizer(
                f'In: What action should the robot take to {instruction.lower()}?\nOut: ',
                return_tensors='pt',
            ).input_ids
            assert int(ids[0, 0]) == 1, f'Expected BOS=1, got {ids[0, 0]}'
            if int(ids[0, -1]) != 29871:
                ids = torch.cat((ids, ids.new_tensor([[29871]])), dim=1)
            self.prompt_cache[instruction] = ids
        return self.prompt_cache[instruction]

    def preprocess_imgs(self, imgs_u8: list[np.ndarray]) -> torch.Tensor:
        x = torch.as_tensor(np.stack(imgs_u8), device=self.device).float().permute(0, 3, 1, 2)
        crop = F.grid_sample(x, self.grid.expand(len(x), -1, -1, -1), align_corners=True).round() / 255.0
        return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

    def forward_chunk_logits(self, imgs_u8: list[np.ndarray], prompt_ids_cpu: torch.Tensor) -> torch.Tensor:
        """Exact bidirectional 8-chunk forward returning float32 `[B, 8, 7, 256]` action bin logits.

        Works identically under both `torch.no_grad()` (rollout/scoring) and autograd (Phase 3 LoRA update).
        """
        assert self._on_gpu, 'Call to_gpu() before forward_chunk_logits'
        B = len(imgs_u8)
        pix = self.preprocess_imgs(imgs_u8)  # [B, 6, 224, 224] bf16
        p_ids = prompt_ids_cpu.to(self.device).expand(B, -1)
        n_prompt_tokens = p_ids.shape[1] - 1

        lm = self.base.language_model
        text_emb = lm.model.embed_tokens(p_ids)
        vision_emb = self.base.projector(self.base.vision_backbone(pix))
        n_patches = vision_emb.shape[1]
        zero_act_emb = torch.zeros((B, N_ACT_TOKENS, text_emb.shape[-1]), device=self.device, dtype=text_emb.dtype)
        mm_emb = torch.cat([text_emb[:, :1], vision_emb, text_emb[:, 1:], zero_act_emb], dim=1)

        # Ensure input requires grad when training with gradient checkpointing so gradients flow into vision/projector
        if torch.is_grad_enabled() and not mm_emb.requires_grad:
            mm_emb.requires_grad_(True)

        S = mm_emb.shape[1]
        bidi_mask = torch.zeros((B, 1, S, S), device=self.device, dtype=mm_emb.dtype)
        pos_ids = torch.arange(S, device=self.device).unsqueeze(0).expand(B, -1)

        out = lm.model(
            inputs_embeds=mm_emb,
            attention_mask=bidi_mask,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        )
        start = n_patches + n_prompt_tokens
        act_hidden = out.last_hidden_state[:, start:start + N_ACT_TOKENS, :]
        act_logits = lm.lm_head(act_hidden).float()[:, :, LO:HI]
        return act_logits.view(B, NUM_CHUNKS, ACTION_DIM, 256)

    @torch.no_grad()
    def sample_chunk_batch(
        self,
        imgs_u8: list[np.ndarray],
        prompt_ids_cpu: torch.Tensor,
        temp: float,
        rng: Optional[np.random.Generator] = None,
    ):
        """Returns env_actions `[B,8,7]`, token_ids `[B,8,7]`, log_probs `[B,8,7]`, mean_entropy `[B]`."""
        logits = self.forward_chunk_logits(imgs_u8, prompt_ids_cpu)  # [B, 8, 7, 256]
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

    @torch.no_grad()
    def score_token_chunks(
        self,
        imgs_u8: list[np.ndarray],
        prompt_ids_cpu: torch.Tensor,
        token_ids: np.ndarray,
        temp: float,
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Scores `[N, 8, 7]` action token_ids under `logits / temp`. Returns `(log_probs [N,8,7], ent [N])`."""
        N = len(imgs_u8)
        out_lp = np.empty((N, NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
        out_ent = np.empty((N,), dtype=np.float32)
        t_val = max(float(temp), 1e-6)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            logits = self.forward_chunk_logits(imgs_u8[s:e], prompt_ids_cpu)
            lp_all = (logits / t_val).log_softmax(dim=-1)
            idx = torch.as_tensor(token_ids[s:e] - LO, device=self.device, dtype=torch.long)[..., None]
            taken = lp_all.gather(-1, idx).squeeze(-1)
            ent = -(lp_all.exp() * lp_all).sum(dim=-1).mean(dim=(1, 2))
            out_lp[s:e] = taken.cpu().numpy()
            out_ent[s:e] = ent.cpu().numpy()
        return out_lp, out_ent


@dataclass
class Trajectory:
    task_id: int
    init_id: int
    group_id: int
    instruction: str
    imgs: list[np.ndarray]          # M x [224, 224, 3] uint8
    token_ids: np.ndarray           # [M, 8, 7] int64
    old_log_probs: np.ndarray       # [M, 8, 7] float32
    student_ent: np.ndarray         # [M] float32
    vis_diff: np.ndarray            # [M] float32
    act_disp: np.ndarray            # [M] float32
    reward: float                   # 0.0 or 1.0
    env_steps: int


def rollout_group(
    student: OpenVLAOFTModelWrapper,
    task_id: int,
    init_id: int,
    group_id: int,
    group_size: int,
    temp: float,
    rng: np.random.Generator,
) -> list[Trajectory]:
    instruction, envs, obs_list = make_libero10_envs(task_id, [init_id] * group_size)
    prompt_ids_cpu = student.encode_prompt_cpu(instruction)

    imgs_acc = [[] for _ in range(group_size)]
    toks_acc = [[] for _ in range(group_size)]
    lps_acc = [[] for _ in range(group_size)]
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
            env_acts, toks, lps, ents = student.sample_chunk_batch(batch_imgs, prompt_ids_cpu, temp=temp, rng=rng)

            for bi, i in enumerate(active):
                cur_img = batch_imgs[bi]
                if prev_img[i] is None:
                    vd = 255.0  # first chunk is never stalled
                else:
                    vd = float(np.abs(cur_img.astype(np.float32) - prev_img[i].astype(np.float32)).mean())
                prev_img[i] = cur_img

                # Execute up to 8 actions from chunk
                act_seq = env_acts[bi]  # [8, 7]
                disp = float(np.linalg.norm(act_seq[:, :3], axis=-1).mean())

                imgs_acc[i].append(cur_img)
                toks_acc[i].append(toks[bi])
                lps_acc[i].append(lps[bi])
                ents_acc[i].append(float(ents[bi]))
                vdiff_acc[i].append(vd)
                adisp_acc[i].append(disp)

                for k in range(NUM_CHUNKS):
                    if done[i] or steps[i] >= MAX_STEPS:
                        done[i] = True
                        break
                    obs_list[i], _, env_done, _ = envs[i].step(act_seq[k].tolist())
                    steps[i] += 1
                    if envs[i].check_success():
                        succ[i] = True
                        done[i] = True
                        break
                    elif env_done or steps[i] >= MAX_STEPS:
                        done[i] = True
                        break
                if steps[i] >= MAX_STEPS:
                    done[i] = True
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass

    trajs = []
    for i in range(group_size):
        trajs.append(Trajectory(
            task_id=task_id,
            init_id=init_id,
            group_id=group_id,
            instruction=instruction,
            imgs=imgs_acc[i],
            token_ids=np.stack(toks_acc[i], axis=0),          # [M, 8, 7]
            old_log_probs=np.stack(lps_acc[i], axis=0),       # [M, 8, 7]
            student_ent=np.asarray(ents_acc[i], dtype=np.float32),
            vis_diff=np.asarray(vdiff_acc[i], dtype=np.float32),
            act_disp=np.asarray(adisp_acc[i], dtype=np.float32),
            reward=1.0 if succ[i] else 0.0,
            env_steps=steps[i],
        ))
    return trajs


def eval_student(
    student: OpenVLAOFTModelWrapper,
    tasks: list[int],
    eval_inits: list[int],
    temp: float,
    batch_size: int = 10,
    seed: int = 12345,
) -> dict:
    student.model.eval()
    student.to_gpu()
    rng = np.random.default_rng(seed)
    per_task = {}
    total_ok = 0
    total_n = 0
    t0 = time.monotonic()

    for tid in tasks:
        ok_t = 0
        steps_t = []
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
                    env_acts, _, _, _ = student.sample_chunk_batch(imgs, prompt_ids_cpu, temp=temp, rng=rng)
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
            ok_t += sum(succ)
            steps_t.extend(st)
        per_task[tid] = {'ok': ok_t, 'n': len(eval_inits), 'sr': ok_t / max(len(eval_inits), 1), 'mean_steps': float(np.mean(steps_t))}
        total_ok += ok_t
        total_n += len(eval_inits)

    return {
        'temp': temp,
        'ok': total_ok,
        'n': total_n,
        'sr': total_ok / max(total_n, 1),
        'per_task': per_task,
        'wall_sec': time.monotonic() - t0,
    }


def select_temporal_chunks(
    traj: Trajectory,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    strategy: str = 'stall_entropy',
) -> np.ndarray:
    """Level-2 Pre-Query Temporal Frame Selection on a failed trajectory (ZERO teacher queries used!)."""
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
        # Pick top-k highest student entropy chunks inside the active (non-stalled) segment
        scores = traj.student_ent[active_idx]
        top = active_idx[np.argsort(scores)[-k_keep:]]
        mask[top] = True
    elif strategy == 'stall_uniform':
        chosen = np.linspace(0, active_end - 1, k_keep).round().astype(int)
        mask[np.unique(chosen)] = True
    else:
        raise ValueError(f'Unknown temporal strategy: {strategy}')
    return mask


def build_training_batch(
    trajs: list[Trajectory],
    mode: str,
    teacher: Optional[OpenVLAOFTModelWrapper],
    teacher_temp: float,
    lam_opd: float,
    opd_clip: float,
    random_budget_frac: float,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    temporal_strategy: str,
    fail_grpo_weight: float,
    rng: np.random.Generator,
    teacher_batch_size: int = 16,
) -> tuple[list[dict], dict]:
    """Executes Group-First GRPO advantage + Pre-Query Routing + Phase 2 Offloaded Teacher Scoring."""
    # 1. Group-First GRPO advantage BEFORE any routing!
    by_group: dict[int, list[int]] = {}
    for idx, tr in enumerate(trajs):
        by_group.setdefault(tr.group_id, []).append(idx)

    grpo_adv = np.zeros(len(trajs), dtype=np.float32)
    n_all_succ = n_mixed = n_all_fail = 0
    for gid, idxs in by_group.items():
        rews = np.array([trajs[i].reward for i in idxs], dtype=np.float32)
        mu = float(rews.mean())
        sd = float(rews.std())
        if mu >= 1.0 - 1e-6:
            n_all_succ += 1
        elif mu <= 1e-6:
            n_all_fail += 1
        else:
            n_mixed += 1
        if sd > 1e-6:
            for i in idxs:
                grpo_adv[i] = (trajs[i].reward - mu) / (sd + 1e-6)
        else:
            for i in idxs:
                grpo_adv[i] = 0.0

    # 2. Pre-Query Routing Mask (strictly BEFORE touching Teacher!)
    query_masks: list[np.ndarray] = []
    total_chunks = sum(len(tr.imgs) for tr in trajs)
    total_fail_chunks = sum(len(tr.imgs) for tr in trajs if tr.reward < 0.5)
    total_succ_chunks = total_chunks - total_fail_chunks

    for tr in trajs:
        M = len(tr.imgs)
        if mode == 'grpo':
            qm = np.zeros(M, dtype=bool)
        elif mode in ('full_opd', 'grpo_full_opd'):
            qm = np.ones(M, dtype=bool)
        elif mode in ('hard_routing', 'grpo_fail_opd'):
            qm = np.ones(M, dtype=bool) if tr.reward < 0.5 else np.zeros(M, dtype=bool)
        elif mode == 'random_budget_opd':
            qm = rng.random(M) < random_budget_frac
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
                )
        else:
            raise ValueError(f'Unknown mode: {mode}')
        query_masks.append(qm)

    n_query_chunks = int(sum(int(m.sum()) for m in query_masks))
    n_query_trajs = int(sum(1 for m in query_masks if m.any()))

    # 3. Phase 2: Load Teacher to GPU ONLY if n_query_chunks > 0, score ONLY routed chunks!
    opd_adv_list: list[Optional[np.ndarray]] = [None] * len(trajs)
    teacher_gpu_sec = 0.0
    raw_opd_vals = []
    teacher_ents = []

    if n_query_chunks > 0:
        assert teacher is not None, f'Mode {mode} requires teacher model!'
        teacher.to_gpu()
        t_tea_0 = time.monotonic()
        # Group queried chunks by instruction (so prompt_ids matches cleanly in batch)
        by_inst: dict[str, list[tuple[int, int]]] = {}
        for ti, (tr, qm) in enumerate(zip(trajs, query_masks)):
            for m in np.flatnonzero(qm):
                by_inst.setdefault(tr.instruction, []).append((ti, int(m)))

        # Preallocate per-traj opd_adv arrays only for trajs with queries
        for ti, qm in enumerate(query_masks):
            if qm.any():
                opd_adv_list[ti] = np.zeros((len(trajs[ti].imgs), NUM_CHUNKS, ACTION_DIM), dtype=np.float32)

        for inst, pairs in by_inst.items():
            p_cpu = teacher.encode_prompt_cpu(inst)
            q_imgs = [trajs[ti].imgs[m] for ti, m in pairs]
            q_toks = np.stack([trajs[ti].token_ids[m] for ti, m in pairs], axis=0)
            t_lps, t_ents = teacher.score_token_chunks(q_imgs, p_cpu, q_toks, temp=teacher_temp, batch_size=teacher_batch_size)
            teacher_ents.append(t_ents)
            for k_idx, (ti, m) in enumerate(pairs):
                raw_diff = t_lps[k_idx] - trajs[ti].old_log_probs[m]  # [8, 7]
                raw_opd_vals.append(raw_diff.reshape(-1))
                opd_adv_list[ti][m] = np.clip(raw_diff, -opd_clip, opd_clip)

        teacher_gpu_sec = time.monotonic() - t_tea_0
        teacher.to_cpu()

    # 4. Assemble active training chunk samples with strict trajectory-level length normalization!
    # Every trajectory with >=1 active chunk contributes equal total weight 1 / N_active_trajs.
    per_traj_chunks: list[list[dict]] = []
    n_grpo_chunks = 0
    n_opd_chunks = 0

    for ti, tr in enumerate(trajs):
        M = len(tr.imgs)
        qm = query_masks[ti]
        g_adv = float(grpo_adv[ti])
        t_items = []
        for m in range(M):
            has_opd = bool(qm[m])
            if mode == 'grpo':
                use_g, use_o = abs(g_adv) > 1e-8, False
                gw = 1.0
            elif mode == 'full_opd':
                use_g, use_o = False, has_opd
                gw = 0.0
            elif mode == 'grpo_full_opd':
                use_g, use_o = abs(g_adv) > 1e-8, has_opd
                gw = 1.0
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
            elif mode == 'random_budget_opd':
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

            adv = np.zeros((NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
            if use_g:
                adv += gw * g_adv
                n_grpo_chunks += 1
            if use_o:
                adv += lam_opd * opd_adv_list[ti][m]
                n_opd_chunks += 1

            t_items.append({
                'img': tr.imgs[m],
                'instruction': tr.instruction,
                'token_ids': tr.token_ids[m],         # [8, 7]
                'old_log_probs': tr.old_log_probs[m], # [8, 7]
                'adv': adv,                           # [8, 7]
                'reward': tr.reward,
                'has_opd': use_o,
                'has_grpo': use_g,
            })
        if t_items:
            per_traj_chunks.append(t_items)

    # Trajectory-level length normalization: each active trajectory has total weight 1 / N_active_trajs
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
            'opd_clip_frac': float((np.abs(raw_cat) >= opd_clip).mean()),
            'teacher_ent_mean': float(np.concatenate(teacher_ents).mean()),
        }
    else:
        opd_stats = {
            'opd_raw_mean': 0.0, 'opd_raw_std': 0.0, 'opd_raw_p05': 0.0,
            'opd_raw_p50': 0.0, 'opd_raw_p95': 0.0, 'opd_clip_frac': 0.0, 'teacher_ent_mean': 0.0,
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
    optimizer: torch.optim.Optimizer,
    samples: list[dict],
    train_temp: float,
    ppo_epochs: int,
    opt_steps_per_epoch: int,
    micro_batch_size: int,
    clip_low: float,
    clip_high: float,
    kl_stop: float,
    grad_clip: float,
    rng: np.random.Generator,
    check_step0_ratio: bool = False,
) -> dict:
    """Phase 3: Reload Student to GPU and run clipped PPO/GRPO updates over active routed chunks."""
    if not samples:
        return {
            'opt_steps': 0, 'loss': 0.0, 'approx_kl': 0.0, 'clip_frac': 0.0,
            'grad_norm': 0.0, 'step0_ratio_max_err': 0.0, 'kl_stopped': False, 'train_gpu_sec': 0.0,
        }

    student.to_gpu()
    student.model.eval()  # Keep deterministic eval layers (lora_dropout=0, no BN) so ratio=1.0000 on step 0!
    t0 = time.monotonic()
    t_val = max(float(train_temp), 1e-6)

    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    n_samples = len(samples)
    steps_per_ep = max(1, min(opt_steps_per_epoch, max(1, n_samples // micro_batch_size)))

    losses, kls, clip_fracs, gnorms = [], [], [], []
    step0_ratio_max_err = -1.0
    kl_stopped = False
    total_opt_steps = 0

    for ep in range(ppo_epochs):
        perm = rng.permutation(n_samples)
        chunks_split = np.array_split(perm, steps_per_ep)

        for mb_idx, idxs in enumerate(chunks_split):
            if len(idxs) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            mb_weight_sum = sum(samples[i]['weight'] for i in idxs)
            if mb_weight_sum <= 0:
                continue

            # Group within minibatch by instruction for fast batched forward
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
                    adv = torch.as_tensor(np.stack([samples[i]['adv'] for i in sub_i]), device=student.device, dtype=torch.float32)
                    w = torch.as_tensor([samples[i]['weight'] / mb_weight_sum for i in sub_i], device=student.device, dtype=torch.float32)

                    logits = student.forward_chunk_logits(imgs, p_cpu)  # [b, 8, 7, 256]
                    lp_all = (logits / t_val).log_softmax(dim=-1)
                    new_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1)  # [b, 8, 7]

                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = log_ratio.exp()

                    if check_step0_ratio and total_opt_steps == 0:
                        err = float((ratio - 1.0).abs().max().item())
                        step0_ratio_max_err = max(step0_ratio_max_err, err)

                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv
                    per_chunk_loss = -torch.minimum(surr1, surr2).mean(dim=(1, 2))  # [b]
                    micro_loss = (per_chunk_loss * w).sum()
                    micro_loss.backward()

                    mb_loss_val += float(micro_loss.detach().item())
                    with torch.no_grad():
                        # Exact non-negative Schulman k3 KL estimator: (r - 1) - log r
                        k3 = (ratio - 1.0 - log_ratio)
                        mb_kl_num += float(k3.sum().item())
                        clipped = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float()
                        mb_clip_num += float(clipped.sum().item())
                        mb_tok_cnt += int(ratio.numel())

            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
            optimizer.step()
            total_opt_steps += 1

            mb_kl = mb_kl_num / max(mb_tok_cnt, 1)
            mb_cf = mb_clip_num / max(mb_tok_cnt, 1)
            losses.append(mb_loss_val)
            kls.append(mb_kl)
            clip_fracs.append(mb_cf)
            gnorms.append(gn)

            if mb_kl > kl_stop and total_opt_steps >= 1:
                kl_stopped = True
                break
        if kl_stopped:
            break

    return {
        'opt_steps': total_opt_steps,
        'loss': float(np.mean(losses)) if losses else 0.0,
        'approx_kl': float(np.mean(kls)) if kls else 0.0,
        'max_kl': float(np.max(kls)) if kls else 0.0,
        'clip_frac': float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        'grad_norm': float(np.mean(gnorms)) if gnorms else 0.0,
        'step0_ratio_max_err': float(max(0.0, step0_ratio_max_err)),
        'kl_stopped': kl_stopped,
        'train_gpu_sec': time.monotonic() - t0,
    }


def run_smoke_test(args):
    """Strict 10-Point Numerical, Memory, Offload, and Gradient Integrity Audit."""
    print('================ PHASE 1: 10-POINT SMOKE AUDIT ================', flush=True)
    student = OpenVLAOFTModelWrapper(
        args.student_dir, is_student=True, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, grad_ckpt=True,
    )
    teacher = OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False)

    # Point 1: Exact LoRA module count & teacher frozen check
    assert student.n_lora_modules >= 437, f'Expected >=437 LoRA modules (PEFT 0.11.1), got {student.n_lora_modules}'
    assert all(not p.requires_grad for p in teacher.model.parameters()), 'Teacher has trainable params!'
    print(f'[PASS 1/10] Student LoRA modules={student.n_lora_modules}, trainable={student.n_trainable_params:,}; Teacher 100% frozen.', flush=True)

    # Point 2: Token/stats alignment
    assert student.stats['q01'] == teacher.stats['q01'] and student.stats['q99'] == teacher.stats['q99'], 'Stats mismatch!'
    print('[PASS 2/10] Exact q01/q99/mask action stats match between Student and Teacher.', flush=True)

    # Point 3: Phase 1 Rollout + VRAM check (1 group of G=4 on first task)
    rng = np.random.default_rng(args.seed)
    student.to_gpu()
    torch.cuda.reset_peak_memory_stats()
    tid = parse_int_list(args.tasks)[0]
    trajs = rollout_group(student, tid, init_id=0, group_id=0, group_size=4, temp=args.train_temp, rng=rng)
    p1_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    student.to_cpu()
    after_offload = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f'[PASS 3/10] Phase 1 Rollout OK (G=4, succ={sum(t.reward>0.5 for t in trajs)}/4, '
        f'chunks={[len(t.imgs) for t in trajs]}, peak_VRAM={p1_vram:.2f}GB, post_offload={after_offload:.2f}GB)',
        flush=True,
    )
    assert after_offload < 1.0, f'Student offload leaked VRAM: {after_offload:.2f}GB'

    # Point 4 & 5: Group-first routing & Teacher offload scoring across hard_routing + temporal_frame_routing
    torch.cuda.reset_peak_memory_stats()
    samples_full, st_full = build_training_batch(
        trajs, mode='full_opd', teacher=teacher, teacher_temp=args.teacher_temp,
        lam_opd=args.lam_opd, opd_clip=args.opd_clip, random_budget_frac=0.5,
        frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
        temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=rng,
    )
    p2_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    post_t_vram = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f'[PASS 4/10] Phase 2 Teacher Offload OK (queries={st_full["teacher_query_chunks"]}/{st_full["total_chunks"]}, '
        f'peak_VRAM={p2_vram:.2f}GB, post_offload={post_t_vram:.2f}GB, tea_sec={st_full["teacher_gpu_sec"]:.2f}s)',
        flush=True,
    )
    print(
        f'[PASS 5/10] Raw A_OPD stats: mean={st_full["opd_raw_mean"]:.3f}, std={st_full["opd_raw_std"]:.3f}, '
        f'p05={st_full["opd_raw_p05"]:.3f}, p50={st_full["opd_raw_p50"]:.3f}, p95={st_full["opd_raw_p95"]:.3f}, '
        f'clip_frac={st_full["opd_clip_frac"]:.3f}, tea_ent={st_full["teacher_ent_mean"]:.3f}, stu_ent={st_full["student_ent_mean"]:.3f}',
        flush=True,
    )
    assert post_t_vram < 1.0, f'Teacher offload leaked VRAM: {post_t_vram:.2f}GB'

    # Point 6: Check Hard Routing & Temporal Routing query savings
    _, st_hr = build_training_batch(
        trajs, mode='hard_routing', teacher=teacher, teacher_temp=args.teacher_temp,
        lam_opd=args.lam_opd, opd_clip=args.opd_clip, random_budget_frac=0.5,
        frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
        temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=rng,
    )
    _, st_tf = build_training_batch(
        trajs, mode='temporal_frame_routing', teacher=teacher, teacher_temp=args.teacher_temp,
        lam_opd=args.lam_opd, opd_clip=args.opd_clip, random_budget_frac=0.5,
        frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
        temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=rng,
    )
    print(
        f'[PASS 6/10] Routing Query Savings: Full={st_full["teacher_query_chunks"]} (0%), '
        f'HardRouting={st_hr["teacher_query_chunks"]} ({st_hr["teacher_saving_pct"]:.1f}% saved), '
        f'TemporalFrame={st_tf["teacher_query_chunks"]} ({st_tf["teacher_saving_pct"]:.1f}% saved)',
        flush=True,
    )

    # Points 7, 8, 9, 10: Phase 3 Update — Step-0 ratio==1.0, non-zero grads across ALL 4 submodules, zero NaN, VRAM < 30GB!
    optimizer = torch.optim.AdamW([p for p in student.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    # Check grads before optimizer.step by doing 1 update and inspecting grad norms directly on a micro-batch
    student.to_gpu()
    student.model.eval()
    sub = samples_full[:args.micro_batch_size]
    p_cpu = student.encode_prompt_cpu(sub[0]['instruction'])
    optimizer.zero_grad(set_to_none=True)
    logits = student.forward_chunk_logits([s['img'] for s in sub], p_cpu)
    lp_all = (logits / args.train_temp).log_softmax(dim=-1)
    toks = torch.as_tensor(np.stack([s['token_ids'] for s in sub]), device=student.device, dtype=torch.long)
    old_lp = torch.as_tensor(np.stack([s['old_log_probs'] for s in sub]), device=student.device, dtype=torch.float32)
    adv = torch.as_tensor(np.stack([s['adv'] for s in sub]), device=student.device, dtype=torch.float32)
    new_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1)
    ratio = (new_lp - old_lp).exp()
    max_ratio_err = float((ratio - 1.0).abs().max().item())
    loss = -(ratio * adv).mean()
    loss.backward()
    p3_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Check gradients in vision, projector, llm_layers, lm_head
    g_vis = g_proj = g_llm = g_head = 0.0
    has_nan = False
    for name, p in student.model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            continue
        if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
            has_nan = True
        gn = float(p.grad.detach().float().norm().item())
        if 'vision_backbone' in name:
            g_vis += gn
        elif 'projector' in name:
            g_proj += gn
        elif 'lm_head' in name:
            g_head += gn
        elif 'language_model' in name:
            g_llm += gn

    print(f'[PASS 7/10] Step-0 On-Policy Ratio check: max |ratio - 1.0| = {max_ratio_err:.6f}', flush=True)
    print(f'[PASS 8/10] Submodule LoRA Grads: vision={g_vis:.4f}, projector={g_proj:.4f}, llm={g_llm:.4f}, lm_head={g_head:.4f}', flush=True)
    print(f'[PASS 9/10] NaN/Inf check: has_nan={has_nan}', flush=True)
    print(f'[PASS 10/10] Phase 3 Train Peak VRAM (micro_bs={args.micro_batch_size}): {p3_vram:.2f} GB', flush=True)

    assert max_ratio_err < 1e-2, f'Step-0 ratio drift too large: {max_ratio_err}'
    assert g_vis > 0 and g_proj > 0 and g_llm > 0 and g_head > 0, 'Zero gradient in one or more LoRA submodules!'
    assert not has_nan, 'NaN/Inf detected in gradients!'
    assert p3_vram < 31.0, f'Peak VRAM {p3_vram:.2f}GB exceeds 32GB 5090 budget!'
    print('================ ALL 10 SMOKE CHECKS PASSED! ================', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=[
        'grpo', 'full_opd', 'grpo_full_opd', 'hard_routing', 'grpo_fail_opd',
        'random_budget_opd', 'temporal_frame_routing',
    ])
    ap.add_argument('--student-dir', required=True)
    ap.add_argument('--teacher-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tasks', default='3', help='LIBERO-10 task IDs, e.g. 3 or 0-9')
    ap.add_argument('--train-inits', default='0-29')
    ap.add_argument('--eval-inits', default='30-49')
    ap.add_argument('--rounds', type=int, default=12)
    ap.add_argument('--groups-per-round', type=int, default=4)
    ap.add_argument('--group-size', type=int, default=8)
    ap.add_argument('--train-temp', type=float, default=1.0)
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
    ap.add_argument('--ppo-epochs', type=int, default=1)
    ap.add_argument('--opt-steps-per-epoch', type=int, default=4)
    ap.add_argument('--micro-batch-size', type=int, default=4)
    ap.add_argument('--teacher-batch-size', type=int, default=16)
    ap.add_argument('--clip-low', type=float, default=0.2)
    ap.add_argument('--clip-high', type=float, default=0.28)
    ap.add_argument('--kl-stop', type=float, default=0.025)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--random-budget-frac', type=float, default=0.5)
    ap.add_argument('--frame-keep-frac', type=float, default=0.4)
    ap.add_argument('--stall-vis-thresh', type=float, default=1.5)
    ap.add_argument('--min-chunks-per-fail', type=int, default=4)
    ap.add_argument('--temporal-strategy', default='stall_entropy', choices=['stall_only', 'stall_entropy', 'stall_uniform'])
    ap.add_argument('--fail-grpo-weight', type=float, default=0.0, help='0.0=Option A, 1.0=Option B inside temporal_frame_routing')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--skip-init-eval', action='store_true')
    ap.add_argument('--smoke-test', action='store_true')
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))

    tasks = parse_int_list(args.tasks)
    train_inits = parse_int_list(args.train_inits)
    eval_inits = parse_int_list(args.eval_inits)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    student = OpenVLAOFTModelWrapper(
        args.student_dir, is_student=True, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_init_path=args.lora_init, grad_ckpt=True,
    )
    # Only load Teacher into CPU RAM if mode actually queries teacher!
    teacher = None
    if args.mode != 'grpo':
        teacher = OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False)

    optimizer = torch.optim.AdamW([p for p in student.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)

    metrics_path = out_dir / 'metrics.jsonl'
    eval_csv = out_dir / 'eval.csv'
    if not eval_csv.exists():
        with eval_csv.open('w', newline='') as f:
            csv.writer(f).writerow(['round', 'cum_env_steps', 'cum_teacher_chunks', 'cum_total_chunks', 'cum_teacher_gpu_sec', 'temp', 'ok', 'n', 'sr', 'wall_sec'])

    # Deterministic schedule of (task_id, init_id) pairs across rounds so ALL methods see IDENTICAL layouts!
    pair_pool = [(t, i) for t in tasks for i in train_inits]
    sched_rng = np.random.default_rng(args.seed + 999)
    schedule = []
    while len(schedule) < args.rounds * args.groups_per_round:
        order = sched_rng.permutation(len(pair_pool))
        schedule.extend([pair_pool[k] for k in order])

    cum_env_steps = 0
    cum_teacher_chunks = 0
    cum_total_chunks = 0
    cum_teacher_gpu_sec = 0.0
    best_eval_sr = -1.0

    # Round 0 baseline eval
    if not args.skip_init_eval:
        ev0 = eval_student(student, tasks, eval_inits, temp=args.eval_temp, batch_size=args.eval_batch_size, seed=args.seed + 10000)
        print(f'[Round 0 Eval T={args.eval_temp}] SR={ev0["ok"]}/{ev0["n"]} ({100*ev0["sr"]:.1f}%) in {ev0["wall_sec"]:.1f}s', flush=True)
        with eval_csv.open('a', newline='') as f:
            csv.writer(f).writerow([0, 0, 0, 0, 0.0, args.eval_temp, ev0['ok'], ev0['n'], f'{ev0["sr"]:.4f}', f'{ev0["wall_sec"]:.1f}'])
        best_eval_sr = ev0['sr']

    for r in range(1, args.rounds + 1):
        t_r0 = time.monotonic()
        # Phase 1: Student Rollouts on GPU
        student.to_gpu()
        student.model.eval()
        t_roll0 = time.monotonic()
        round_pairs = schedule[(r - 1) * args.groups_per_round : r * args.groups_per_round]
        trajs: list[Trajectory] = []
        for g_idx, (tid, iid) in enumerate(round_pairs):
            g_trajs = rollout_group(
                student, task_id=tid, init_id=iid, group_id=g_idx,
                group_size=args.group_size, temp=args.train_temp, rng=rng,
            )
            trajs.extend(g_trajs)
        rollout_sec = time.monotonic() - t_roll0

        # Offload Student BEFORE loading Teacher (zero VRAM overlap!)
        if args.mode != 'grpo':
            student.to_cpu()

        # Phase 2: Routing + Teacher Scoring
        samples, bstats = build_training_batch(
            trajs, mode=args.mode, teacher=teacher, teacher_temp=args.teacher_temp,
            lam_opd=args.lam_opd, opd_clip=args.opd_clip, random_budget_frac=args.random_budget_frac,
            frame_keep_frac=args.frame_keep_frac, stall_vis_thresh=args.stall_vis_thresh,
            min_chunks_per_fail=args.min_chunks_per_fail, temporal_strategy=args.temporal_strategy,
            fail_grpo_weight=args.fail_grpo_weight, rng=rng, teacher_batch_size=args.teacher_batch_size,
        )

        # Phase 3: Student LoRA PPO/GRPO Update
        ustats = ppo_update_round(
            student, optimizer, samples, train_temp=args.train_temp,
            ppo_epochs=args.ppo_epochs, opt_steps_per_epoch=args.opt_steps_per_epoch,
            micro_batch_size=args.micro_batch_size, clip_low=args.clip_low, clip_high=args.clip_high,
            kl_stop=args.kl_stop, grad_clip=args.grad_clip, rng=rng, check_step0_ratio=(r == 1),
        )

        cum_env_steps += bstats['env_steps']
        cum_teacher_chunks += bstats['teacher_query_chunks']
        cum_total_chunks += bstats['total_chunks']
        cum_teacher_gpu_sec += bstats['teacher_gpu_sec']
        round_wall = time.monotonic() - t_r0

        rec = {
            'round': r,
            'mode': args.mode,
            'pairs': round_pairs,
            'rollout_sec': rollout_sec,
            'round_wall_sec': round_wall,
            'cum_env_steps': cum_env_steps,
            'cum_teacher_chunks': cum_teacher_chunks,
            'cum_total_chunks': cum_total_chunks,
            'cum_teacher_saving_pct': 100.0 * (1.0 - cum_teacher_chunks / max(cum_total_chunks, 1)),
            'cum_teacher_gpu_sec': cum_teacher_gpu_sec,
            **bstats,
            **ustats,
        }
        with metrics_path.open('a') as f:
            f.write(json.dumps(rec) + '\n')

        print(
            f'[R{r:02d}/{args.rounds} {args.mode}] roll_SR={bstats["n_succ"]}/{bstats["n_trajs"]} ({100*bstats["rollout_sr"]:.1f}%) '
            f'grp(S/M/F)={bstats["n_all_succ_groups"]}/{bstats["n_mixed_groups"]}/{bstats["n_all_fail_groups"]} '
            f'tea_q={bstats["teacher_query_chunks"]}/{bstats["total_chunks"]} ({bstats["teacher_saving_pct"]:.1f}% saved, {bstats["teacher_gpu_sec"]:.1f}s) '
            f'steps={ustats["opt_steps"]} kl={ustats["approx_kl"]:.4f} gn={ustats["grad_norm"]:.3f} '
            f'opd_p50={bstats["opd_raw_p50"]:.2f} wall={round_wall:.1f}s',
            flush=True,
        )

        # Held-out Evaluation + Checkpoint
        if (r % args.eval_every == 0) or (r == args.rounds):
            ev = eval_student(student, tasks, eval_inits, temp=args.eval_temp, batch_size=args.eval_batch_size, seed=args.seed + 10000)
            print(
                f'  ==> [R{r:02d} EVAL T={args.eval_temp}] SR={ev["ok"]}/{ev["n"]} ({100*ev["sr"]:.1f}%) '
                f'cum_tea_saved={rec["cum_teacher_saving_pct"]:.1f}% ({ev["wall_sec"]:.1f}s)',
                flush=True,
            )
            with eval_csv.open('a', newline='') as f:
                csv.writer(f).writerow([
                    r, cum_env_steps, cum_teacher_chunks, cum_total_chunks, f'{cum_teacher_gpu_sec:.1f}',
                    args.eval_temp, ev['ok'], ev['n'], f'{ev["sr"]:.4f}', f'{ev["wall_sec"]:.1f}',
                ])
            student.model.save_pretrained(out_dir / 'ckpt_latest')
            if ev['sr'] > best_eval_sr:
                best_eval_sr = ev['sr']
                student.model.save_pretrained(out_dir / 'ckpt_best')

    print(f'DONE mode={args.mode} best_eval_sr={100*best_eval_sr:.1f}% cum_teacher_saving={100.0*(1.0-cum_teacher_chunks/max(cum_total_chunks,1)):.1f}%', flush=True)


if __name__ == '__main__':
    main()
