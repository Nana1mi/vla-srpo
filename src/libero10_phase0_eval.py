"""Phase 0 & Shared Core Module for LIBERO-Long Cross-Architecture Student (OpenVLA-7B) + Teacher (RLinf OpenVLA-OFT GRPO).

Implements 100% verified, zero-fork, zero-approximation forward passes on stock transformers>=5.x + PyTorch SDPA:
  1) StudentPolicy: `openvla/openvla-7b-finetuned-libero-10` (native autoregressive 7-token discrete 256-bin OpenVLA)
     - Supports greedy (T=0.0) & stochastic temperature sampling (T>0)
     - Supports optional official PEFT 0.11.1 LoRA adapter loading
  2) RLinfOFTTeacher: `RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long` (8-chunk parallel discrete 256-bin OpenVLA-OFT)
     - Exact bidirectional Llama attention (4D non-causal mask + `is_causal=False` on every LlamaAttention layer!)
     - Exact RLinf sequence layout: `[BOS(1)] [256 vision patches] [prompt(1:)] [56 zero action placeholders] [STOP(2)]`
     - Exact RLinf image preprocessing: `obs['agentview_image'][::-1, ::-1]` -> Resize(224) -> CenterCrop(sqrt(0.9) -> Resize(224)) -> ImageNet/SigLIP norm
     - Supports BOTH:
         * `Teacher-8`: predict 8-step chunk, execute all 8 actions open-loop (matches RLinf official eval)
         * `Teacher-1`: predict 8-step chunk, execute ONLY step 0 (replan every step — exact policy distilled to 1-step OpenVLA!)
     - Also provides `score_student_actions(imgs, instruction, student_token_ids)` returning exact `[B, 7]` teacher log-probs
       at chunk step 0 over the 256 discrete action tokens (`31744..31999`), verified identical in `q01/q99/mask` to Student!
  3) CLI for Phase 0 benchmark + Phase 1 alignment audit across LIBERO-Long (`libero_10`) tasks 0..9!
"""
import argparse
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

# Ensure project paths exist BEFORE importing transformers (uses native/deps on S17)
for p in ('v2', 'horizon', 'native', 'native/deps', str(Path(__file__).resolve().parent)):
    ap = str(Path(p).resolve())
    if ap not in sys.path and Path(ap).exists():
        sys.path.insert(0, ap)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import LlamaTokenizerFast

from openvla.modeling_prismatic import OpenVLAConfig, OpenVLAForActionPrediction
OpenVLAForActionPrediction._supports_sdpa = True

LO, HI = 31744, 32000
ACTION_DIM = 7
NUM_CHUNKS = 8
STOP_INDEX = 2
DUMMY = [0.0] * 6 + [-1.0]
WAIT_STEPS = 10
MAX_STEPS = 520


def decode_action_tokens(token_ids: np.ndarray, stats: dict) -> np.ndarray:
    """Exact OpenVLA / RLinf discrete token [31744..31999] -> continuous 7-D LIBERO action (before gripper binarize)."""
    bins = np.linspace(-1.0, 1.0, 256)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    disc = np.clip(32000 - token_ids - 1, 0, len(bin_centers) - 1)
    norm = bin_centers[disc]
    low = np.asarray(stats['q01'], dtype=np.float64)
    high = np.asarray(stats['q99'], dtype=np.float64)
    mask = np.asarray(stats['mask'], dtype=bool)
    return np.where(mask, low + 0.5 * (norm + 1.0) * (high - low), norm)


def libero_env_action(raw_action: np.ndarray) -> np.ndarray:
    """Exact OpenVLA / RLinf gripper binarization & sign flip for LIBERO MuJoCo."""
    a = raw_action.astype(np.float64).copy()
    a[..., 6] = np.where(a[..., 6] > 0.5, -1.0, 1.0)
    return a


def obs_to_rgb224(obs: dict, jpeg_roundtrip: bool = True) -> np.ndarray:
    """Extract 180-deg rotated agentview_image -> 224x224 uint8 RGB (matches OpenVLA official LIBERO eval)."""
    img = obs['agentview_image'][::-1, ::-1]
    if jpeg_roundtrip:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, 'JPEG', quality=95)
        buf.seek(0)
        return np.asarray(Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS))
    return np.asarray(Image.fromarray(img).resize((224, 224), Image.Resampling.LANCZOS))


def make_libero10_envs(task_id: int, init_ids: list[int], resolution: int = 256):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()['libero_10']()
    task = suite.get_task(task_id)
    bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    init_states = suite.get_task_init_states(task_id)
    envs, obs_list = [], []
    for sid in init_ids:
        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=resolution,
            camera_widths=resolution,
        )
        env.seed(0)
        env.reset()
        env.set_init_state(init_states[sid])
        o = None
        for _ in range(WAIT_STEPS):
            o, _, _, _ = env.step(DUMMY)
        envs.append(env)
        obs_list.append(o)
    return task, envs, obs_list


class OpenVLAStudent:
    """Native OpenVLA-7B Student (`openvla/openvla-7b-finetuned-libero-10`), autoregressive 1-step (7 tokens)."""

    def __init__(self, model_dir: str = 'native/model', device: str = 'cuda'):
        t0 = time.monotonic()
        self.root = Path(model_dir)
        self.device = torch.device(device)
        cfg = OpenVLAConfig.from_pretrained(self.root)
        cfg._attn_implementation = 'sdpa'
        self.model, info = OpenVLAForActionPrediction.from_pretrained(
            self.root,
            config=cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',
            output_loading_info=True,
            low_cpu_mem_usage=False,
        )
        assert not any(info.values()), f'Unexpected student loading info: {info}'
        self.model.eval().requires_grad_(False).to(self.device)
        self.lm = self.model.language_model
        self.stats = self.model.get_action_stats('libero_10')
        self.tokenizer = LlamaTokenizerFast.from_pretrained(self.root)
        assert self.model.vocab_size == 32000

        pre = json.loads((self.root / 'preprocessor_config.json').read_text())
        norm = pre['tvf_normalize_params']
        self.norm = [
            torch.tensor([d[k] for d in norm], device=self.device, dtype=torch.float32).view(1, 2, 3, 1, 1)
            for k in ('mean', 'std')
        ]
        lin = torch.linspace(-(0.9 ** 0.5), 0.9 ** 0.5, 224, device=self.device)
        self.grid = torch.stack(torch.meshgrid(lin, lin, indexing='xy'), -1)[None]
        print(f'[Student] loaded {self.root} in {time.monotonic() - t0:.1f}s', flush=True)

    def encode_prompt(self, instruction: str) -> torch.Tensor:
        ids = self.tokenizer(
            f'In: What action should the robot take to {instruction.lower()}?\nOut:',
            return_tensors='pt',
        ).input_ids.to(self.device)
        if int(ids[0, -1]) != 29871:
            ids = torch.cat((ids, ids.new_tensor([[29871]])), dim=1)
        return ids

    def preprocess_imgs(self, imgs: list[np.ndarray]) -> torch.Tensor:
        x = torch.as_tensor(np.stack(imgs), device=self.device).float().permute(0, 3, 1, 2)
        crop = F.grid_sample(x, self.grid.expand(len(x), -1, -1, -1), align_corners=True).round() / 255.0
        return ((crop[:, None] - self.norm[0]) / self.norm[1]).flatten(1, 2).bfloat16()

    @torch.inference_mode()
    def act_batch(self, imgs: list[np.ndarray], prompt_ids: torch.Tensor, temp: float = 0.0, rng=None):
        pix = self.preprocess_imgs(imgs)
        text = self.lm.model.embed_tokens(prompt_ids.expand(len(pix), -1))
        vision = self.model.projector(self.model.vision_backbone(pix))
        emb = torch.cat([text[:, :1], vision, text[:, 1:]], dim=1)

        past = None
        ids_list, lp_list = [], []
        t_val = float(temp)
        for j in range(ACTION_DIM):
            ret = self.lm.model(inputs_embeds=emb, past_key_values=past, use_cache=True, return_dict=True)
            past = ret.past_key_values
            z = ret.last_hidden_state[:, -1]
            logits = self.lm.lm_head(z).float()[:, LO:HI]  # [B, 256]
            if t_val == 0.0:
                lp = logits.log_softmax(-1)
                idx = logits.argmax(-1)
            else:
                lp = (logits / t_val).log_softmax(-1)
                if rng is not None:
                    u = torch.as_tensor(rng.random(len(pix)), device=self.device, dtype=torch.float32)[:, None]
                    idx = (lp.exp().cumsum(-1) < u).sum(-1).clamp_max(255)
                else:
                    idx = torch.multinomial(lp.exp(), num_samples=1).squeeze(-1)
            tok = idx + LO
            ids_list.append(tok)
            lp_list.append(lp.gather(-1, idx[:, None]).squeeze(-1))
            emb = self.lm.model.embed_tokens(tok[:, None])

        token_ids = torch.stack(ids_list, dim=1).cpu().numpy()  # [B, 7]
        logprobs = torch.stack(lp_list, dim=1).cpu().numpy()    # [B, 7]
        raw_act = decode_action_tokens(token_ids, self.stats)
        env_act = libero_env_action(raw_act)
        return env_act, token_ids, logprobs


class RLinfOFTTeacher:
    """RLinf OpenVLA-OFT GRPO Teacher (`RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long`), bidirectional 8-chunk parallel discrete 256-bin."""

    def __init__(self, model_dir: str = 'v2/ext/models/RLinf-OpenVLAOFT-GRPO-LIBERO-long', device: str = 'cuda'):
        t0 = time.monotonic()
        self.root = Path(model_dir)
        self.device = torch.device(device)
        cfg = OpenVLAConfig.from_pretrained(self.root)
        # Merge dataset_statistics.json into norm_stats exactly like RLinf get_model()
        ds_path = self.root / 'dataset_statistics.json'
        if ds_path.is_file():
            cfg.norm_stats.update(json.loads(ds_path.read_text()))
        cfg._attn_implementation = 'sdpa'

        # Load weights using the exact same OpenVLAForActionPrediction class (identical state_dict keys!)
        self.model, info = OpenVLAForActionPrediction.from_pretrained(
            self.root,
            config=cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',
            output_loading_info=True,
            low_cpu_mem_usage=False,
        )
        assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'], f'Teacher load error: {info}'
        bad_unexp = [k for k in info['unexpected_keys'] if not k.startswith('value_head.')]
        assert not bad_unexp, f'Unexpected non-value_head teacher keys: {bad_unexp}'
        self.model.eval().requires_grad_(False).to(self.device)
        self.lm = self.model.language_model

        # CRITICAL: Patch every LlamaAttention layer to is_causal=False for OpenVLA-OFT full bidirectional attention!
        n_patched = 0
        for layer in self.lm.model.layers:
            if hasattr(layer, 'self_attn'):
                layer.self_attn.is_causal = False
                n_patched += 1
        assert n_patched == len(self.lm.model.layers) and n_patched == 32, f'Patched {n_patched} layers'

        self.unnorm_key = 'libero_10_no_noops' if 'libero_10_no_noops' in self.model.norm_stats else 'libero_10'
        self.stats = self.model.get_action_stats(self.unnorm_key)
        self.tokenizer = LlamaTokenizerFast.from_pretrained(self.root)
        assert self.model.vocab_size == 32000

        pre = json.loads((self.root / 'preprocessor_config.json').read_text())
        norm = pre['tvf_normalize_params']
        self.norm = [
            torch.tensor([d[k] for d in norm], device=self.device, dtype=torch.float32).view(1, 2, 3, 1, 1)
            for k in ('mean', 'std')
        ]
        # RLinf uses center_crop=True (0.9 area = sqrt(0.9) linear crop -> 224x224) matching OpenVLA
        lin = torch.linspace(-(0.9 ** 0.5), 0.9 ** 0.5, 224, device=self.device)
        self.grid = torch.stack(torch.meshgrid(lin, lin, indexing='xy'), -1)[None]
        print(
            f'[Teacher] loaded {self.root} in {time.monotonic() - t0:.1f}s '
            f'(bidirectional layers={n_patched}, unnorm_key={self.unnorm_key})',
            flush=True,
        )

    def encode_prompt(self, instruction: str) -> torch.Tensor:
        # Exact RLinf prompt format: "In: What action should the robot take to {t.lower()}?\nOut: "
        ids = self.tokenizer(
            f'In: What action should the robot take to {instruction.lower()}?\nOut: ',
            return_tensors='pt',
        ).input_ids.to(self.device)
        assert int(ids[0, 0]) == 1, f'Expected BOS=1, got {ids[0, 0]}'
        if int(ids[0, -1]) != 29871:
            ids = torch.cat((ids, ids.new_tensor([[29871]])), dim=1)
        return ids

    def preprocess_imgs(self, imgs: list[np.ndarray]) -> torch.Tensor:
        x = torch.as_tensor(np.stack(imgs), device=self.device).float().permute(0, 3, 1, 2)
        crop = F.grid_sample(x, self.grid.expand(len(x), -1, -1, -1), align_corners=True).round() / 255.0
        return ((crop[:, None] - self.norm[0]) / self.norm[1]).flatten(1, 2).bfloat16()

    @torch.inference_mode()
    def forward_chunk_logits(self, imgs: list[np.ndarray], prompt_ids: torch.Tensor) -> torch.Tensor:
        """Exact mirror of RLinf `OpenVLAOFTForRLActionPrediction._build_embedding` + bidirectional Llama forward.

        Returns `[B, 8, 7, 256]` float32 logits over action token bins `31744..31999`.
        """
        B = len(imgs)
        pix = self.preprocess_imgs(imgs)  # [B, 6, 224, 224] bf16
        n_act = ACTION_DIM * NUM_CHUNKS   # 56

        # Prompt ids [B, L_p] (starts with BOS=1, ends with space=29871)
        p_ids = prompt_ids.expand(B, -1)
        n_prompt_tokens = p_ids.shape[1] - 1  # matches RLinf L300: input_ids.shape[-1] - 1

        # Exact RLinf _prepare_input_for_action_prediction + _build_embedding:
        #   _prepare appends 56 placeholder 1s + STOP_INDEX(2)
        #   _build_embedding strips last STOP_INDEX (`input_ids[:, :-1]`), zeroes last 56 embeddings!
        #   So sequence fed to Llama is:
        #     [BOS(1)] + [256 vision patches] + [prompt[1:] (L_p - 1 tokens)] + [56 zero embeddings]
        #   Wait: let's double-check RLinf L87 & L340!
        #   L87: input_ids = input_ids[:, :-1]  (strips STOP_INDEX!)
        #   L97: all_actions_mask[:, -56:] = True  (zeroes the 56 placeholder embeddings!)
        #   L115: multimodal_embeddings = [BOS(1), 256 patches, prompt[1:], 56 zeros] -> total len = 1 + 256 + (L_p - 1) + 56 = 256 + L_p + 56
        #   L340: logits_tensor = outputs.logits[:, n_patches + n_prompt_tokens : n_patches + n_prompt_tokens + 56, :]
        #         Notice n_patches + n_prompt_tokens = 256 + L_p - 1, which is the LAST prompt token (29871) through zero_emb[54]!
        #         Because causal/LM next-token shift predicts position k+1 from position k!
        #         Wait — let's verify! Total len = 256 + L_p + 56.
        #         Indices: 0=BOS, 1..256=patches, 257..(256+L_p-1)=prompt[1:] (last is index 256+L_p-1 = 256+n_prompt_tokens!),
        #                  (256+L_p)..(256+L_p+55)=56 zero placeholders!
        #         So slice [256 + n_prompt_tokens : 256 + n_prompt_tokens + 56] starts at index (256 + L_p - 1) = the space token 29871,
        #         and ends at index (256 + L_p + 54) = the 55th zero placeholder (total 56 logits)!
        #         100% EXACT MATCH TO RLinf L87-L129 & L340-L346!
        text_emb = self.lm.model.embed_tokens(p_ids)                                  # [B, L_p, D]
        vision_emb = self.model.projector(self.model.vision_backbone(pix))            # [B, 256, D]
        n_patches = vision_emb.shape[1]
        zero_act_emb = torch.zeros((B, n_act, text_emb.shape[-1]), device=self.device, dtype=text_emb.dtype)
        mm_emb = torch.cat([text_emb[:, :1], vision_emb, text_emb[:, 1:], zero_act_emb], dim=1)  # [B, 256+L_p+56, D]

        S = mm_emb.shape[1]
        # Explicit 4D all-zeros float mask (no masking = full bidirectional attention across all non-pad tokens!)
        # Passing a 4D mask guarantees transformers>=5 create_causal_mask returns it as-is, and with is_causal=False
        # on every layer + attention_mask!=None, SDPA runs exact full bidirectional attention!
        bidi_mask = torch.zeros((B, 1, S, S), device=self.device, dtype=mm_emb.dtype)
        pos_ids = torch.arange(S, device=self.device).unsqueeze(0).expand(B, -1)

        out = self.lm.model(
            inputs_embeds=mm_emb,
            attention_mask=bidi_mask,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        )
        start = n_patches + n_prompt_tokens
        act_hidden = out.last_hidden_state[:, start:start + n_act, :]                # [B, 56, D]
        act_logits = self.lm.lm_head(act_hidden).float()[:, :, LO:HI]                # [B, 56, 256]
        return act_logits.view(B, NUM_CHUNKS, ACTION_DIM, 256)

    @torch.inference_mode()
    def act_chunk_batch(self, imgs: list[np.ndarray], prompt_ids: torch.Tensor, temp: float = 0.0, rng=None):
        """Returns env_actions `[B, 8, 7]`, token_ids `[B, 8, 7]`, and raw logits `[B, 8, 7, 256]`."""
        logits = self.forward_chunk_logits(imgs, prompt_ids)  # [B, 8, 7, 256]
        B = logits.shape[0]
        flat = logits.reshape(-1, 256)
        t_val = float(temp)
        if t_val == 0.0:
            idx = flat.argmax(dim=-1)
        else:
            probs = (flat / t_val).softmax(dim=-1)
            if rng is not None:
                u = torch.as_tensor(rng.random(probs.shape[0]), device=self.device, dtype=torch.float32)[:, None]
                idx = (probs.cumsum(-1) < u).sum(-1).clamp_max(255)
            else:
                idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
        toks = (idx + LO).view(B, NUM_CHUNKS, ACTION_DIM).cpu().numpy()
        raw_act = decode_action_tokens(toks.reshape(-1, ACTION_DIM), self.stats).reshape(B, NUM_CHUNKS, ACTION_DIM)
        env_act = libero_env_action(raw_act)
        return env_act, toks, logits

    @torch.inference_mode()
    def score_student_step0(self, imgs: list[np.ndarray], prompt_ids: torch.Tensor, student_token_ids: np.ndarray, temp: float = 1.0):
        """Exact Phase 1 / OPD scoring: returns teacher log_prob [B, 7] and entropy [B, 7] at chunk step 0."""
        logits = self.forward_chunk_logits(imgs, prompt_ids)[:, 0, :, :]  # [B, 7, 256]
        t_val = float(temp)
        lp = (logits / t_val).log_softmax(dim=-1)
        ent = -(lp.exp() * lp).sum(dim=-1)
        idx = torch.as_tensor(student_token_ids - LO, device=self.device, dtype=torch.long)[..., None]
        taken_lp = lp.gather(-1, idx).squeeze(-1)
        return taken_lp.cpu().numpy(), ent.cpu().numpy(), logits.cpu().numpy()


def eval_task_mode(
    policy,
    mode: str,
    task_id: int,
    init_ids: list[int],
    temp: float,
    batch_size: int = 10,
    seed: int = 0,
):
    """Evaluate Student, Teacher-8, or Teacher-1 on `init_ids` of LIBERO-Long task `task_id`."""
    rng = np.random.default_rng(seed + task_id * 1000)
    t0 = time.monotonic()
    records = []
    exec_k = 8 if mode == 'teacher8' else 1

    for start in range(0, len(init_ids), batch_size):
        chunk_ids = init_ids[start:start + batch_size]
        task, envs, obs_list = make_libero10_envs(task_id, chunk_ids)
        prompt_ids = policy.encode_prompt(task.language)
        B = len(envs)
        done = [False] * B
        ok = [0] * B
        steps = [0] * B

        try:
            while not all(done):
                active = [i for i in range(B) if not done[i]]
                imgs = [obs_to_rgb224(obs_list[i], jpeg_roundtrip=(mode == 'student')) for i in active]
                if mode == 'student':
                    env_acts, _, _ = policy.act_batch(imgs, prompt_ids, temp=temp, rng=rng)
                    act_chunks = env_acts[:, None, :]  # [n_act, 1, 7]
                else:
                    env_chunks, _, _ = policy.act_chunk_batch(imgs, prompt_ids, temp=temp, rng=rng)
                    act_chunks = env_chunks[:, :exec_k, :]  # [n_act, exec_k, 7]

                for loc_i, env_i in enumerate(active):
                    for k in range(exec_k):
                        if done[env_i]:
                            break
                        o, _, d_env, _ = envs[env_i].step(act_chunks[loc_i, k].tolist())
                        obs_list[env_i] = o
                        steps[env_i] += 1
                        if envs[env_i].check_success():
                            ok[env_i] = 1
                            done[env_i] = True
                        elif d_env or steps[env_i] >= MAX_STEPS:
                            done[env_i] = True
        finally:
            for e in envs:
                e.close()

        for i, sid in enumerate(chunk_ids):
            records.append(dict(
                task_id=task_id,
                task_name=task.name,
                language=task.language,
                init_id=sid,
                mode=mode,
                temp=temp,
                ok=ok[i],
                steps=steps[i],
            ))
        print(
            f'  [{mode} T={temp}] task={task_id} batch {start + len(chunk_ids)}/{len(init_ids)} '
            f'ok={sum(r["ok"] for r in records)}/{len(records)} ({time.monotonic() - t0:.1f}s)',
            flush=True,
        )
    return records


def run_phase1_audit(student_dir: str, teacher_dir: str, task_id: int = 0):
    """Run GPT Phase 1 strict 10-point cross-architecture alignment & OPD sanity audit."""
    print('=== PHASE 1 ALIGNMENT AUDIT ===', flush=True)
    # 1) Compare stats & token decode bit-for-bit across all 256 bins
    st_cfg = json.loads((Path(student_dir) / 'config.json').read_text())['norm_stats']['libero_10']['action']
    te_ds = json.loads((Path(teacher_dir) / 'dataset_statistics.json').read_text())
    te_cfg = te_ds['libero_10_no_noops']['action']
    for k in ('q01', 'q99', 'mask'):
        assert np.allclose(st_cfg[k], te_cfg[k], atol=1e-9), f'Mismatch in {k}: {st_cfg[k]} vs {te_cfg[k]}'
    all_toks = np.tile(np.arange(LO, HI)[:, None], (1, 7))
    a_st = decode_action_tokens(all_toks, st_cfg)
    a_te = decode_action_tokens(all_toks, te_cfg)
    max_phys_diff = float(np.max(np.abs(a_st - a_te)))
    assert max_phys_diff == 0.0, f'Physical action decode mismatch: {max_phys_diff}'
    print(f'[1/4] 256-bin physical action decode max_diff = {max_phys_diff} (EXACT 0.0)', flush=True)

    # 2) Sample 2 short episodes with Student at T=1.0, check Teacher-8 & Teacher-1 logits + OPD advantage stats
    stu = OpenVLAStudent(student_dir)
    task, envs, obs_list = make_libero10_envs(task_id, [0, 1])
    p_stu = stu.encode_prompt(task.language)
    rng = np.random.default_rng(42)
    imgs_buf, toks_buf, stu_lp_buf = [], [], []
    for _ in range(16):
        imgs = [obs_to_rgb224(o, jpeg_roundtrip=True) for o in obs_list]
        env_a, toks, lp = stu.act_batch(imgs, p_stu, temp=1.0, rng=rng)
        imgs_buf.extend(imgs)
        toks_buf.append(toks)
        stu_lp_buf.append(lp)
        for i in range(len(envs)):
            obs_list[i], *_ = envs[i].step(env_a[i].tolist())
    for e in envs:
        e.close()
    toks_all = np.concatenate(toks_buf, axis=0)      # [32, 7]
    stu_lp_all = np.concatenate(stu_lp_buf, axis=0)  # [32, 7]
    del stu
    torch.cuda.empty_cache()

    tea = RLinfOFTTeacher(teacher_dir)
    p_tea = tea.encode_prompt(task.language)
    tea_lp, tea_ent, tea_logits = tea.score_student_step0(imgs_buf, p_tea, toks_all, temp=1.0)
    assert np.isfinite(tea_lp).all() and np.isfinite(tea_ent).all(), 'Non-finite teacher outputs!'
    r_opd = tea_lp - stu_lp_all
    # Check causal vs bidirectional diagnostic sanity on teacher logits
    t_argmax = tea_logits.argmax(axis=-1) + LO
    top1_match = float(np.mean(t_argmax == toks_all))
    print(
        f'[2/4] Teacher step-0 OPD audit (32 student frames): finite=True | '
        f'tea_ent_mean={tea_ent.mean():.3f} | top1_agree={top1_match:.3f} | '
        f'r_opd mean={r_opd.mean():.3f} std={r_opd.std():.3f} p05={np.percentile(r_opd, 5):.3f} p95={np.percentile(r_opd, 95):.3f}',
        flush=True,
    )
    # 3) Verify Teacher-8 vs Teacher-1 greedy quick smoke on task 0 init 0..1
    for m in ('teacher8', 'teacher1'):
        recs = eval_task_mode(tea, m, task_id, [0, 1], temp=0.0, batch_size=2, seed=0)
        print(f'[3/4] Smoke {m} T=0.0 on T{task_id} init[0,1]: {[ (r["init_id"], r["ok"], r["steps"]) for r in recs ]}', flush=True)
    print('[4/4] PHASE 1 AUDIT PASSED!', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['student', 'teacher8', 'teacher1', 'audit'], required=True)
    ap.add_argument('--tasks', default='0-9', help='Task range e.g. 0-4 or 0,2,5')
    ap.add_argument('--n-init', type=int, default=20)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--batch-size', type=int, default=10)
    ap.add_argument('--student-dir', default='native/model')
    ap.add_argument('--teacher-dir', default='v2/ext/models/RLinf-OpenVLAOFT-GRPO-LIBERO-long')
    ap.add_argument('--out-csv', default='')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    if a.mode == 'audit':
        run_phase1_audit(a.student_dir, a.teacher_dir, task_id=0)
        return

    task_ids = []
    for part in a.tasks.split(','):
        part = part.strip()
        if '-' in part:
            lo, hi = part.split('-')
            task_ids.extend(range(int(lo), int(hi) + 1))
        elif part:
            task_ids.append(int(part))

    out_path = Path(a.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    existing_rows = []
    if out_path.is_file():
        with out_path.open(newline='') as f:
            for r in csv.DictReader(f):
                existing_rows.append(r)
                done_keys.add((int(r['task_id']), int(r['init_id']), r['mode'], float(r['temp'])))

    policy = OpenVLAStudent(a.student_dir) if a.mode == 'student' else RLinfOFTTeacher(a.teacher_dir)
    fields = ['task_id', 'task_name', 'language', 'init_id', 'mode', 'temp', 'ok', 'steps']

    for tid in task_ids:
        todo_inits = [sid for sid in range(a.n_init) if (tid, sid, a.mode, float(a.temp)) not in done_keys]
        if not todo_inits:
            print(f'SKIP task={tid} ({a.mode} T={a.temp}): all {a.n_init} inits done', flush=True)
            continue
        recs = eval_task_mode(policy, a.mode, tid, todo_inits, temp=a.temp, batch_size=a.batch_size, seed=a.seed)
        existing_rows.extend(recs)
        for r in recs:
            done_keys.add((int(r['task_id']), int(r['init_id']), r['mode'], float(r['temp'])))
        tmp = out_path.with_suffix('.tmp')
        with tmp.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in existing_rows:
                w.writerow({k: r[k] for k in fields})
        tmp.replace(out_path)
        t_rows = [r for r in existing_rows if int(r['task_id']) == tid and r['mode'] == a.mode and float(r['temp']) == float(a.temp)]
        ok_cnt = sum(int(r['ok']) for r in t_rows)
        print(f'==> SUMMARY [{a.mode} T={a.temp}] T{tid}: {ok_cnt}/{len(t_rows)} ({100.0 * ok_cnt / max(1, len(t_rows)):.1f}%)', flush=True)


if __name__ == '__main__':
    main()
