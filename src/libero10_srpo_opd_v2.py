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

    # Verify decoupled SRPO (GRPO PPO + Native OPD PG) gradient equivalence and branch norm math
    try:
        import torch
        torch.manual_seed(0)
        w = torch.randn(4, 16, requires_grad=True)
        x_g = torch.randn(2, 4)
        x_o = torch.randn(3, 4)
        tok_g = torch.tensor([1, 5])
        tok_o = torch.tensor([2, 7, 3])
        old_lp_g = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1).detach() - 0.05
        adv_g = torch.tensor([1.2, 0.8])
        adv_o = torch.tensor([-2.5, 0.4, -7.3])  # unclipped raw teacher_lp - old_lp
        lam = 1.0
        n_tot = float(len(tok_g) + len(tok_o))

        # Joint reference loss
        lp_g = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_g = (lp_g - old_lp_g).exp()
        loss_g_ref = -torch.minimum(ratio_g * adv_g, ratio_g.clamp(0.8, 1.28) * adv_g).sum() / n_tot
        lp_o = (x_o @ w).log_softmax(-1).gather(-1, tok_o[:, None]).squeeze(-1)
        loss_o_ref = -lam * (lp_o * adv_o).sum() / n_tot
        (loss_g_ref + loss_o_ref).backward()
        g_joint = w.grad.detach().clone()

        # Disjoint branch accumulation with CPU stash (exact method used in ppo_update_round)
        w.grad = None
        lp_o2 = (x_o @ w).log_softmax(-1).gather(-1, tok_o[:, None]).squeeze(-1)
        (-lam * (lp_o2 * adv_o).sum() / n_tot).backward()
        gn_o = float(w.grad.detach().float().norm().item())
        stash_o = w.grad.detach().cpu().clone()

        w.grad = None
        lp_g2 = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_g2 = (lp_g2 - old_lp_g).exp()
        (-torch.minimum(ratio_g2 * adv_g, ratio_g2.clamp(0.8, 1.28) * adv_g).sum() / n_tot).backward()
        gn_g = float(w.grad.detach().float().norm().item())
        dot = float((w.grad.detach().float() * stash_o.float()).sum().item())
        cos = dot / (gn_g * gn_o + 1e-12)
        w.grad.add_(stash_o)

        max_diff = float((w.grad - g_joint).abs().max().item())
        assert max_diff < 1e-6, f'Decoupled grad mismatch: {max_diff}'
        assert gn_g > 0 and gn_o > 0 and -1.0001 <= cos <= 1.0001

        # Verify EMA dynamic gradient balancing rules (first init, 0.9 decay, [0.05, 1.0] clamp, skip on empty/near-zero)
        st = {'ema': None}
        lam_eff_1, ema_upd_1, lam_raw_1 = _update_ema_grad_balance(st, 0.30, 3.00, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert ema_upd_1 and abs(lam_raw_1 - 0.10) < 1e-6 and abs(st['ema'] - 0.10) < 1e-6 and abs(lam_eff_1 - 0.10) < 1e-6
        lam_eff_2, ema_upd_2, lam_raw_2 = _update_ema_grad_balance(st, 0.60, 3.00, 0.9, 0.05, 1.0, 1e-8, 1.0)
        expected_ema2 = 0.9 * lam_raw_1 + 0.1 * lam_raw_2
        assert ema_upd_2 and abs(st['ema'] - expected_ema2) < 1e-6 and abs(lam_eff_2 - expected_ema2) < 1e-6
        # Skip on empty/near-zero branch
        lam_eff_3, ema_upd_3, lam_raw_3 = _update_ema_grad_balance(st, 0.0, 3.00, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert (not ema_upd_3) and lam_raw_3 is None and abs(st['ema'] - expected_ema2) < 1e-6 and abs(lam_eff_3 - expected_ema2) < 1e-6
        # Clamp checks (< 0.05 and > 1.0)
        st_lo = {'ema': None}
        lam_lo, _, _ = _update_ema_grad_balance(st_lo, 0.01, 10.0, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert abs(lam_lo - 0.05) < 1e-9
        st_hi = {'ema': None}
        lam_hi, _, _ = _update_ema_grad_balance(st_hi, 5.0, 1.0, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert abs(lam_hi - 1.0) < 1e-9
        # Verify merged weighted gradient equals exact analytical g_GRPO + lam_eff * g_OPD
        w.grad = None
        lp_gb = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_gb = (lp_gb - old_lp_g).exp()
        loss_gb = -torch.minimum(ratio_gb * adv_g, ratio_gb.clamp(0.8, 1.28) * adv_g).sum() / n_tot
        lp_ob = (x_o @ w).log_softmax(-1).gather(-1, tok_o[:, None]).squeeze(-1)
        loss_ob = -(lp_ob * adv_o).sum() / n_tot
        (loss_gb + lam_eff_2 * loss_ob).backward()
        g_bal_ref = w.grad.detach().clone()
        w.grad = None
        lp_g3 = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_g3 = (lp_g3 - old_lp_g).exp()
        (-torch.minimum(ratio_g3 * adv_g, ratio_g3.clamp(0.8, 1.28) * adv_g).sum() / n_tot).backward()
        w.grad.add_(stash_o * lam_eff_2)
        bal_diff = float((w.grad - g_bal_ref).abs().max().item())
        assert bal_diff < 1e-6, f'EMA balanced grad mismatch: {bal_diff}'

        # Verify Exact 256-bin Reverse-KL equals Rao-Blackwellized expectation of Sampled RKL & Exact JS analytical grad
        z = torch.randn(256, requires_grad=True)
        q_lp = torch.randn(256).log_softmax(-1)
        s_lp = z.log_softmax(-1)
        s_p = s_lp.exp()
        rkl_exact = (s_p * (s_lp - q_lp)).sum()
        g_exact_rkl = torch.autograd.grad(rkl_exact, z, retain_graph=True)[0]
        # Analytical Rao-Blackwellized expectation of Sampled RKL gradient: p_j * (log(p_j/q_j) - D_KL(p||q))
        g_rb_expected = s_p.detach() * ((s_lp.detach() - q_lp) - rkl_exact.detach())
        rkl_grad_diff = float((g_exact_rkl - g_rb_expected).abs().max().item())
        assert rkl_grad_diff < 1e-6, f'Exact RKL Rao-Blackwell grad mismatch: {rkl_grad_diff}'

        q_p = q_lp.exp()
        log_m = torch.log((0.5 * (s_p + q_p)).clamp_min(1e-12))
        js_exact = 0.5 * (s_p * (s_lp - log_m)).sum() + 0.5 * (q_p * (q_lp - log_m)).sum()
        g_exact_js = torch.autograd.grad(js_exact, z)[0]
        dkl_pm = (s_p.detach() * (s_lp.detach() - log_m.detach())).sum()
        g_js_expected = 0.5 * s_p.detach() * ((s_lp.detach() - log_m.detach()) - dkl_pm)
        js_grad_diff = float((g_exact_js - g_js_expected).abs().max().item())
        assert js_grad_diff < 1e-6, f'Exact JS analytical grad mismatch: {js_grad_diff}'

        print(f'DECOUPLED SRPO + NATIVE OPD + EMA + EXACT RKL/JS TESTS PASSED! max_diff={max_diff:.2e} bal_diff={bal_diff:.2e} rkl_rb_diff={rkl_grad_diff:.2e} js_diff={js_grad_diff:.2e}')
    except ImportError:
        print('torch not installed; skipped decoupled grad test.')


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
        allow_offload: bool = True,
    ):
        torch, F, _, LoraConfig, PeftModel, get_peft_model, LlamaTokenizerFast, OpenVLAConfig, OpenVLAForActionPrediction = _import_runtime()
        self.torch = torch
        self.F = F
        t0 = time.monotonic()
        self.model_dir = str(model_dir)
        self.is_student = is_student
        self.allow_offload = allow_offload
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
        if not self.allow_offload:
            return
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
    need_full_dist = opd_loss in ('exact_rkl', 'exact_fkl', 'exact_js')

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
                if opd_clip > 0.0:
                    opd_adv_list[ti][m] = np.clip(raw_diff, -opd_clip, opd_clip)
                else:
                    opd_adv_list[ti][m] = raw_diff.astype(np.float32)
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
                'n_valid_toks': float(tr.valid_mask[m].sum()),
                'adv_pg': adv_pg,
                'adv_grpo': np.full((NUM_CHUNKS, ACTION_DIM), gw * g_adv, dtype=np.float32) if use_g else None,
                'adv_opd': opd_adv_list[ti][m] if (use_o and opd_loss == 'native_opd') else None,
                'has_pg': use_g or (use_o and opd_loss == 'sampled_ppo'),
                'has_grpo': bool(use_g),
                'has_native_opd': bool(use_o and opd_loss in ('native_opd', 'exact_rkl', 'exact_js')),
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
            'opd_reverse_kl_est': float((-raw_cat).mean()),
            'opd_raw_std': float(raw_cat.std()),
            'opd_raw_p05': float(np.percentile(raw_cat, 5)),
            'opd_raw_p50': float(np.percentile(raw_cat, 50)),
            'opd_raw_p95': float(np.percentile(raw_cat, 95)),
            'opd_pos_frac': float((raw_cat > 0).mean()),
            'opd_clip_frac': float((np.abs(raw_cat) >= opd_clip).mean()) if opd_clip > 0.0 else 0.0,
            'teacher_ent_mean': float(np.concatenate(teacher_ents).mean()),
        }
    else:
        opd_stats = {
            'opd_raw_mean': 0.0, 'opd_reverse_kl_est': 0.0, 'opd_raw_std': 0.0,
            'opd_raw_p05': 0.0, 'opd_raw_p50': 0.0, 'opd_raw_p95': 0.0,
            'opd_pos_frac': 0.0, 'opd_clip_frac': 0.0, 'teacher_ent_mean': 0.0,
        }

    total_valid_toks = int(sum(int(tr.valid_mask.sum()) for tr in trajs))
    succ_valid_toks = int(sum(int(tr.valid_mask.sum()) for tr in trajs if tr.reward >= 0.5))
    nonzero_grpo_valid_toks = int(sum(int(it['n_valid_toks']) for it in samples if it['has_grpo']))
    n_groups = len(by_group)

    stats = {
        'n_trajs': len(trajs),
        'n_succ': int(sum(tr.reward >= 0.5 for tr in trajs)),
        'n_fail': int(sum(tr.reward < 0.5 for tr in trajs)),
        'rollout_sr': float(np.mean([tr.reward for tr in trajs])),
        'env_steps': int(sum(tr.env_steps for tr in trajs)),
        'total_chunks': total_chunks,
        'succ_chunks': total_succ_chunks,
        'fail_chunks': total_fail_chunks,
        'total_valid_toks': total_valid_toks,
        'succ_valid_toks': succ_valid_toks,
        'nonzero_grpo_valid_toks': nonzero_grpo_valid_toks,
        'succ_token_frac': succ_valid_toks / max(total_valid_toks, 1),
        'nonzero_grpo_token_frac': nonzero_grpo_valid_toks / max(total_valid_toks, 1),
        'n_all_succ_groups': n_all_succ,
        'n_mixed_groups': n_mixed,
        'n_all_fail_groups': n_all_fail,
        'all_succ_group_frac': n_all_succ / max(n_groups, 1),
        'mixed_group_frac': n_mixed / max(n_groups, 1),
        'all_fail_group_frac': n_all_fail / max(n_groups, 1),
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


def _grad_l2_norm(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


def _update_ema_grad_balance(
    state: dict,
    raw_grpo_gn: float,
    raw_opd_gn: float,
    decay: float,
    min_lam: float,
    max_lam: float,
    eps: float,
    default_lam: float,
) -> tuple[float, bool, Optional[float]]:
    """Updates EMA of lambda_raw = ||g_GRPO|| / (||g_OPD|| + eps) cleanly.

    - First valid ratio initializes EMA directly.
    - Subsequent valid steps apply ema = decay * ema + (1 - decay) * lambda_raw.
    - Empty branch or near-zero gradient (<= eps) skips EMA update.
    - Returns (clamped lambda_eff, ema_updated, lambda_raw_or_None).
    """
    if raw_grpo_gn > eps and raw_opd_gn > eps:
        lam_raw = raw_grpo_gn / (raw_opd_gn + eps)
        if state['ema'] is None:
            state['ema'] = lam_raw
        else:
            state['ema'] = decay * state['ema'] + (1.0 - decay) * lam_raw
        lam_eff = min(max(state['ema'], min_lam), max_lam)
        return lam_eff, True, lam_raw
    lam_eff = min(max(state['ema'], min_lam), max_lam) if state['ema'] is not None else default_lam
    return lam_eff, False, None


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
    agg_mode: str = 'traj_mean',
    grad_balance: str = 'none',
    grad_bal_state: Optional[dict] = None,
    grad_bal_ema_decay: float = 0.9,
    grad_bal_min_lam: float = 0.05,
    grad_bal_max_lam: float = 1.0,
    grad_bal_eps: float = 1e-8,
) -> dict:
    """Phase 3: Reload Student to GPU and run clipped PPO/GRPO + OPD updates.

    Supports:
      - `opd_loss == 'native_opd'`: Strictly decoupled loss
            L = L_GRPO^succ (PPO-clipped surrogate) + lam_eff * L_NativeOPD^fail (-log pi * sg(r_OPD))
        with zero-extra-VRAM disjoint branch gradient-norm & cosine tracking, plus optional
        `grad_balance == 'ema_ratio'` dynamic EMA ratio balancing.
      - Legacy `sampled_ppo`, `exact_rkl`, `exact_fkl` modes preserved unchanged.
      - `kl_stop <= 0.0` disables early stopping while preserving full KL monitoring.
    """
    torch = student.torch
    if not samples:
        return {
            'opt_steps': 0, 'loss': 0.0, 'grpo_loss': 0.0, 'opd_loss_val': 0.0,
            'approx_kl': 0.0, 'max_kl': 0.0, 'skipped_mb_kl': None,
            'clip_frac': 0.0, 'grad_norm': 0.0,
            'raw_grpo_grad_norm': 0.0, 'raw_opd_grad_norm': 0.0,
            'grpo_grad_norm': 0.0, 'opd_grad_norm': 0.0,
            'weighted_grpo_grad_norm': 0.0, 'weighted_opd_grad_norm': 0.0,
            'grad_norm_ratio': None, 'weighted_grad_norm_ratio': None, 'grad_cosine': None,
            'lambda_raw_mean': None, 'lambda_eff_mean': lam_opd,
            'lambda_ema_end': grad_bal_state['ema'] if grad_bal_state is not None else None,
            'step_metrics': [],
            'step0_ratio_max_err': None, 'kl_stopped': False, 'train_gpu_sec': 0.0,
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

    losses, grpo_losses, opd_losses = [], [], []
    kls, clip_fracs, gnorms = [], [], []
    raw_grpo_gnorms, raw_opd_gnorms = [], []
    grpo_gnorms, opd_gnorms, gn_ratios, w_gn_ratios, grad_cosines = [], [], [], [], []
    lam_raws, lam_effs = [], []
    step_metrics: list[dict] = []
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
            mb_valid_toks = sum(samples[i]['n_valid_toks'] for i in idxs)
            if mb_weight_sum <= 0 or mb_valid_toks <= 0:
                continue

            mb_succ_toks = sum(samples[i]['n_valid_toks'] for i in idxs if samples[i]['reward'] >= 0.5)
            mb_grpo_toks = sum(samples[i]['n_valid_toks'] for i in idxs if samples[i]['has_grpo'])

            mb_loss_val = 0.0
            mb_grpo_loss_val = 0.0
            mb_opd_loss_val = 0.0
            mb_kl_num = 0.0
            mb_clip_num = 0.0
            mb_clip_denom = 0
            mb_tok_cnt = 0
            raw_grpo_gn = 0.0
            raw_opd_gn = 0.0
            step_grpo_gn = 0.0
            step_opd_gn = 0.0
            step_grad_cos: Optional[float] = None
            step_lam_raw: Optional[float] = None
            step_lam_eff = lam_opd
            step_ema_updated = False

            if opd_loss in ('native_opd', 'exact_rkl', 'exact_js'):
                def _run_native_branch(branch_idxs: list[int], branch_kind: str, opd_scale: float = 1.0) -> float:
                    nonlocal step0_ratio_max_err, mb_kl_num, mb_clip_num, mb_clip_denom, mb_tok_cnt
                    b_loss = 0.0
                    by_inst_b: dict[str, list[int]] = {}
                    for i in branch_idxs:
                        by_inst_b.setdefault(samples[i]['instruction'], []).append(int(i))
                    for inst, inst_idxs in by_inst_b.items():
                        p_cpu = student.encode_prompt_cpu(inst)
                        for s in range(0, len(inst_idxs), micro_batch_size):
                            sub_i = inst_idxs[s:s + micro_batch_size]
                            imgs = [samples[i]['img'] for i in sub_i]
                            toks = torch.as_tensor(np.stack([samples[i]['token_ids'] for i in sub_i]), device=student.device, dtype=torch.long)
                            old_lp = torch.as_tensor(np.stack([samples[i]['old_log_probs'] for i in sub_i]), device=student.device, dtype=torch.float32)
                            vm = torch.as_tensor(np.stack([samples[i]['valid_mask'] for i in sub_i]), device=student.device, dtype=torch.float32)

                            logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_batch_size)
                            lp_all = (logits / t_val).log_softmax(dim=-1)
                            new_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1)

                            def _opd_tok_loss():
                                if opd_loss == 'native_opd':
                                    adv_o = torch.as_tensor(np.stack([samples[i]['adv_opd'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                    return -opd_scale * new_lp * adv_o
                                t_lp_all = torch.as_tensor(np.stack([samples[i]['tea_lp_all'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                s_p = lp_all.exp()
                                if opd_loss == 'exact_rkl':
                                    tok_div = (s_p * (lp_all - t_lp_all)).sum(dim=-1)
                                else:  # exact_js
                                    t_p = t_lp_all.exp()
                                    log_m = torch.log((0.5 * (s_p + t_p)).clamp_min(1e-12))
                                    tok_div = 0.5 * (s_p * (lp_all - log_m)).sum(dim=-1) + 0.5 * (t_p * (t_lp_all - log_m)).sum(dim=-1)
                                return opd_scale * tok_div

                            if branch_kind == 'opd':
                                with torch.no_grad():
                                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                                    ratio = log_ratio.exp()
                                tok_loss = _opd_tok_loss() * vm
                            elif branch_kind == 'grpo':
                                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                                ratio = log_ratio.exp()
                                adv_g = torch.as_tensor(np.stack([samples[i]['adv_grpo'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                surr1 = ratio * adv_g
                                surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_g
                                tok_loss = -torch.minimum(surr1, surr2) * vm
                            else:
                                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                                ratio = log_ratio.exp()
                                adv_g = torch.as_tensor(np.stack([samples[i]['adv_grpo'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                surr1 = ratio * adv_g
                                surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_g
                                tok_loss = (-torch.minimum(surr1, surr2) + _opd_tok_loss()) * vm

                            if total_opt_steps == 0:
                                vm_bool = vm > 0.5
                                if vm_bool.any():
                                    err = float((ratio.detach()[vm_bool] - 1.0).abs().max().item())
                                    step0_ratio_max_err = err if step0_ratio_max_err is None else max(step0_ratio_max_err, err)

                            if agg_mode == 'token_mean':
                                micro_loss = tok_loss.sum() / mb_valid_toks
                            else:
                                w = torch.as_tensor([samples[i]['weight'] / mb_weight_sum for i in sub_i], device=student.device, dtype=torch.float32)
                                vm_denom = vm.sum(dim=(1, 2)).clamp_min(1.0)
                                micro_loss = ((tok_loss.sum(dim=(1, 2)) / vm_denom) * w).sum()

                            micro_loss.backward()
                            b_loss += float(micro_loss.detach().item())

                            with torch.no_grad():
                                r_det = ratio.detach()
                                lr_det = log_ratio.detach()
                                k3 = (r_det - 1.0 - lr_det) * vm
                                mb_kl_num += float(k3.sum().item())
                                n_tok = int(vm.sum().item())
                                mb_tok_cnt += n_tok
                                if branch_kind in ('grpo', 'both'):
                                    clipped = (((r_det < 1.0 - clip_low) | (r_det > 1.0 + clip_high)).float()) * vm
                                    mb_clip_num += float(clipped.sum().item())
                                    mb_clip_denom += n_tok
                    return b_loss

                opd_idxs = [int(i) for i in idxs if samples[i]['has_native_opd'] and not samples[i]['has_grpo']]
                grpo_idxs = [int(i) for i in idxs if samples[i]['has_grpo'] and not samples[i]['has_native_opd']]
                both_idxs = [int(i) for i in idxs if samples[i]['has_grpo'] and samples[i]['has_native_opd']]

                use_ema_bal = (grad_balance == 'ema_ratio')
                if use_ema_bal and grad_bal_state is None:
                    grad_bal_state = {'ema': None}

                if opd_idxs and grpo_idxs and not both_idxs:
                    # Compute RAW unweighted OPD gradient first (scale=1.0), stash on CPU (0 extra GPU VRAM)
                    raw_opd_loss = _run_native_branch(opd_idxs, 'opd', opd_scale=1.0)
                    raw_opd_gn = _grad_l2_norm(lora_params)
                    stashed_opd = [p.grad.detach().cpu().clone() if p.grad is not None else None for p in lora_params]
                    optimizer.zero_grad(set_to_none=True)

                    # Compute RAW GRPO gradient
                    mb_grpo_loss_val = _run_native_branch(grpo_idxs, 'grpo')
                    raw_grpo_gn = _grad_l2_norm(lora_params)

                    if use_ema_bal:
                        step_lam_eff, step_ema_updated, step_lam_raw = _update_ema_grad_balance(
                            grad_bal_state, raw_grpo_gn, raw_opd_gn,
                            grad_bal_ema_decay, grad_bal_min_lam, grad_bal_max_lam, grad_bal_eps, lam_opd,
                        )
                    else:
                        step_lam_eff = lam_opd
                        step_lam_raw = (raw_grpo_gn / (raw_opd_gn + grad_bal_eps)) if (raw_grpo_gn > grad_bal_eps and raw_opd_gn > grad_bal_eps) else None

                    step_grpo_gn = raw_grpo_gn
                    step_opd_gn = step_lam_eff * raw_opd_gn
                    mb_opd_loss_val = step_lam_eff * raw_opd_loss

                    dot_prod = 0.0
                    for p, g_cpu in zip(lora_params, stashed_opd):
                        if g_cpu is None:
                            continue
                        g_gpu = g_cpu.to(p.device)
                        if p.grad is None:
                            p.grad = g_gpu * step_lam_eff
                        else:
                            dot_prod += float((p.grad.detach().float() * g_gpu.float()).sum().item())
                            p.grad.add_(g_gpu, alpha=step_lam_eff)
                        del g_gpu
                    del stashed_opd
                    if raw_grpo_gn > 1e-12 and raw_opd_gn > 1e-12:
                        step_grad_cos = dot_prod / (raw_grpo_gn * raw_opd_gn)
                    mb_loss_val = mb_grpo_loss_val + mb_opd_loss_val
                else:
                    if opd_idxs and not grpo_idxs and not both_idxs:
                        raw_opd_loss = _run_native_branch(opd_idxs, 'opd', opd_scale=1.0)
                        raw_opd_gn = _grad_l2_norm(lora_params)
                        if use_ema_bal:
                            step_lam_eff, step_ema_updated, step_lam_raw = _update_ema_grad_balance(
                                grad_bal_state, 0.0, raw_opd_gn,
                                grad_bal_ema_decay, grad_bal_min_lam, grad_bal_max_lam, grad_bal_eps, lam_opd,
                            )
                        else:
                            step_lam_eff = lam_opd
                        if step_lam_eff != 1.0:
                            for p in lora_params:
                                if p.grad is not None:
                                    p.grad.mul_(step_lam_eff)
                        step_opd_gn = step_lam_eff * raw_opd_gn
                        mb_opd_loss_val = step_lam_eff * raw_opd_loss
                        mb_loss_val = mb_opd_loss_val
                    elif grpo_idxs and not opd_idxs and not both_idxs:
                        mb_grpo_loss_val = _run_native_branch(grpo_idxs, 'grpo')
                        raw_grpo_gn = _grad_l2_norm(lora_params)
                        if use_ema_bal:
                            step_lam_eff, step_ema_updated, step_lam_raw = _update_ema_grad_balance(
                                grad_bal_state, raw_grpo_gn, 0.0,
                                grad_bal_ema_decay, grad_bal_min_lam, grad_bal_max_lam, grad_bal_eps, lam_opd,
                            )
                        else:
                            step_lam_eff = lam_opd
                        step_grpo_gn = raw_grpo_gn
                        mb_loss_val = mb_grpo_loss_val
                    else:
                        if opd_idxs:
                            mb_opd_loss_val = _run_native_branch(opd_idxs, 'opd', opd_scale=lam_opd)
                        if grpo_idxs:
                            mb_grpo_loss_val = _run_native_branch(grpo_idxs, 'grpo')
                        if both_idxs:
                            mb_loss_val += _run_native_branch(both_idxs, 'both', opd_scale=lam_opd)
                        mb_loss_val += mb_grpo_loss_val + mb_opd_loss_val
            else:
                by_inst: dict[str, list[int]] = {}
                for i in idxs:
                    by_inst.setdefault(samples[i]['instruction'], []).append(int(i))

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
                            n_tok = int(vm.sum().item())
                            mb_clip_num += float(clipped.sum().item())
                            mb_clip_denom += n_tok
                            mb_tok_cnt += n_tok

            mb_kl = mb_kl_num / max(mb_tok_cnt, 1)
            mb_cf = mb_clip_num / max(mb_clip_denom, 1) if mb_clip_denom > 0 else 0.0

            # PRE-STEP KL EARLY STOP (Zero 1-step lag! Disabled when kl_stop <= 0.0)
            if kl_stop > 0.0 and total_opt_steps >= 1 and mb_kl > kl_stop:
                optimizer.zero_grad(set_to_none=True)
                kl_stopped = True
                skipped_mb_kl = mb_kl
                break

            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
            optimizer.step()
            total_opt_steps += 1
            losses.append(mb_loss_val)
            grpo_losses.append(mb_grpo_loss_val)
            opd_losses.append(mb_opd_loss_val)
            kls.append(mb_kl)
            clip_fracs.append(mb_cf)
            gnorms.append(gn)
            raw_grpo_gnorms.append(raw_grpo_gn)
            raw_opd_gnorms.append(raw_opd_gn)
            grpo_gnorms.append(step_grpo_gn)
            opd_gnorms.append(step_opd_gn)
            lam_effs.append(step_lam_eff)
            if step_lam_raw is not None:
                lam_raws.append(step_lam_raw)
            if raw_opd_gn > 1e-12 and raw_grpo_gn > 1e-12:
                gn_ratios.append(raw_grpo_gn / raw_opd_gn)
            if step_opd_gn > 1e-12 and step_grpo_gn > 1e-12:
                w_gn_ratios.append(step_grpo_gn / step_opd_gn)
            if step_grad_cos is not None:
                grad_cosines.append(step_grad_cos)
            step_metrics.append({
                'step': total_opt_steps,
                'loss': mb_loss_val,
                'grpo_loss': mb_grpo_loss_val,
                'opd_loss_val': mb_opd_loss_val,
                'raw_grpo_grad_norm': raw_grpo_gn,
                'raw_opd_grad_norm': raw_opd_gn,
                'weighted_grpo_grad_norm': step_grpo_gn,
                'weighted_opd_grad_norm': step_opd_gn,
                'merged_grad_norm': gn,
                'grad_cosine': step_grad_cos,
                'lambda_raw': step_lam_raw,
                'lambda_ema': grad_bal_state['ema'] if grad_bal_state is not None else None,
                'lambda_eff': step_lam_eff,
                'ema_updated': step_ema_updated,
                'mb_succ_token_frac': mb_succ_toks / max(mb_valid_toks, 1.0),
                'mb_nonzero_grpo_token_frac': mb_grpo_toks / max(mb_valid_toks, 1.0),
                'approx_kl': mb_kl,
                'clip_frac': mb_cf,
            })

        if kl_stopped:
            break

    return {
        'opt_steps': total_opt_steps,
        'loss': float(np.mean(losses)) if losses else 0.0,
        'grpo_loss': float(np.mean(grpo_losses)) if grpo_losses else 0.0,
        'opd_loss_val': float(np.mean(opd_losses)) if opd_losses else 0.0,
        'approx_kl': float(np.mean(kls)) if kls else 0.0,
        'max_kl': float(np.max(kls)) if kls else 0.0,
        'skipped_mb_kl': skipped_mb_kl,
        'clip_frac': float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        'grad_norm': float(np.mean(gnorms)) if gnorms else 0.0,
        'raw_grpo_grad_norm': float(np.mean(raw_grpo_gnorms)) if raw_grpo_gnorms else 0.0,
        'raw_opd_grad_norm': float(np.mean(raw_opd_gnorms)) if raw_opd_gnorms else 0.0,
        'grpo_grad_norm': float(np.mean(grpo_gnorms)) if grpo_gnorms else 0.0,
        'opd_grad_norm': float(np.mean(opd_gnorms)) if opd_gnorms else 0.0,
        'weighted_grpo_grad_norm': float(np.mean(grpo_gnorms)) if grpo_gnorms else 0.0,
        'weighted_opd_grad_norm': float(np.mean(opd_gnorms)) if opd_gnorms else 0.0,
        'grad_norm_ratio': float(np.mean(gn_ratios)) if gn_ratios else None,
        'weighted_grad_norm_ratio': float(np.mean(w_gn_ratios)) if w_gn_ratios else None,
        'grad_cosine': float(np.mean(grad_cosines)) if grad_cosines else None,
        'lambda_raw_mean': float(np.mean(lam_raws)) if lam_raws else None,
        'lambda_eff_mean': float(np.mean(lam_effs)) if lam_effs else lam_opd,
        'lambda_ema_end': grad_bal_state['ema'] if grad_bal_state is not None else None,
        'step_metrics': step_metrics,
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
    ap.add_argument('--eval-temps', default='', help='Comma-separated eval temperatures (e.g. "0.0,1.6"); overrides --eval-temp if non-empty')
    ap.add_argument('--eval-every', type=int, default=2)
    ap.add_argument('--eval-batch-size', type=int, default=10)
    ap.add_argument('--lora-rank', type=int, default=32)
    ap.add_argument('--lora-alpha', type=int, default=16)
    ap.add_argument('--lora-init', default=None)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--lam-opd', type=float, default=0.25)
    ap.add_argument('--opd-clip', type=float, default=5.0, help='Clip raw OPD reward to [-c, c]; set <=0 to disable clipping')
    ap.add_argument('--opd-loss', default='sampled_ppo', choices=['sampled_ppo', 'exact_rkl', 'exact_fkl', 'native_opd', 'exact_js'])
    ap.add_argument('--agg-mode', default='traj_mean', choices=['traj_mean', 'token_mean'], help='Loss aggregation across minibatch')
    ap.add_argument('--grad-balance', default='none', choices=['none', 'ema_ratio'], help='Branch gradient balancing mode for native_opd')
    ap.add_argument('--grad-bal-ema-decay', type=float, default=0.9)
    ap.add_argument('--grad-bal-min-lam', type=float, default=0.05)
    ap.add_argument('--grad-bal-max-lam', type=float, default=1.0)
    ap.add_argument('--grad-bal-eps', type=float, default=1e-8)
    ap.add_argument('--ppo-epochs', type=int, default=1)
    ap.add_argument('--opt-steps-per-epoch', type=int, default=4)
    ap.add_argument('--micro-batch-size', type=int, default=4)
    ap.add_argument('--teacher-batch-size', type=int, default=16)
    ap.add_argument('--clip-low', type=float, default=0.2)
    ap.add_argument('--clip-high', type=float, default=0.28)
    ap.add_argument('--kl-stop', type=float, default=0.025, help='Pre-step KL early stop threshold; set <=0 to disable')
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--recompute-old-lp', action='store_true')
    ap.add_argument('--frame-keep-frac', type=float, default=0.4)
    ap.add_argument('--stall-vis-thresh', type=float, default=1.5)
    ap.add_argument('--min-chunks-per-fail', type=int, default=4)
    ap.add_argument('--temporal-strategy', default='stall_entropy', choices=['stall_only', 'stall_entropy', 'stall_random', 'stall_uniform'])
    ap.add_argument('--fail-grpo-weight', type=float, default=0.0)
    ap.add_argument('--diag-val-kl', action='store_true', help='Compute fixed-state exact 256-bin student-teacher RKL at eval rounds (tracked separately)')
    ap.add_argument('--no-offload', action='store_true', help='Keep Student and Teacher resident on GPU (recommended on 80/96GB GPUs; avoids CPU offload overhead & Hopper to_cpu drift)')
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
        lora_init_path=args.lora_init, grad_ckpt=True, allow_offload=(not args.no_offload),
    )
    teacher = None
    if args.mode != 'grpo' or args.diag_val_kl:
        teacher = OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False, allow_offload=(not args.no_offload))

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

    optimizer = torch.optim.AdamW([p for p in student.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    metrics_path = out_dir / 'metrics.jsonl'
    eval_csv = out_dir / 'eval.csv'
    with eval_csv.open('w', newline='') as f:
        csv.writer(f).writerow([
            'round', 'split', 'cum_env_steps', 'cum_teacher_chunks', 'cum_total_chunks', 'diag_teacher_chunks',
            'cum_teacher_gpu_sec', 'temp', 'ok', 'n', 'sr', 'val_stu_tea_rkl', 'val_stu_tea_fkl', 'val_argmax_match', 'wall_sec',
        ])

    eval_temps = [float(x.strip()) for x in args.eval_temps.split(',') if x.strip()] if args.eval_temps else [float(args.eval_temp)]

    pair_pool = [(t, i) for t in tasks for i in train_inits]
    sched_rng = np.random.default_rng(args.seed + 999)
    schedule = []
    while len(schedule) < args.rounds * args.groups_per_round:
        order = sched_rng.permutation(len(pair_pool))
        schedule.extend([pair_pool[k] for k in order])

    cum_env_steps = cum_teacher_chunks = cum_total_chunks = 0
    cum_teacher_gpu_sec = 0.0
    val_sr_hist: dict[float, list[float]] = {t: [] for t in eval_temps}
    grad_bal_state = {'ema': None}

    def log_eval(r: int, split: str, init_list: list[int]):
        dkl = compute_fixed_val_teacher_kl(student, diag_cache, args.train_temp, fixed_batch_size=args.micro_batch_size) if (diag_cache is not None and split == 'val') else {}
        evs = {}
        for et in eval_temps:
            ev = eval_student(student, tasks, init_list, temp=et, batch_size=args.eval_batch_size, seed=args.seed + 10000, fixed_sub_batch=args.micro_batch_size)
            evs[et] = ev
            with eval_csv.open('a', newline='') as f:
                csv.writer(f).writerow([
                    r, split, cum_env_steps, cum_teacher_chunks, cum_total_chunks, diag_teacher_chunks,
                    f'{cum_teacher_gpu_sec:.1f}', et, ev['ok'], ev['n'], f'{ev["sr"]:.4f}',
                    f'{dkl.get("val_stu_tea_rkl", float("nan")):.4f}',
                    f'{dkl.get("val_stu_tea_fkl", float("nan")):.4f}',
                    f'{dkl.get("val_argmax_match", float("nan")):.4f}',
                    f'{ev["wall_sec"]:.1f}',
                ])
            extra_s = f' RKL={dkl["val_stu_tea_rkl"]:.3f} FKL={dkl["val_stu_tea_fkl"]:.3f} am={100*dkl["val_argmax_match"]:.1f}%' if dkl else ''
            print(f'  ==> [R{r:02d} {split.upper()} T={et}] SR={ev["ok"]}/{ev["n"]} ({100*ev["sr"]:.1f}%){extra_s} ({ev["wall_sec"]:.1f}s)', flush=True)
        return evs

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
            agg_mode=args.agg_mode,
            grad_balance=args.grad_balance, grad_bal_state=grad_bal_state,
            grad_bal_ema_decay=args.grad_bal_ema_decay,
            grad_bal_min_lam=args.grad_bal_min_lam, grad_bal_max_lam=args.grad_bal_max_lam,
            grad_bal_eps=args.grad_bal_eps,
        )

        cum_env_steps += bstats['env_steps']
        cum_teacher_chunks += bstats['teacher_query_chunks']
        cum_total_chunks += bstats['total_chunks']
        cum_teacher_gpu_sec += bstats['teacher_gpu_sec']
        round_wall = time.monotonic() - t_r0

        rec = {
            'round': r, 'mode': args.mode, 'temporal_strategy': args.temporal_strategy, 'opd_loss': args.opd_loss,
            'agg_mode': args.agg_mode, 'grad_balance': args.grad_balance,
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
        gn_extra = ''
        if args.opd_loss in ('native_opd', 'exact_rkl', 'exact_js'):
            cos_s = 'null' if ustats['grad_cosine'] is None else f'{ustats["grad_cosine"]:.3f}'
            if args.grad_balance != 'none':
                gn_extra = (
                    f' raw=({ustats["raw_grpo_grad_norm"]:.3f}/{ustats["raw_opd_grad_norm"]:.3f})'
                    f' w=({ustats["weighted_grpo_grad_norm"]:.3f}/{ustats["weighted_opd_grad_norm"]:.3f})'
                    f' lam={ustats["lambda_eff_mean"]:.3f} cos={cos_s}'
                    f' tok_s={100*bstats["succ_token_frac"]:.1f}% tok_g={100*bstats["nonzero_grpo_token_frac"]:.1f}%'
                    f' allS={100*bstats["all_succ_group_frac"]:.0f}% opd_rkl={bstats["opd_reverse_kl_est"]:.3f}'
                )
            else:
                gn_extra = (
                    f' gn_g={ustats["grpo_grad_norm"]:.3f} gn_o={ustats["opd_grad_norm"]:.3f} cos={cos_s}'
                    f' tok_s={100*bstats["succ_token_frac"]:.1f}% tok_g={100*bstats["nonzero_grpo_token_frac"]:.1f}%'
                    f' allS={100*bstats["all_succ_group_frac"]:.0f}% opd_rkl={bstats["opd_reverse_kl_est"]:.3f}'
                )
        print(
            f'[R{r:02d}/{args.rounds} {args.mode}/{args.opd_loss}] roll={bstats["n_succ"]}/{bstats["n_trajs"]} '
            f'grp={bstats["n_all_succ_groups"]}/{bstats["n_mixed_groups"]}/{bstats["n_all_fail_groups"]} '
            f'tea={bstats["teacher_query_chunks"]}/{bstats["total_chunks"]}({bstats["teacher_saving_pct"]:.1f}%) '
            f'st={ustats["opt_steps"]} kl={ustats["approx_kl"]:.4f} stop={int(ustats["kl_stopped"])} '
            f'st0={st0_s} gn={ustats["grad_norm"]:.3f}{gn_extra} wall={round_wall:.1f}s',
            flush=True,
        )

        if (r % args.eval_every == 0) or (r == args.rounds):
            evs = log_eval(r, 'val', eval_inits)
            for et, ev in evs.items():
                val_sr_hist[et].append(ev['sr'])
            student.model.save_pretrained(out_dir / 'ckpt_latest')

    if test_inits:
        log_eval(args.rounds, 'test_final', test_inits)
    summary_parts = []
    for et in eval_temps:
        hist = val_sr_hist[et]
        if hist:
            last3 = float(np.mean(hist[-3:]))
            summary_parts.append(f'T={et}:final={100*hist[-1]:.1f}%/last3={100*last3:.1f}%')
    print(f'DONE mode={args.mode} {" ".join(summary_parts)} cum_tea_save={100*(1-cum_teacher_chunks/max(cum_total_chunks,1)):.1f}%', flush=True)


if __name__ == '__main__':
    main()
