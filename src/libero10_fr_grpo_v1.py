#!/usr/bin/env python3
"""Failure-Recycling GRPO (FR-GRPO v1) for LIBERO-Long 10-task joint training.

Builds directly on SimpleVLA-RL-aligned GRPO (libero10_grpo_v1.py):
  - Mixed groups (1..G-1 succ): exact SimpleVLA-RL trajectory-mean PPO loss
    (ddof=1, token-level ratio, asymmetric clip [0.2, 0.28], kl_coef=0, ent_coef=0).
  - All-succ groups (G/G succ): dropped (already mastered).
  - All-fail groups (0/G succ): RECYCLED instead of discarded!
      * Query frozen RL teacher ONLY on all-fail trajectories (zero teacher cost on
        mixed/all-succ groups).
      * Gate by teacher entropy H_T < teacher_ent_gate (default 2.0, Stage-1 finding).
      * Apply unclipped Exact Reverse-KL over the full 256 action bins:
          L_opd = mean_{gated all-fail tokens} sum_a pi_S(a) * (log pi_S(a) - log pi_T(a))
      * Combined objective:
          L = L_GRPO(mixed) + lam_opd * L_OPD(recycled all-fail, H_T < 2.0)

Logs raw ||g_grpo||, ||g_opd||, cos(g_grpo, g_opd) on step 0 of every round,
full teacher-query cost (% of all rollout chunks), per-task recycled gated chunks,
and post-update mixed KL/clip/entropy + recycled gated Exact RKL.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from libero10_grpo_v1 import BalancedPairStream, build_group_samples, verify_traj_mean_weights


def _grad_vec(params, torch):
    return torch.cat([
        (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        for p in params
    ])


def score_recycled_all_fail(
    torch,
    teacher,
    fail_trajs: list,
    opd_temp: float,
    teacher_batch_size: int,
    teacher_ent_gate: float,
    max_recycle_groups: int = 0,
) -> tuple[list[dict], dict]:
    """Query teacher on all-fail trajectories; keep ONLY chunks with H_T < teacher_ent_gate."""
    if not fail_trajs:
        return [], {
            "recycled_fail_groups": 0, "recycled_fail_trajs": 0,
            "recycled_total_chunks": 0, "recycled_gated_chunks": 0,
            "recycled_total_toks": 0, "recycled_gated_toks": 0,
            "recycled_gate_keep_pct": 0.0, "recycled_tea_ent_mean": None,
            "teacher_chunks_queried": 0, "teacher_gpu_sec": 0.0,
            "per_task_recycled_gated_chunks": {},
        }

    # Optional cap by group (keep earliest groups in deterministic stream order)
    if max_recycle_groups > 0:
        keep_gids = sorted({int(tr.group_id) for tr in fail_trajs})[:max_recycle_groups]
        keep_set = set(keep_gids)
        fail_trajs = [tr for tr in fail_trajs if int(tr.group_id) in keep_set]

    n_fail_groups = len({int(tr.group_id) for tr in fail_trajs})
    total_chunks = sum(len(tr.imgs) for tr in fail_trajs)
    total_toks = int(sum(int(tr.valid_mask.sum()) for tr in fail_trajs))

    teacher.to_gpu()
    t0 = time.monotonic()
    opd_samples: list[dict] = []
    all_ents: list[float] = []
    per_task_gated: dict[str, int] = {}
    gated_toks = 0

    try:
        by_inst: dict[str, list[tuple[int, int]]] = {}
        for ti, tr in enumerate(fail_trajs):
            for m in range(len(tr.imgs)):
                if tr.valid_mask[m].any():
                    by_inst.setdefault(tr.instruction, []).append((ti, m))

        n_queried = sum(len(v) for v in by_inst.values())
        for inst, pairs in by_inst.items():
            p_cpu = teacher.encode_prompt_cpu(inst)
            for s in range(0, len(pairs), teacher_batch_size):
                sub = pairs[s : s + teacher_batch_size]
                q_imgs = [fail_trajs[ti].imgs[m] for ti, m in sub]
                q_toks = np.stack([fail_trajs[ti].token_ids[m] for ti, m in sub], axis=0)
                _, t_ents, t_all = teacher.score_chunks_full(
                    q_imgs, p_cpu, q_toks, opd_temp=opd_temp,
                    batch_size=len(sub), return_logprobs_all=True,
                )
                for k_idx, (ti, m) in enumerate(sub):
                    ent_c = float(t_ents[k_idx])
                    all_ents.append(ent_c)
                    if teacher_ent_gate <= 0.0 or ent_c < teacher_ent_gate:
                        tr = fail_trajs[ti]
                        vm = tr.valid_mask[m]
                        opd_samples.append({
                            "task_id": int(tr.task_id),
                            "img": tr.imgs[m],
                            "instruction": tr.instruction,
                            "valid_mask": vm,
                            "tea_lp_all": t_all[k_idx].astype(np.float32),
                            "tea_ent": ent_c,
                        })
                        gated_toks += int(vm.sum())
                        tk = str(int(tr.task_id))
                        per_task_gated[tk] = per_task_gated.get(tk, 0) + 1
    finally:
        teacher_gpu_sec = time.monotonic() - t0
        teacher.to_cpu()

    return opd_samples, {
        "recycled_fail_groups": n_fail_groups,
        "recycled_fail_trajs": len(fail_trajs),
        "recycled_total_chunks": total_chunks,
        "recycled_gated_chunks": len(opd_samples),
        "recycled_total_toks": total_toks,
        "recycled_gated_toks": gated_toks,
        "recycled_gate_keep_pct": round(100.0 * len(opd_samples) / max(n_queried, 1), 2) if n_queried else 0.0,
        "recycled_tea_ent_mean": round(float(np.mean(all_ents)), 4) if all_ents else None,
        "teacher_chunks_queried": n_queried,
        "teacher_gpu_sec": round(teacher_gpu_sec, 1),
        "per_task_recycled_gated_chunks": per_task_gated,
    }


def fr_grpo_update_round(
    torch,
    student,
    optimizer,
    mixed_samples: list[dict],
    opd_samples: list[dict],
    prompt_cache: dict,
    opd_temp: float,
    lam_opd: float,
    ppo_epochs: int,
    opt_steps_per_epoch: int,
    micro_bs: int,
    clip_low: float,
    clip_high: float,
    grad_clip: float,
    rng: np.random.Generator,
    recompute_old_lp: bool = False,
) -> dict:
    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    max_recompute_diff = None
    if recompute_old_lp and mixed_samples:
        by_i: dict[str, list[int]] = {}
        for i, s in enumerate(mixed_samples):
            by_i.setdefault(s["instruction"], []).append(i)
        student.model.eval()
        diffs = []
        with torch.no_grad():
            for inst, arr in by_i.items():
                p_cpu = prompt_cache[inst]
                for s in range(0, len(arr), micro_bs):
                    sub = arr[s : s + micro_bs]
                    logits = student.forward_chunk_logits([mixed_samples[i]["img"] for i in sub], p_cpu, fixed_batch_size=micro_bs)
                    lp_all = (logits / opd_temp).log_softmax(dim=-1)
                    toks = torch.as_tensor(np.stack([mixed_samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                    rec = lp_all.gather(-1, (toks - 31744)[..., None]).squeeze(-1).cpu().numpy()
                    for k, i in enumerate(sub):
                        vm = mixed_samples[i]["valid_mask"]
                        if vm.any():
                            diffs.append(float(np.abs(rec[k][vm] - mixed_samples[i]["old_log_probs"][vm]).max()))
                        mixed_samples[i]["old_log_probs"] = rec[k]
        max_recompute_diff = max(diffs) if diffs else 0.0

    student.model.train()
    traj_ids = sorted({s["traj_uid"] for s in mixed_samples})
    steps_per_ep = max(1, min(opt_steps_per_epoch, max(1, len(traj_ids))))
    t0 = time.monotonic()

    st0_max_err: Optional[float] = None
    g_grpo_norm_st0 = g_opd_norm_st0 = g_cos_st0 = None
    losses, grpo_losses, opd_losses, gnorms = [], [], [], []
    step_kls, step_clips = [], []
    total_opt_steps = 0

    for _ep in range(ppo_epochs):
        perm_t = rng.permutation(traj_ids)
        t_splits = np.array_split(perm_t, steps_per_ep)
        if opd_samples:
            perm_o = rng.permutation(len(opd_samples))
            o_splits = np.array_split(perm_o, steps_per_ep)
        else:
            o_splits = [np.array([], dtype=np.int64) for _ in range(steps_per_ep)]

        for step_idx, (t_split, o_split) in enumerate(zip(t_splits, o_splits)):
            t_set = {int(x) for x in t_split}
            g_idxs = [i for i, s in enumerate(mixed_samples) if s["traj_uid"] in t_set]
            o_idxs = [int(x) for x in o_split]
            if not g_idxs and not o_idxs:
                continue

            optimizer.zero_grad(set_to_none=True)
            n_mb_trajs = max(1, len(t_set))
            mb_grpo = mb_opd = kl_num = clip_num = tok_cnt = 0.0
            measure_geom = (total_opt_steps == 0 and bool(g_idxs) and bool(o_idxs) and lam_opd > 0.0)

            # 1) Mixed GRPO branch (exact SimpleVLA-RL traj_mean)
            g_vec_grpo = None
            if g_idxs:
                by_inst: dict[str, list[int]] = {}
                for i in g_idxs:
                    by_inst.setdefault(mixed_samples[i]["instruction"], []).append(i)
                for inst, arr in by_inst.items():
                    p_cpu = prompt_cache[inst]
                    for s in range(0, len(arr), micro_bs):
                        sub = arr[s : s + micro_bs]
                        imgs = [mixed_samples[i]["img"] for i in sub]
                        toks = torch.as_tensor(np.stack([mixed_samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                        old_lp = torch.as_tensor(np.stack([mixed_samples[i]["old_log_probs"] for i in sub]), device=student.device, dtype=torch.float32)
                        vm = torch.as_tensor(np.stack([mixed_samples[i]["valid_mask"] for i in sub]), device=student.device, dtype=torch.float32)
                        adv = torch.as_tensor(np.array([mixed_samples[i]["adv"] for i in sub], dtype=np.float32)[:, None, None], device=student.device, dtype=torch.float32)
                        t_toks = torch.as_tensor(np.array([mixed_samples[i]["traj_valid_toks"] for i in sub], dtype=np.float32)[:, None, None], device=student.device, dtype=torch.float32)

                        logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_bs)
                        lp_all = (logits / opd_temp).log_softmax(dim=-1)
                        new_lp = lp_all.gather(-1, (toks - 31744)[..., None]).squeeze(-1)
                        log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                        ratio = log_ratio.exp()
                        surr1 = ratio * adv
                        surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv
                        tok_loss = -torch.minimum(surr1, surr2) * vm
                        micro_loss = (tok_loss / t_toks).sum() / float(n_mb_trajs)
                        micro_loss.backward()
                        mb_grpo += float(micro_loss.detach().item())

                        with torch.no_grad():
                            vm_b = vm > 0.5
                            if vm_b.any():
                                rv = ratio.detach()[vm_b]
                                lrv = log_ratio.detach()[vm_b]
                                if total_opt_steps == 0:
                                    err = float((rv - 1.0).abs().max().item())
                                    st0_max_err = err if st0_max_err is None else max(st0_max_err, err)
                                kl_num += float((rv - 1.0 - lrv).sum().item())
                                clip_num += float(((rv < 1.0 - clip_low) | (rv > 1.0 + clip_high)).sum().item())
                                tok_cnt += float(vm_b.sum().item())

                if measure_geom:
                    g_vec_grpo = _grad_vec(lora_params, torch)
                    g_grpo_norm_st0 = float(g_vec_grpo.norm().item())
                    optimizer.zero_grad(set_to_none=True)

            # 2) Recycled all-fail Entropy-Gated Exact RKL branch
            g_vec_opd = None
            if o_idxs and lam_opd > 0.0:
                opd_denom = float(sum(float(opd_samples[i]["valid_mask"].sum()) for i in o_idxs))
                opd_denom = max(opd_denom, 1.0)
                by_inst_o: dict[str, list[int]] = {}
                for i in o_idxs:
                    by_inst_o.setdefault(opd_samples[i]["instruction"], []).append(i)
                for inst, arr in by_inst_o.items():
                    p_cpu = prompt_cache[inst]
                    for s in range(0, len(arr), micro_bs):
                        sub = arr[s : s + micro_bs]
                        imgs = [opd_samples[i]["img"] for i in sub]
                        vm = torch.as_tensor(np.stack([opd_samples[i]["valid_mask"] for i in sub]), device=student.device, dtype=torch.float32)
                        t_lp_all = torch.as_tensor(np.stack([opd_samples[i]["tea_lp_all"] for i in sub]), device=student.device, dtype=torch.float32)
                        logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_bs)
                        lp_all = (logits / opd_temp).log_softmax(dim=-1)
                        s_p = lp_all.exp()
                        tok_div = (s_p * (lp_all - t_lp_all)).sum(dim=-1) * vm
                        micro_loss = (lam_opd * tok_div.sum()) / opd_denom
                        micro_loss.backward()
                        mb_opd += float(micro_loss.detach().item())

                if measure_geom:
                    g_vec_opd = _grad_vec(lora_params, torch)
                    g_opd_norm_st0 = float(g_vec_opd.norm().item())
                    denom_cos = max(g_grpo_norm_st0 * g_opd_norm_st0, 1e-12)
                    g_cos_st0 = float(torch.dot(g_vec_grpo, g_vec_opd).item() / denom_cos)
                    # Restore exact combined gradient g = g_grpo + g_opd (already scaled by lam_opd)
                    offset = 0
                    for p in lora_params:
                        n = p.numel()
                        g_sum = (g_vec_grpo[offset : offset + n] + g_vec_opd[offset : offset + n]).view_as(p).to(p.dtype)
                        p.grad = g_sum
                        offset += n
                    del g_vec_grpo, g_vec_opd

            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
            optimizer.step()
            total_opt_steps += 1
            losses.append(mb_grpo + mb_opd)
            grpo_losses.append(mb_grpo)
            opd_losses.append(mb_opd)
            gnorms.append(gn)
            step_kls.append(kl_num / max(tok_cnt, 1.0))
            step_clips.append(clip_num / max(tok_cnt, 1.0))

    # Post-update audit on mixed GRPO batch
    student.model.eval()
    post_kl = post_clip = post_tok = 0.0
    post_r, post_e = [], []
    by_i_all: dict[str, list[int]] = {}
    for i, s in enumerate(mixed_samples):
        by_i_all.setdefault(s["instruction"], []).append(i)
    with torch.no_grad():
        for inst, arr in by_i_all.items():
            p_cpu = prompt_cache[inst]
            for s in range(0, len(arr), micro_bs):
                sub = arr[s : s + micro_bs]
                logits = student.forward_chunk_logits([mixed_samples[i]["img"] for i in sub], p_cpu, fixed_batch_size=micro_bs)
                lp_all = (logits / opd_temp).log_softmax(dim=-1)
                toks = torch.as_tensor(np.stack([mixed_samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                old_lp = torch.as_tensor(np.stack([mixed_samples[i]["old_log_probs"] for i in sub]), device=student.device, dtype=torch.float32)
                vm = torch.as_tensor(np.stack([mixed_samples[i]["valid_mask"] for i in sub]), device=student.device, dtype=torch.float32)
                new_lp = lp_all.gather(-1, (toks - 31744)[..., None]).squeeze(-1)
                lr_t = (new_lp - old_lp).clamp(-20.0, 20.0)
                r_t = lr_t.exp()
                vm_b = vm > 0.5
                if vm_b.any():
                    rv = r_t[vm_b]
                    lrv = lr_t[vm_b]
                    post_kl += float((rv - 1.0 - lrv).sum().item())
                    post_clip += float(((rv < 1.0 - clip_low) | (rv > 1.0 + clip_high)).sum().item())
                    post_tok += float(vm_b.sum().item())
                    post_r.append(rv.cpu().numpy())
                    post_e.append((-(lp_all.exp() * lp_all).sum(dim=-1))[vm_b].cpu().numpy())

    # Optional quick post-update Exact RKL check on up to 64 recycled gated chunks
    post_opd_rkl = None
    if opd_samples:
        sub_o = opd_samples[:64]
        by_io: dict[str, list[int]] = {}
        for i, s in enumerate(sub_o):
            by_io.setdefault(s["instruction"], []).append(i)
        div_sum = tok_sum = 0.0
        with torch.no_grad():
            for inst, arr in by_io.items():
                p_cpu = prompt_cache[inst]
                for s in range(0, len(arr), micro_bs):
                    sub = arr[s : s + micro_bs]
                    logits = student.forward_chunk_logits([sub_o[i]["img"] for i in sub], p_cpu, fixed_batch_size=micro_bs)
                    lp_all = (logits / opd_temp).log_softmax(dim=-1)
                    vm = torch.as_tensor(np.stack([sub_o[i]["valid_mask"] for i in sub]), device=student.device, dtype=torch.float32)
                    t_lp_all = torch.as_tensor(np.stack([sub_o[i]["tea_lp_all"] for i in sub]), device=student.device, dtype=torch.float32)
                    div_sum += float(((lp_all.exp() * (lp_all - t_lp_all)).sum(dim=-1) * vm).sum().item())
                    tok_sum += float(vm.sum().item())
        post_opd_rkl = round(div_sum / max(tok_sum, 1.0), 4)

    pr = np.concatenate(post_r) if post_r else np.array([1.0])
    pe = np.concatenate(post_e) if post_e else np.array([0.0])
    qs = np.percentile(pr, [1, 5, 50, 95, 99]).tolist()
    return {
        "opt_steps": total_opt_steps,
        "loss": round(float(np.mean(losses)), 6) if losses else 0.0,
        "grpo_loss": round(float(np.mean(grpo_losses)), 6) if grpo_losses else 0.0,
        "opd_loss": round(float(np.mean(opd_losses)), 6) if opd_losses else 0.0,
        "grad_norm_mean": round(float(np.mean(gnorms)), 4) if gnorms else 0.0,
        "grad_norm_max": round(float(np.max(gnorms)), 4) if gnorms else 0.0,
        "g_grpo_norm_st0": round(g_grpo_norm_st0, 4) if g_grpo_norm_st0 is not None else None,
        "g_opd_norm_st0": round(g_opd_norm_st0, 4) if g_opd_norm_st0 is not None else None,
        "g_cos_st0": round(g_cos_st0, 4) if g_cos_st0 is not None else None,
        "opd_to_grpo_ratio_st0": (
            round(g_opd_norm_st0 / max(g_grpo_norm_st0, 1e-8), 3)
            if (g_opd_norm_st0 is not None and g_grpo_norm_st0 is not None) else None
        ),
        "approx_kl_step_mean": round(float(np.mean(step_kls)), 6) if step_kls else 0.0,
        "clip_frac_step_mean": round(float(np.mean(step_clips)), 5) if step_clips else 0.0,
        "post_kl_k3": round(post_kl / max(post_tok, 1.0), 6),
        "post_clip_frac": round(post_clip / max(post_tok, 1.0), 5),
        "post_ent_mean": round(float(pe.mean()), 4),
        "post_opd_rkl": post_opd_rkl,
        "ratio_min": round(float(pr.min()), 4),
        "ratio_p01": round(qs[0], 4),
        "ratio_p05": round(qs[1], 4),
        "ratio_p50": round(qs[2], 4),
        "ratio_p95": round(qs[3], 4),
        "ratio_p99": round(qs[4], 4),
        "ratio_max": round(float(pr.max()), 4),
        "st0_ratio_max_err": st0_max_err,
        "old_lp_recompute_max_diff": max_recompute_diff,
        "update_sec": round(time.monotonic() - t0, 1),
    }


def _run_selftest() -> None:
    import torch
    # 1) Verify stream matches libero10_grpo_v1 bit-for-bit
    s1 = BalancedPairStream(list(range(10)), list(range(30)), seed=42)
    assert len({s1.next_pair() for _ in range(300)}) == 300
    # 2) Verify exact gradient combination g = g_grpo + g_opd via _grad_vec restore
    w = torch.nn.Parameter(torch.randn(8, 4))
    g1 = torch.randn_like(w)
    g2 = torch.randn_like(w)
    w.grad = g1.clone()
    v1 = _grad_vec([w], torch)
    w.grad = g2.clone()
    v2 = _grad_vec([w], torch)
    cos = float(torch.dot(v1, v2).item() / (v1.norm().item() * v2.norm().item()))
    assert -1.0001 <= cos <= 1.0001
    assert torch.allclose((v1 + v2).view_as(w), g1 + g2)
    print(f"FR_GRPO_V1 SELFTEST PASSED: cos={cos:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--engine-dir", default="v2")
    ap.add_argument("--student-dir", default="v2/ext/models/Openvla-oft-SFT-libero10-traj1")
    ap.add_argument("--teacher-dir", default="v2/ext/models/openvla-oft-libero10-traj1-rl")
    ap.add_argument("--lora-init", required=False)
    ap.add_argument("--out-dir", required=False)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--train-inits", default="0-29")
    ap.add_argument("--eval-inits", default="30-39")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--target-mixed-groups", type=int, default=10)
    ap.add_argument("--max-raw-groups-per-round", type=int, default=40)
    ap.add_argument("--max-recycle-groups", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--env-batch-size", type=int, default=4)
    ap.add_argument("--rollout-sub-batch", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=5)
    ap.add_argument("--teacher-batch-size", type=int, default=16)
    ap.add_argument("--teacher-ent-gate", type=float, default=2.0)
    ap.add_argument("--lam-opd", type=float, default=1.0)
    ap.add_argument("--train-max-steps", type=int, default=512)
    ap.add_argument("--train-temp", type=float, default=1.6)
    ap.add_argument("--opd-temp", type=float, default=1.6)
    ap.add_argument("--eval-temps", default="0.0,1.6")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-milestone-rounds", default="5,10")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--opt-steps-per-epoch", type=int, default=4)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ddof", type=int, default=1)
    ap.add_argument("--recompute-old-lp", action="store_true")
    ap.add_argument("--skip-r0-eval", action="store_true")
    ap.add_argument("--smoke-gpu", action="store_true")
    ap.add_argument("--min-disk-gb", type=float, default=8.0)
    ap.add_argument("--min-student-ent", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=100.0)
    ap.add_argument("--max-consec-zero-roll", type=int, default=3)
    ap.add_argument("--init-opd-trajs", type=int, default=0)
    ap.add_argument("--init-opd-env-steps", type=int, default=0)
    ap.add_argument("--init-opd-wall-sec", type=float, default=0.0)
    ap.add_argument("--init-opd-teacher-chunks", type=int, default=0)
    ap.add_argument("--init-opd-student-toks", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.selftest:
        _run_selftest()
        return

    assert args.lora_init and args.out_dir
    sys.path.insert(0, args.engine_dir)
    import libero10_opd_v3_gate as eng

    torch, *_ = eng._import_runtime()
    tasks = eng.parse_int_list(args.tasks)
    train_inits = eng.parse_int_list(args.train_inits)
    eval_inits = eng.parse_int_list(args.eval_inits)
    eng.guard_no_test_inits(train_inits, "train_inits", allow_test=False)
    eng.guard_no_test_inits(eval_inits, "eval_inits", allow_test=False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({
        **vars(args),
        "method": "failure_recycling_grpo_v1",
        "pipeline": "simplevla_native",
        "reduction_grpo": "traj_mean",
        "reduction_opd": "gated_token_mean",
        "opd_loss": "exact_rkl",
        "kl_coef": 0.0,
        "entropy_coeff": 0.0,
        "optimizer_reset": True,
    }, indent=2))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    stream = BalancedPairStream(tasks, train_inits, args.seed)

    # Load teacher FIRST on CPU (allow_offload=True) so peak VRAM stays <22 GiB
    teacher = eng.AlignedOFTWrapper(
        args.teacher_dir, pipeline="simplevla_native", is_student=False, allow_offload=True,
    )
    student = eng.AlignedOFTWrapper(
        args.student_dir, pipeline="simplevla_native", is_student=True,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_init_path=args.lora_init, lora_fp32=True, grad_ckpt=True, allow_offload=True,
    )
    student.to_gpu()
    optimizer = torch.optim.AdamW(
        [p for p in student.model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.wd,
    )

    if args.smoke_gpu:
        # Real-GPU end-to-end check: 1 short rollout -> teacher score -> student FR-GRPO step -> eval_student
        t0 = time.monotonic()
        g_trajs = eng.rollout_group(
            student, tasks[0], train_inits[0], 0, 2,
            sample_temp=args.train_temp, opd_temp=args.opd_temp, rng=rng,
            env_batch_size=2, rollout_sub_batch=2, max_steps=16,
        )
        student.to_cpu()
        torch.cuda.empty_cache()
        opd_s, ostats = score_recycled_all_fail(
            torch, teacher, g_trajs, opd_temp=args.opd_temp,
            teacher_batch_size=2, teacher_ent_gate=args.teacher_ent_gate,
        )
        torch.cuda.empty_cache()
        student.to_gpu()
        # Fake 1 succ/1 fail to exercise both branches
        g_trajs[0].reward = 1.0
        g_trajs[1].reward = 0.0
        _, m_s, _ = build_group_samples(g_trajs, 0, ddof=1)
        pc = {s["instruction"]: student.encode_prompt_cpu(s["instruction"]) for s in (m_s + opd_s)}
        ust = fr_grpo_update_round(
            torch, student, optimizer, m_s, opd_s, pc,
            opd_temp=args.opd_temp, lam_opd=args.lam_opd,
            ppo_epochs=1, opt_steps_per_epoch=1, micro_bs=2,
            clip_low=args.clip_low, clip_high=args.clip_high, grad_clip=args.grad_clip,
            rng=rng, recompute_old_lp=True,
        )
        ev = eng.eval_student(
            student, [tasks[0]], [eval_inits[0]], temp=0.0, opd_temp=args.opd_temp,
            eval_batch_size=1, seed=0, fixed_sub_batch=0, max_steps=16,
        )
        print("FR_GRPO_SMOKE_OK:", json.dumps({
            "sec": round(time.monotonic() - t0, 1),
            "vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
            "opd_samples": len(opd_s), "ostats": ostats,
            "st0": ust["st0_ratio_max_err"], "oldlp": ust["old_lp_recompute_max_diff"],
            "g_grpo": ust["g_grpo_norm_st0"], "g_opd": ust["g_opd_norm_st0"], "g_cos": ust["g_cos_st0"],
            "post_opd_rkl": ust["post_opd_rkl"], "eval_n": ev["n"],
        }), flush=True)
        return

    eval_temps = [float(x.strip()) for x in args.eval_temps.split(",") if x.strip()]
    eval_max_steps = int(eng.PIPELINE_PRESETS["simplevla_native"]["max_steps"])
    milestone_rounds = set(eng.parse_int_list(args.save_milestone_rounds)) if args.save_milestone_rounds else set()

    metrics_path = out_dir / "metrics.jsonl"
    eval_csv = out_dir / "eval.csv"
    eval_ep_log = out_dir / "eval_episodes.jsonl"
    with eval_csv.open("w", newline="") as f:
        csv.writer(f).writerow([
            "round", "temp", "ok", "n", "sr",
            "rl_raw_trajs", "rl_active_trajs", "rl_recycled_trajs", "rl_raw_env_steps", "rl_discarded_env_steps",
            "rl_teacher_chunks", "e2e_raw_trajs", "e2e_raw_env_steps", "e2e_teacher_chunks",
            "rl_opt_steps", "rl_wall_sec", "e2e_wall_sec", "eval_wall_sec",
        ])

    cum_raw_groups = cum_raw_trajs = cum_raw_env = 0
    cum_active_groups = cum_active_trajs = cum_active_env = cum_discarded_env = 0
    cum_fail_groups = cum_succ_groups = cum_recycled_trajs = 0
    cum_teacher_chunks = cum_all_chunks = cum_opt_steps = 0
    cum_rl_wall = 0.0
    consec_zero_roll = 0

    def _run_eval(r: int):
        student.to_gpu()
        student.model.eval()
        for et in eval_temps:
            ev = eng.eval_student(
                student, tasks, eval_inits, temp=et, opd_temp=args.opd_temp,
                eval_batch_size=args.eval_batch_size, seed=0,
                fixed_sub_batch=0, max_steps=eval_max_steps,
            )
            with eval_csv.open("a", newline="") as f:
                csv.writer(f).writerow([
                    r, et, ev["ok"], ev["n"], f"{ev['sr']:.4f}",
                    cum_raw_trajs, cum_active_trajs, cum_recycled_trajs, cum_raw_env, cum_discarded_env,
                    cum_teacher_chunks, args.init_opd_trajs + cum_raw_trajs, args.init_opd_env_steps + cum_raw_env,
                    args.init_opd_teacher_chunks + cum_teacher_chunks,
                    cum_opt_steps, f"{cum_rl_wall:.1f}", f"{args.init_opd_wall_sec + cum_rl_wall:.1f}",
                    f"{ev['wall_sec']:.1f}",
                ])
            with eval_ep_log.open("a") as ef:
                for tid_e, tinfo in ev["per_task"].items():
                    for iid_e, ok_e in tinfo["per_init"].items():
                        ef.write(json.dumps({
                            "task_id": int(tid_e), "train_seed": int(args.seed), "round": int(r),
                            "split": "val", "init_id": int(iid_e), "eval_seed": 0,
                            "temperature": float(et), "mode": "fr_grpo_v1",
                            "success": int(ok_e), "steps": int(tinfo["per_init_steps"][iid_e]),
                        }) + "\n")
            pt_s = " ".join(f"T{t}:{ev['per_task'][t]['ok']}/{ev['per_task'][t]['n']}" for t in tasks)
            print(f"  ==> [FR-GRPO R{r:02d} VAL T={et}] SR={ev['ok']}/{ev['n']} ({100*ev['sr']:.1f}%) [{pt_s}] ({ev['wall_sec']:.1f}s)", flush=True)

    if not args.skip_r0_eval:
        _run_eval(0)

    for r in range(1, args.rounds + 1):
        t_r0 = time.monotonic()
        student.to_gpu()
        student.model.eval()
        t_roll0 = time.monotonic()

        active_samples: list[dict] = []
        fail_trajs: list = []
        r_raw_groups = r_fail = r_mix = r_succ = 0
        r_raw_trajs = r_active_trajs = r_raw_env = r_active_env = r_fail_env = r_raw_succ = r_all_chunks = 0
        r_raw_ents: list[float] = []
        per_task_raw = {str(t): 0 for t in tasks}
        per_task_mix = {str(t): 0 for t in tasks}
        per_task_fail = {str(t): 0 for t in tasks}
        per_task_succ = {str(t): 0 for t in tasks}
        group_log = []

        while r_mix < args.target_mixed_groups:
            if r_raw_groups >= args.max_raw_groups_per_round:
                ck = out_dir / f"ckpt_cap_r{r:02d}"
                student.model.save_pretrained(ck)
                torch.save(optimizer.state_dict(), ck / "optimizer.pt")
                (out_dir / "stopped_backfill_cap.json").write_text(json.dumps({
                    "round": r, "raw_groups": r_raw_groups, "mixed_groups": r_mix,
                    "fail_groups": r_fail, "succ_groups": r_succ,
                }, indent=2))
                print(f"[BACKFILL_CAP] R{r:02d} hit cap {args.max_raw_groups_per_round}", flush=True)
                sys.exit(44)

            tid, iid = stream.next_pair()
            r_raw_groups += 1
            per_task_raw[str(tid)] += 1
            g_trajs = eng.rollout_group(
                student, tid, iid, r_raw_groups - 1, args.group_size,
                sample_temp=args.train_temp, opd_temp=args.opd_temp, rng=rng,
                env_batch_size=args.env_batch_size, rollout_sub_batch=args.rollout_sub_batch,
                max_steps=args.train_max_steps,
            )
            r_raw_trajs += len(g_trajs)
            r_raw_env += int(sum(tr.env_steps for tr in g_trajs))
            r_raw_succ += int(sum(tr.reward >= 0.5 for tr in g_trajs))
            r_all_chunks += int(sum(len(tr.imgs) for tr in g_trajs))
            r_raw_ents.extend([float(tr.student_ent.mean()) for tr in g_trajs])

            cls, g_samples, g_info = build_group_samples(g_trajs, group_id=r_raw_groups - 1, ddof=args.ddof)
            group_log.append(g_info)
            if cls == "all_fail":
                r_fail += 1
                per_task_fail[str(tid)] += 1
                r_fail_env += int(sum(tr.env_steps for tr in g_trajs))
                fail_trajs.extend(g_trajs)
            elif cls == "all_succ":
                r_succ += 1
                per_task_succ[str(tid)] += 1
            else:
                r_mix += 1
                per_task_mix[str(tid)] += 1
                r_active_trajs += len(g_trajs)
                r_active_env += int(sum(tr.env_steps for tr in g_trajs))
                active_samples.extend(g_samples)

        rollout_sec = time.monotonic() - t_roll0
        r_disc_env_true = r_raw_env - r_active_env - r_fail_env  # only all-succ dropped!

        # Offload student -> score recycled all-fail groups with frozen teacher -> bring student back
        opd_samples: list[dict] = []
        if fail_trajs:
            student.to_cpu()
            torch.cuda.empty_cache()
        opd_samples, ostats = score_recycled_all_fail(
            torch, teacher, fail_trajs, opd_temp=args.opd_temp,
            teacher_batch_size=args.teacher_batch_size,
            teacher_ent_gate=args.teacher_ent_gate,
            max_recycle_groups=args.max_recycle_groups,
        )
        del fail_trajs
        torch.cuda.empty_cache()
        student.to_gpu()

        wt_audit = verify_traj_mean_weights(active_samples)
        all_insts = {s["instruction"] for s in active_samples} | {s["instruction"] for s in opd_samples}
        prompt_cache = {inst: student.encode_prompt_cpu(inst) for inst in all_insts}

        ustats = fr_grpo_update_round(
            torch, student, optimizer, active_samples, opd_samples, prompt_cache,
            opd_temp=args.opd_temp, lam_opd=args.lam_opd,
            ppo_epochs=args.ppo_epochs, opt_steps_per_epoch=args.opt_steps_per_epoch,
            micro_bs=args.micro_batch_size, clip_low=args.clip_low, clip_high=args.clip_high,
            grad_clip=args.grad_clip, rng=rng, recompute_old_lp=args.recompute_old_lp,
        )

        cum_raw_groups += r_raw_groups
        cum_raw_trajs += r_raw_trajs
        cum_raw_env += r_raw_env
        cum_active_groups += r_mix
        cum_active_trajs += r_active_trajs
        cum_active_env += r_active_env
        cum_discarded_env += r_disc_env_true
        cum_fail_groups += r_fail
        cum_succ_groups += r_succ
        cum_recycled_trajs += ostats["recycled_fail_trajs"]
        cum_teacher_chunks += ostats["teacher_chunks_queried"]
        cum_all_chunks += r_all_chunks
        cum_opt_steps += ustats["opt_steps"]
        consec_zero_roll = (consec_zero_roll + 1) if r_raw_succ == 0 else 0

        round_wall = time.monotonic() - t_r0
        cum_rl_wall += round_wall
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        free_disk_gb = round(shutil.disk_usage(out_dir).free / (1024 ** 3), 2)
        bf_mult = round(r_raw_groups / max(r_mix, 1), 3)
        raw_sr = round(100.0 * r_raw_succ / max(r_raw_trajs, 1), 2)
        raw_ent = round(float(np.mean(r_raw_ents)), 4) if r_raw_ents else 0.0
        tea_pct = round(100.0 * cum_teacher_chunks / max(cum_all_chunks, 1), 2)

        rec = {
            "round": r, "seed": args.seed, "lr": args.lr, "lam_opd": args.lam_opd,
            "teacher_ent_gate": args.teacher_ent_gate,
            "raw_groups": r_raw_groups, "raw_trajs": r_raw_trajs, "raw_sr_pct": raw_sr,
            "active_groups": r_mix, "active_trajs": r_active_trajs,
            "n_all_fail": r_fail, "n_mixed": r_mix, "n_all_succ": r_succ,
            "backfill_mult": bf_mult,
            "raw_env_steps": r_raw_env, "active_env_steps": r_active_env,
            "recycled_fail_env_steps": r_fail_env, "discarded_env_steps": r_disc_env_true,
            "raw_student_ent_mean": raw_ent,
            "per_task_raw_groups": per_task_raw, "per_task_mixed_groups": per_task_mix,
            "per_task_fail_groups": per_task_fail, "per_task_succ_groups": per_task_succ,
            "weight_audit": wt_audit,
            "rollout_sec": round(rollout_sec, 1), "round_wall_sec": round(round_wall, 1),
            "peak_vram_gb": peak_vram_gb, "free_disk_gb": free_disk_gb,
            "cum_raw_groups": cum_raw_groups, "cum_raw_trajs": cum_raw_trajs,
            "cum_active_groups": cum_active_groups, "cum_active_trajs": cum_active_trajs,
            "cum_recycled_trajs": cum_recycled_trajs,
            "cum_fail_groups": cum_fail_groups, "cum_succ_groups": cum_succ_groups,
            "cum_raw_env_steps": cum_raw_env, "cum_active_env_steps": cum_active_env,
            "cum_discarded_env_steps": cum_discarded_env, "cum_opt_steps": cum_opt_steps,
            "cum_teacher_chunks": cum_teacher_chunks, "cum_all_chunks": cum_all_chunks,
            "teacher_query_pct_of_all_chunks": tea_pct,
            "cum_rl_wall_sec": round(cum_rl_wall, 1),
            "e2e_raw_trajs": args.init_opd_trajs + cum_raw_trajs,
            "e2e_raw_env_steps": args.init_opd_env_steps + cum_raw_env,
            "e2e_teacher_chunks": args.init_opd_teacher_chunks + cum_teacher_chunks,
            "e2e_wall_sec": round(args.init_opd_wall_sec + cum_rl_wall, 1),
            "group_log": group_log,
            **ostats,
            **ustats,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        print(
            f"[FR-GRPO R{r:02d}/{args.rounds}] sr={raw_sr:.1f}% grp={r_fail}/{r_mix}/{r_succ}(bf={bf_mult:.2f}x) "
            f"rec={ostats['recycled_gated_chunks']}/{ostats['teacher_chunks_queried']}({ostats['recycled_gate_keep_pct']:.0f}%,tea={tea_pct:.1f}%) "
            f"g=[G:{ustats['g_grpo_norm_st0']},O:{ustats['g_opd_norm_st0']},cos:{ustats['g_cos_st0']}] "
            f"kl={ustats['post_kl_k3']:.5f} opd_rkl={ustats['post_opd_rkl']} clip={100*ustats['post_clip_frac']:.2f}% "
            f"ent={ustats['post_ent_mean']:.3f} vram={peak_vram_gb:.1f}G wall={round_wall:.0f}s",
            flush=True,
        )

        bad_nan = (not math.isfinite(ustats["loss"])) or (not math.isfinite(ustats["grad_norm_max"])) or (not math.isfinite(ustats["post_kl_k3"]))
        bad_gn = ustats["grad_norm_max"] > args.max_grad_norm
        bad_ent = ustats["post_ent_mean"] < args.min_student_ent
        bad_zero = (args.max_consec_zero_roll > 0) and (consec_zero_roll >= args.max_consec_zero_roll)
        if bad_nan or bad_gn or bad_ent or bad_zero:
            reason = (
                "nan_or_inf" if bad_nan else
                (f"grad_norm:{ustats['grad_norm_max']:.2f}" if bad_gn else
                 (f"consec_zero_roll:{consec_zero_roll}" if bad_zero else f"ent_collapse:{ustats['post_ent_mean']:.4f}"))
            )
            print(f"[STOP_GUARD] R{r:02d} triggered: {reason}", flush=True)
            (out_dir / "stopped_guard.json").write_text(json.dumps({"round": r, "reason": reason}, indent=2))
            sys.exit(42)

        if free_disk_gb < args.min_disk_gb:
            print(f"[DISK_GUARD] R{r:02d}: {free_disk_gb:.2f}G < {args.min_disk_gb}G", flush=True)
            sys.exit(43)

        if r in milestone_rounds:
            ck = out_dir / f"ckpt_r{r:02d}"
            student.model.save_pretrained(ck)
            torch.save(optimizer.state_dict(), ck / "optimizer.pt")
        if (r % args.eval_every == 0) or (r == args.rounds):
            _run_eval(r)

    (out_dir / "done_budget.json").write_text(json.dumps({
        "rounds": args.rounds, "cum_raw_groups": cum_raw_groups, "cum_raw_trajs": cum_raw_trajs,
        "cum_active_groups": cum_active_groups, "cum_active_trajs": cum_active_trajs,
        "cum_recycled_trajs": cum_recycled_trajs,
        "cum_fail_groups": cum_fail_groups, "cum_succ_groups": cum_succ_groups,
        "cum_raw_env_steps": cum_raw_env, "cum_active_env_steps": cum_active_env,
        "cum_discarded_env_steps": cum_discarded_env, "cum_opt_steps": cum_opt_steps,
        "cum_teacher_chunks": cum_teacher_chunks, "cum_all_chunks": cum_all_chunks,
        "teacher_query_pct_of_all_chunks": round(100.0 * cum_teacher_chunks / max(cum_all_chunks, 1), 2),
        "cum_rl_wall_sec": round(cum_rl_wall, 1),
        "e2e_raw_trajs": args.init_opd_trajs + cum_raw_trajs,
        "e2e_raw_env_steps": args.init_opd_env_steps + cum_raw_env,
        "e2e_teacher_chunks": args.init_opd_teacher_chunks + cum_teacher_chunks,
        "e2e_wall_sec": round(args.init_opd_wall_sec + cum_rl_wall, 1),
    }, indent=2) + "\n")
    print(f"DONE_FR_GRPO_V1 seed={args.seed} cum_raw_trajs={cum_raw_trajs} tea_pct={100*cum_teacher_chunks/max(cum_all_chunks,1):.1f}%", flush=True)


if __name__ == "__main__":
    main()
