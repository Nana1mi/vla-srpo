#!/usr/bin/env python3
"""Fixed-rollout GRPO LR sweep & group-mix / backfill diagnostic (SimpleVLA-RL aligned).

For a given checkpoint (e.g., Gate R10, All R10, All R50):
  1. Collects N groups (G=8, T=1.6, train_inits 0..29, never test 40..49) using the
     exact SimpleVLA-RL native environment/action pipeline.
  2. Records exact group outcomes: all_fail (0/8), mixed (1..7/8), all_succ (8/8),
     raw env steps, raw trajs, active (mixed) trajs, discarded trajs, estimated
     backfill multiplier (1 / mixed_frac), and rollout/time stats.
  3. Runs a clean fixed-rollout GRPO LR sweep over {5e-6, 1e-5, 2e-5} (each starting from
     an exact fresh copy of the LoRA weights + fresh AdamW optimizer — ZERO mutation of
     the source checkpoint!), using exact SimpleVLA-RL GRPO defaults:
       - ddof=1 group-relative advantage (or logged ddof=0 parity)
       - filter out 0/8 and 8/8 groups (mixed-only update)
       - token-level ratio = exp(new_lp - old_lp)
       - asymmetric PPO clip: low=0.2, high=0.28
       - trajectory-mean loss reduction (each active traj weighted equally!)
       - kl_coef=0.0, entropy_coeff=0.0, grad_clip=1.0, ppo_epochs=1, 4 opt steps
  4. Reports: st0_max_err, approx_kl (k3 & -log_ratio), clip_frac (total/low/high),
     ratio quantiles (p01/p05/p50/p95/p99/min/max), grad_norm, student_ent (before/after),
     actual LoRA parameter delta (L2 & relative %), peak VRAM, and est. round wall time.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np


def _build_grpo_samples(trajs, ddof: int = 1):
    by_g: dict[int, list[int]] = {}
    for i, tr in enumerate(trajs):
        by_g.setdefault(tr.group_id, []).append(i)

    n_all_fail = n_mixed = n_all_succ = 0
    per_group = []
    active_samples = []
    raw_trajs = len(trajs)
    raw_env_steps = int(sum(tr.env_steps for tr in trajs))
    raw_chunks = int(sum(len(tr.imgs) for tr in trajs))
    active_trajs = 0
    active_env_steps = 0
    active_valid_toks = 0

    for gid, idxs in sorted(by_g.items()):
        rews = np.array([trajs[i].reward for i in idxs], dtype=np.float32)
        ok_cnt = int((rews >= 0.5).sum())
        mu = float(rews.mean())
        sd = float(rews.std(ddof=ddof)) if len(rews) > 1 else 0.0
        tid = int(trajs[idxs[0]].task_id)
        iid = int(trajs[idxs[0]].init_id)
        if ok_cnt == 0:
            cls = "all_fail"
            n_all_fail += 1
        elif ok_cnt == len(idxs):
            cls = "all_succ"
            n_all_succ += 1
        else:
            cls = "mixed"
            n_mixed += 1
        per_group.append({
            "group_id": gid, "task_id": tid, "init_id": iid,
            "ok": ok_cnt, "n": len(idxs), "class": cls,
            "env_steps": int(sum(trajs[i].env_steps for i in idxs)),
        })
        if cls != "mixed":
            continue
        for i in idxs:
            tr = trajs[i]
            adv = float((tr.reward - mu) / (sd + 1e-6))
            traj_toks = float(tr.valid_mask.sum())
            if traj_toks <= 0:
                continue
            active_trajs += 1
            active_env_steps += int(tr.env_steps)
            active_valid_toks += int(traj_toks)
            for m in range(len(tr.imgs)):
                vm = tr.valid_mask[m]
                if not vm.any():
                    continue
                active_samples.append({
                    "traj_idx": i,
                    "traj_valid_toks": traj_toks,
                    "img": tr.imgs[m],
                    "instruction": tr.instruction,
                    "token_ids": tr.token_ids[m],
                    "old_log_probs": tr.old_log_probs[m],
                    "valid_mask": vm,
                    "adv": adv,
                    "reward": float(tr.reward),
                })

    n_groups = len(by_g)
    mixed_frac = n_mixed / max(n_groups, 1)
    gstats = {
        "n_groups": n_groups,
        "n_all_fail": n_all_fail,
        "n_mixed": n_mixed,
        "n_all_succ": n_all_succ,
        "all_fail_pct": round(100.0 * n_all_fail / max(n_groups, 1), 2),
        "mixed_pct": round(100.0 * mixed_frac, 2),
        "all_succ_pct": round(100.0 * n_all_succ / max(n_groups, 1), 2),
        "raw_trajs": raw_trajs,
        "active_trajs": active_trajs,
        "discarded_trajs": raw_trajs - active_trajs,
        "raw_env_steps": raw_env_steps,
        "active_env_steps": active_env_steps,
        "discarded_env_steps": raw_env_steps - active_env_steps,
        "raw_chunks": raw_chunks,
        "active_chunks": len(active_samples),
        "active_valid_toks": active_valid_toks,
        "est_backfill_mult": round(1.0 / mixed_frac, 3) if mixed_frac > 0 else None,
        "rollout_sr_pct": round(100.0 * sum(tr.reward for tr in trajs) / max(raw_trajs, 1), 2),
        "mean_student_ent": round(float(np.mean([tr.student_ent.mean() for tr in trajs])), 4) if trajs else None,
        "per_group": per_group,
    }
    return active_samples, gstats


def _run_one_lr(
    torch, student, orig_lora_state, samples, prompt_cache,
    lr: float, wd: float, opt_steps: int, micro_bs: int,
    opd_temp: float, clip_low: float, clip_high: float, grad_clip: float,
    reduction: str, seed: int,
) -> dict:
    # Restore exact initial LoRA weights & create fresh AdamW
    with torch.no_grad():
        for name, p in student.model.named_parameters():
            if name in orig_lora_state:
                p.copy_(orig_lora_state[name].to(device=p.device, dtype=p.dtype))
    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    init_vec = torch.cat([p.detach().float().cpu().reshape(-1) for p in lora_params])
    init_norm = float(init_vec.norm().item())

    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=wd)
    student.model.train()

    # Trajectory-level shuffling so each minibatch matches SimpleVLA-RL's trajectory batches
    rng = np.random.default_rng(seed + 555)
    traj_ids = sorted({s["traj_idx"] for s in samples})
    n_active_trajs = len(traj_ids)
    tot_active_toks = sum(float(s["valid_mask"].sum()) for s in samples)
    steps = max(1, min(opt_steps, max(1, n_active_trajs)))
    perm_t = rng.permutation(traj_ids)
    traj_splits = np.array_split(perm_t, steps)

    t0 = time.monotonic()
    st0_max_err: Optional[float] = None
    step_logs = []
    all_ratios = []
    all_ents = []

    for si, t_split in enumerate(traj_splits):
        t_set = {int(x) for x in t_split}
        idxs = [i for i, s in enumerate(samples) if s["traj_idx"] in t_set]
        if not idxs:
            continue
        n_mb_trajs = len(t_set)
        mb_tok_total = sum(float(samples[i]["valid_mask"].sum()) for i in idxs)
        optimizer.zero_grad(set_to_none=True)

        # Group by instruction for clean zero-pad forward passes
        by_inst: dict[str, list[int]] = {}
        for i in idxs:
            by_inst.setdefault(samples[i]["instruction"], []).append(i)

        mb_loss_val = 0.0
        kl_k3_num = kl_neg_num = clip_tot = clip_lo = clip_hi = tok_cnt = 0.0
        step_ratios = []
        step_ents = []

        for inst, arr in by_inst.items():
            p_cpu = prompt_cache[inst]
            for s in range(0, len(arr), micro_bs):
                sub = arr[s : s + micro_bs]
                imgs = [samples[i]["img"] for i in sub]
                toks = torch.as_tensor(np.stack([samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                old_lp = torch.as_tensor(np.stack([samples[i]["old_log_probs"] for i in sub]), device=student.device, dtype=torch.float32)
                vm = torch.as_tensor(np.stack([samples[i]["valid_mask"] for i in sub]), device=student.device, dtype=torch.float32)
                adv = torch.as_tensor(
                    np.array([samples[i]["adv"] for i in sub], dtype=np.float32)[:, None, None],
                    device=student.device, dtype=torch.float32,
                )
                logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_bs)
                lp_all = (logits / opd_temp).log_softmax(dim=-1)
                new_lp = lp_all.gather(-1, (toks - 31744)[..., None]).squeeze(-1)

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv
                tok_loss = -torch.minimum(surr1, surr2) * vm

                if reduction == "traj_mean":
                    t_toks = torch.as_tensor(
                        np.array([samples[i]["traj_valid_toks"] for i in sub], dtype=np.float32)[:, None, None],
                        device=student.device, dtype=torch.float32,
                    )
                    micro_loss = (tok_loss / t_toks).sum() / float(n_mb_trajs)
                else:
                    micro_loss = tok_loss.sum() / max(mb_tok_total, 1.0)

                micro_loss.backward()
                mb_loss_val += float(micro_loss.detach().item())

                with torch.no_grad():
                    vm_b = vm > 0.5
                    if vm_b.any():
                        r_v = ratio.detach()[vm_b]
                        lr_v = log_ratio.detach()[vm_b]
                        ent_v = (-(lp_all.detach().exp() * lp_all.detach()).sum(dim=-1))[vm_b]
                        if si == 0:
                            err = float((r_v - 1.0).abs().max().item())
                            st0_max_err = err if st0_max_err is None else max(st0_max_err, err)
                        kl_k3_num += float((r_v - 1.0 - lr_v).sum().item())
                        kl_neg_num += float((-lr_v).sum().item())
                        clip_lo += float((r_v < 1.0 - clip_low).sum().item())
                        clip_hi += float((r_v > 1.0 + clip_high).sum().item())
                        clip_tot += float(((r_v < 1.0 - clip_low) | (r_v > 1.0 + clip_high)).sum().item())
                        tok_cnt += float(vm_b.sum().item())
                        step_ratios.append(r_v.cpu().numpy())
                        step_ents.append(ent_v.cpu().numpy())

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
        optimizer.step()
        sr_cat = np.concatenate(step_ratios) if step_ratios else np.array([1.0])
        se_cat = np.concatenate(step_ents) if step_ents else np.array([0.0])
        all_ratios.append(sr_cat)
        all_ents.append(se_cat)
        step_logs.append({
            "step": si + 1,
            "n_mb_trajs": n_mb_trajs,
            "loss": round(mb_loss_val, 5),
            "grad_norm": round(gn, 4),
            "approx_kl_k3": round(kl_k3_num / max(tok_cnt, 1.0), 6),
            "approx_kl_neg": round(kl_neg_num / max(tok_cnt, 1.0), 6),
            "clip_frac": round(clip_tot / max(tok_cnt, 1.0), 5),
            "clip_lo": round(clip_lo / max(tok_cnt, 1.0), 5),
            "clip_hi": round(clip_hi / max(tok_cnt, 1.0), 5),
            "ent_mean": round(float(se_cat.mean()), 4),
            "ratio_p50": round(float(np.percentile(sr_cat, 50)), 4),
            "ratio_p99": round(float(np.percentile(sr_cat, 99)), 4),
        })

    # Post-update parameter delta & post-update ratio/ent on same batch
    cur_vec = torch.cat([p.detach().float().cpu().reshape(-1) for p in lora_params])
    delta_l2 = float((cur_vec - init_vec).norm().item())
    student.model.eval()
    post_r, post_e = [], []
    post_kl_k3 = post_clip = post_tok = 0.0
    by_inst_all: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        by_inst_all.setdefault(s["instruction"], []).append(i)
    with torch.no_grad():
        for inst, arr in by_inst_all.items():
            p_cpu = prompt_cache[inst]
            for s in range(0, len(arr), micro_bs):
                sub = arr[s : s + micro_bs]
                imgs = [samples[i]["img"] for i in sub]
                toks = torch.as_tensor(np.stack([samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                old_lp = torch.as_tensor(np.stack([samples[i]["old_log_probs"] for i in sub]), device=student.device, dtype=torch.float32)
                vm = torch.as_tensor(np.stack([samples[i]["valid_mask"] for i in sub]), device=student.device, dtype=torch.float32)
                logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_bs)
                lp_all = (logits / opd_temp).log_softmax(dim=-1)
                new_lp = lp_all.gather(-1, (toks - 31744)[..., None]).squeeze(-1)
                lr_t = (new_lp - old_lp).clamp(-20.0, 20.0)
                r_t = lr_t.exp()
                vm_b = vm > 0.5
                if vm_b.any():
                    rv = r_t[vm_b]
                    lrv = lr_t[vm_b]
                    post_kl_k3 += float((rv - 1.0 - lrv).sum().item())
                    post_clip += float(((rv < 1.0 - clip_low) | (rv > 1.0 + clip_high)).sum().item())
                    post_tok += float(vm_b.sum().item())
                    post_r.append(rv.cpu().numpy())
                    post_e.append((-(lp_all.exp() * lp_all).sum(dim=-1))[vm_b].cpu().numpy())

    pr = np.concatenate(post_r)
    pe = np.concatenate(post_e)
    qs = np.percentile(pr, [1, 5, 50, 95, 99]).tolist()
    wall = time.monotonic() - t0
    return {
        "lr": lr,
        "reduction": reduction,
        "st0_max_err": st0_max_err,
        "update_wall_sec": round(wall, 1),
        "param_init_l2": round(init_norm, 4),
        "param_delta_l2": round(delta_l2, 6),
        "param_delta_rel_pct": round(100.0 * delta_l2 / max(init_norm, 1e-12), 4),
        "step_logs": step_logs,
        "post_update_same_batch": {
            "approx_kl_k3": round(post_kl_k3 / max(post_tok, 1.0), 6),
            "clip_frac": round(post_clip / max(post_tok, 1.0), 5),
            "ent_mean": round(float(pe.mean()), 4),
            "ratio_min": round(float(pr.min()), 4),
            "ratio_p01": round(qs[0], 4),
            "ratio_p05": round(qs[1], 4),
            "ratio_p50": round(qs[2], 4),
            "ratio_p95": round(qs[3], 4),
            "ratio_p99": round(qs[4], 4),
            "ratio_max": round(float(pr.max()), 4),
        },
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "any_nan": any(not math.isfinite(sl["loss"]) or not math.isfinite(sl["grad_norm"]) for sl in step_logs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", default="v2")
    ap.add_argument("--student-dir", default="v2/ext/models/Openvla-oft-SFT-libero10-traj1")
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--train-inits", default="0-29")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--groups-per-round", type=int, default=10)
    ap.add_argument("--train-temp", type=float, default=1.6)
    ap.add_argument("--opd-temp", type=float, default=1.6)
    ap.add_argument("--lrs", default="5e-6,1e-5,2e-5")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--opt-steps", type=int, default=4)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--reduction", default="traj_mean", choices=["traj_mean", "token_mean"])
    ap.add_argument("--ddof", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    import sys
    sys.path.insert(0, args.engine_dir)
    import libero10_opd_v3_gate as eng

    torch, *_ = eng._import_runtime()
    tasks = eng.parse_int_list(args.tasks)
    train_inits = eng.parse_int_list(args.train_inits)
    eng.guard_no_test_inits(train_inits, "train_inits", allow_test=False)

    student = eng.AlignedOFTWrapper(
        args.student_dir, pipeline="simplevla_native", is_student=True,
        lora_rank=32, lora_alpha=32, lora_init_path=args.lora_dir,
        lora_fp32=True, grad_ckpt=True, allow_offload=False,
    )
    student.to_gpu()
    student.model.eval()
    # Save exact original LoRA state (CPU clone, never mutating disk checkpoint)
    orig_lora = {n: p.detach().cpu().clone() for n, p in student.model.named_parameters() if p.requires_grad}

    sched = eng.build_balanced_schedule(tasks, train_inits, 1, args.groups_per_round, args.seed)
    pairs = sched[0]
    rng = np.random.default_rng(args.seed + 7777)
    max_steps = int(eng.PIPELINE_PRESETS["simplevla_native"]["max_steps"])

    t_roll0 = time.monotonic()
    trajs = []
    for g_idx, (tid, iid) in enumerate(pairs):
        trajs.extend(eng.rollout_group(
            student, tid, iid, g_idx, args.group_size,
            sample_temp=args.train_temp, opd_temp=args.opd_temp, rng=rng,
            env_batch_size=4, rollout_sub_batch=4, max_steps=max_steps,
        ))
    rollout_sec = time.monotonic() - t_roll0
    samples, gstats = _build_grpo_samples(trajs, ddof=args.ddof)
    gstats["rollout_sec"] = round(rollout_sec, 1)
    gstats["pairs"] = pairs
    print(
        f"[GRPO_DIAG {args.tag}] roll={gstats['rollout_sr_pct']}% "
        f"grp(fail/mix/succ)={gstats['n_all_fail']}/{gstats['n_mixed']}/{gstats['n_all_succ']} "
        f"active_trajs={gstats['active_trajs']}/{gstats['raw_trajs']} "
        f"backfill_mult={gstats['est_backfill_mult']}x roll_sec={rollout_sec:.1f}s",
        flush=True,
    )

    prompt_cache = {inst: student.encode_prompt_cpu(inst) for inst in {s["instruction"] for s in samples}}
    lrs = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
    lr_results = []
    if samples:
        for lr in lrs:
            res = _run_one_lr(
                torch, student, orig_lora, samples, prompt_cache,
                lr=lr, wd=args.wd, opt_steps=args.opt_steps, micro_bs=args.micro_batch_size,
                opd_temp=args.opd_temp, clip_low=args.clip_low, clip_high=args.clip_high,
                grad_clip=args.grad_clip, reduction=args.reduction, seed=args.seed,
            )
            lr_results.append(res)
            pu = res["post_update_same_batch"]
            print(
                f"  [LR={lr:.0e}] st0={res['st0_max_err']:.6f} post_kl={pu['approx_kl_k3']:.5f} "
                f"post_clip={pu['clip_frac']:.4f} r=[{pu['ratio_p05']:.3f},{pu['ratio_p50']:.3f},{pu['ratio_p95']:.3f}] "
                f"ent={pu['ent_mean']:.3f} dW_rel={res['param_delta_rel_pct']:.3f}% vram={res['peak_vram_gb']}G wall={res['update_wall_sec']}s",
                flush=True,
            )
    else:
        print(f"[GRPO_DIAG {args.tag}] WARNING: 0 mixed groups collected!", flush=True)

    # Rough per-round wall estimate assuming 1 round = 10 raw groups (no backfill) vs backfilled to 10 mixed groups
    est_update_sec = float(np.mean([r["update_wall_sec"] for r in lr_results])) if lr_results else 0.0
    mult = gstats["est_backfill_mult"] or 1.0
    out = {
        "tag": args.tag,
        "lora_dir": args.lora_dir,
        "config": {
            "group_size": args.group_size, "groups_per_round": args.groups_per_round,
            "train_temp": args.train_temp, "opd_temp": args.opd_temp,
            "lrs": lrs, "wd": args.wd, "opt_steps": args.opt_steps,
            "clip_low": args.clip_low, "clip_high": args.clip_high,
            "grad_clip": args.grad_clip, "reduction": args.reduction, "ddof": args.ddof,
        },
        "group_stats": gstats,
        "lr_sweep": lr_results,
        "est_round_wall_sec_no_backfill": round(rollout_sec + est_update_sec, 1),
        "est_round_wall_sec_with_backfill_to_10mixed": round(rollout_sec * mult + est_update_sec, 1),
    }
    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"[GRPO_DIAG {args.tag}] saved -> {p}", flush=True)


if __name__ == "__main__":
    main()
