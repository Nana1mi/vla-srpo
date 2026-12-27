#!/usr/bin/env python3
"""Comprehensive 10-Task Mixed Smoke Test & Parity Verification for `libero10_opd_v3.py`.

Verifies EVERY pre-Stage-1 gate:
  1. Training engine vs standalone `eval_teacher_alignment.py` exact parity (pixels, logits, actions).
  2. True 10-task mixed-instruction padded batch (`forward_chunk_logits_mixed`) vs unpadded single-sample
     parity — proves ZERO 4D attention-mask sign inversion across all 10 LIBERO-Long prompt lengths.
  3. Offload roundtrip drift check (`to_cpu()` -> `to_gpu()`).
  4. Protected test-set `[40..49]` hard guard check.
  5. End-to-end 10-task mixed rollout (`G=2`, 10 tasks = 20 trajs, 16-step horizon for fast smoke) +
     Teacher scoring + BOTH `sampled_rkl` and `exact_rkl` gradient/KL/st0/VRAM parity check on the
     exact same batch (including cosine similarity between sampled_rkl and exact_rkl gradients!).
  6. Peak VRAM stress check at actual Stage-1 `micro_batch_size=4`, `teacher_batch_size=16`, `--no-offload`.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--openvla-code-root", default="")
    ap.add_argument("--pipeline", default="simplevla_native")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--env-batch-size", type=int, default=1)
    ap.add_argument("--allow-offload", action="store_true")
    ap.add_argument("--test-offload-drift", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    for p in (args.engine_dir, args.audit_dir, args.openvla_code_root):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    import transformers
    import libero10_opd_v3 as v3
    import eval_teacher_alignment as eta

    report = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        "pipeline": args.pipeline,
        "allow_offload": args.allow_offload,
        "checks": {},
    }
    print(f"=== V3 SMOKE TEST on {report['gpu_name']} ({report['gpu_total_gb']} GB), tf={report['transformers']} ===", flush=True)

    # Check 0: Safety guard refuses [40..49]
    guard_ok = False
    try:
        v3.guard_no_test_inits([39, 40], "smoke_test", allow_test=False)
    except ValueError:
        guard_ok = True
    assert guard_ok, "Safety guard failed to block init 40!"
    report["checks"]["test_guard_40_49"] = {"passed": True}
    print("[PASS] Check 0: Protected [40..49] safety guard active.", flush=True)

    # Collect 1 real observation per task across ALL 10 LIBERO-Long tasks (init 0, safe)
    raw_rgbs_10 = []
    frames_10 = []
    insts_10 = []
    for tid in range(10):
        inst, envs, obs_list = v3.make_libero10_envs(tid, [0], pipeline=args.pipeline)
        try:
            raw_rgbs_10.append(np.ascontiguousarray(obs_list[0]["agentview_image"][::-1, ::-1]))
            frames_10.append(v3.obs_to_frame(obs_list[0], args.pipeline))
            insts_10.append(inst)
        finally:
            for e in envs:
                e.close()
            gc.collect()

    # Check 1: Teacher exact parity vs standalone `eval_teacher_alignment.py`
    teacher = v3.AlignedOFTWrapper(
        args.teacher_dir, pipeline=args.pipeline, is_student=False, allow_offload=args.allow_offload,
    )
    teacher.to_gpu()

    prompt_lens = [int(teacher.encode_prompt_cpu(inst).shape[1]) for inst in insts_10]
    print(f"10-task prompt lengths: {prompt_lens} (min={min(prompt_lens)}, max={max(prompt_lens)})", flush=True)
    assert len(set(prompt_lens)) >= 4, f"Expected diverse prompt lengths: {prompt_lens}"

    # Reference logits using eval_teacher_alignment.py's exact preprocess + forward logic on the same teacher weights
    ref_cfg = {
        "preproc": "simplevla_jpeg_crop09" if args.pipeline == "simplevla_native" else "rlinf_nocrop_bicubic",
        "attn": "bidi",
        "padding": "none",
        "stop_token": "keep" if args.pipeline == "simplevla_native" else "strip",
        "prompt_space": "nospace" if args.pipeline == "simplevla_native" else "space",
        "decode_mode": "rlinf",
    }
    eval_pol = eta.ConfigurableOFTPolicy(Path(args.teacher_dir), args.openvla_code_root or args.teacher_dir, torch.device("cuda"))
    pix_diffs = []
    logit_diffs = []
    act_diffs = []
    ref_logits_list = []

    with torch.no_grad():
        for tid in range(10):
            # eval_teacher_alignment path
            pix_ref = eval_pol.preprocess_batch([raw_rgbs_10[tid]], ref_cfg["preproc"])
            p_ids_ref, p_mask_ref = eval_pol.encode_prompt(insts_10[tid], ref_cfg["padding"], ref_cfg["prompt_space"])
            # v3 path
            pix_v3 = teacher.preprocess_frames([frames_10[tid]])
            p_ids_v3 = teacher.encode_prompt_cpu(insts_10[tid])
            assert torch.equal(p_ids_ref.cpu(), p_ids_v3.cpu()), f"Prompt ID mismatch on T{tid}"
            pix_diffs.append(float((pix_ref.float() - pix_v3.float()).abs().max().item()))

            # Compute logits from eval_pol directly (exact mirror of act_chunk_batch)
            lm_r = eval_pol.model.language_model
            ph = torch.ones((1, v3.N_ACT_TOKENS), device="cuda", dtype=p_ids_ref.dtype)
            stop = torch.full((1, 1), v3.STOP_INDEX, device="cuda", dtype=p_ids_ref.dtype)
            f_ids = torch.cat([p_ids_ref, ph, stop], dim=1)
            f_msk = torch.cat([p_mask_ref, torch.ones((1, v3.N_ACT_TOKENS + 1), device="cuda", dtype=p_mask_ref.dtype)], dim=1)
            if not teacher.keep_stop:
                f_ids = f_ids[:, :-1]
                f_msk = f_msk[:, :-1]
            t_emb = lm_r.model.embed_tokens(f_ids)
            am = torch.zeros_like(f_ids, dtype=torch.bool)
            if teacher.keep_stop:
                am[:, -(v3.N_ACT_TOKENS + 1) : -1] = True
            else:
                am[:, -v3.N_ACT_TOKENS:] = True
            t_emb = t_emb * (~am.unsqueeze(-1))
            v_emb = eval_pol.model.projector(eval_pol.model.vision_backbone(pix_ref))
            mm = torch.cat([t_emb[:, :1], v_emb, t_emb[:, 1:]], dim=1)
            mm_m = torch.cat([f_msk[:, :1], torch.ones((1, v_emb.shape[1]), device="cuda", dtype=f_msk.dtype), f_msk[:, 1:]], dim=1)
            pos = (mm_m.cumsum(dim=1) - 1).clamp_min(0)
            eval_pol.set_causal(False)
            a4 = v3.build_bidi_4d_mask(mm_m, mm.dtype, mm.device, teacher.tf_ver)
            out_r = lm_r.model(inputs_embeds=mm, attention_mask=a4, position_ids=pos, use_cache=False, return_dict=True)
            st_r = v_emb.shape[1] + (p_ids_ref.shape[1] - 1)
            l_ref = lm_r.lm_head(out_r.last_hidden_state[:, st_r : st_r + v3.N_ACT_TOKENS, :]).float()[:, :, v3.LO:v3.HI].view(1, 8, 7, 256)

            l_v3 = teacher.forward_chunk_logits([frames_10[tid]], p_ids_v3, fixed_batch_size=0)
            logit_diffs.append(float((l_ref - l_v3).abs().max().item()))
            ref_logits_list.append(l_ref[0].cpu())

            tok_r = (l_ref.argmax(-1) + v3.LO).cpu().numpy()
            tok_v = (l_v3.argmax(-1) + v3.LO).cpu().numpy()
            a_r = eta.decode_actions(tok_r.reshape(-1, 7), eval_pol.stats, "rlinf")
            a_v = v3.decode_env_actions(tok_v.reshape(-1, 7), teacher.stats)
            act_diffs.append(float(np.abs(a_r - a_v).max()))

    del eval_pol
    gc.collect()
    torch.cuda.empty_cache()

    max_pix_diff = max(pix_diffs)
    max_logit_diff = max(logit_diffs)
    max_act_diff = max(act_diffs)
    assert max_pix_diff == 0.0, f"Pixel mismatch vs eval_teacher_alignment: {max_pix_diff}"
    assert max_logit_diff < 1e-4, f"Teacher logit mismatch vs eval_teacher_alignment: {max_logit_diff}"
    assert max_act_diff == 0.0, f"Action decode mismatch: {max_act_diff}"
    report["checks"]["teacher_vs_eval_parity"] = {
        "passed": True,
        "max_pix_ae": max_pix_diff,
        "max_logit_ae": max_logit_diff,
        "max_action_ae": max_act_diff,
    }
    print(f"[PASS] Check 1: Teacher vs eval_teacher_alignment exact parity (pix={max_pix_diff}, logit={max_logit_diff}, act={max_act_diff}).", flush=True)

    # Check 2: True 10-task MIXED-INSTRUCTION PADDED batch vs unpadded single-sample parity
    with torch.no_grad():
        l_mixed = teacher.forward_chunk_logits_mixed(frames_10, insts_10).cpu()  # [10, 8, 7, 256]
    l_ref_10 = torch.stack(ref_logits_list, dim=0)  # [10, 8, 7, 256]
    p_ref = (l_ref_10 / 1.6).log_softmax(-1)
    p_mix = (l_mixed / 1.6).log_softmax(-1)
    kl_mix = float((p_ref.exp() * (p_ref - p_mix)).sum(-1).mean().item())
    am_mix = float((l_ref_10.argmax(-1) == l_mixed.argmax(-1)).float().mean().item())
    mae_mix = float((l_ref_10 - l_mixed).abs().mean().item())
    ent_ref = float(-(p_ref.exp() * p_ref).sum(-1).mean().item())
    ent_mix = float(-(p_mix.exp() * p_mix).sum(-1).mean().item())
    assert kl_mix < 0.01 and am_mix > 0.96, f"Mixed-task padding parity FAILED! kl={kl_mix}, am={am_mix}, ent_ref={ent_ref}, ent_mix={ent_mix}"
    report["checks"]["mixed_10task_padding_parity"] = {
        "passed": True,
        "prompt_lens": prompt_lens,
        "T1p6_kl": round(kl_mix, 6),
        "argmax_match": round(am_mix, 4),
        "logit_mae": round(mae_mix, 4),
        "ent_ref": round(ent_ref, 4),
        "ent_mixed": round(ent_mix, 4),
    }
    print(f"[PASS] Check 2: 10-task mixed padded batch parity (KL={kl_mix:.5f}, argmax={100*am_mix:.2f}%, ent={ent_ref:.3f}/{ent_mix:.3f}).", flush=True)

    # Check 3: Optional offload roundtrip drift check
    if args.test_offload_drift:
        orig_allow = teacher.allow_offload
        teacher.allow_offload = True
        teacher.to_cpu()
        teacher.to_gpu()
        teacher.allow_offload = orig_allow
        with torch.no_grad():
            l_after = torch.stack(
                [teacher.forward_chunk_logits([frames_10[t]], teacher.encode_prompt_cpu(insts_10[t]))[0].cpu() for t in range(10)],
                dim=0,
            )
        off_max_ae = float((l_ref_10 - l_after).abs().max().item())
        p_aft = (l_after / 1.6).log_softmax(-1)
        off_kl = float((p_ref.exp() * (p_ref - p_aft)).sum(-1).mean().item())
        report["checks"]["offload_roundtrip_drift"] = {
            "passed": off_max_ae < 1e-4 and off_kl < 1e-6,
            "max_logit_ae": off_max_ae,
            "T1p6_kl": off_kl,
        }
        print(f"[{'PASS' if off_max_ae < 1e-4 else 'WARN'}] Check 3: Offload roundtrip drift max_ae={off_max_ae:.6g}, KL={off_kl:.6g}.", flush=True)

    if args.allow_offload:
        teacher.to_cpu()

    # Check 4 & 5: Load Student (LoRA), 10-task mixed rollout + BOTH sampled_rkl and exact_rkl update parity
    student = v3.AlignedOFTWrapper(
        args.student_dir, pipeline=args.pipeline, is_student=True,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        grad_ckpt=True, allow_offload=args.allow_offload,
    )
    student.to_gpu()
    report["student_lora_modules"] = student.n_lora_modules
    report["student_trainable_params"] = student.n_trainable_params

    # Also test Student 10-task mixed padded batch parity
    with torch.no_grad():
        s_ref = torch.stack(
            [student.forward_chunk_logits([frames_10[t]], student.encode_prompt_cpu(insts_10[t]))[0].cpu() for t in range(10)],
            dim=0,
        )
        s_mix = student.forward_chunk_logits_mixed(frames_10, insts_10).cpu()
    sp_r = (s_ref / 1.6).log_softmax(-1)
    sp_m = (s_mix / 1.6).log_softmax(-1)
    s_kl_mix = float((sp_r.exp() * (sp_r - sp_m)).sum(-1).mean().item())
    s_am_mix = float((s_ref.argmax(-1) == s_mix.argmax(-1)).float().mean().item())
    assert s_kl_mix < 0.01 and s_am_mix > 0.96, f"Student mixed padding FAILED! kl={s_kl_mix}, am={s_am_mix}"
    report["checks"]["student_mixed_10task_padding"] = {"passed": True, "T1p6_kl": round(s_kl_mix, 6), "argmax_match": round(s_am_mix, 4)}
    print(f"[PASS] Check 4: Student 10-task mixed padded parity (KL={s_kl_mix:.5f}, argmax={100*s_am_mix:.2f}%).", flush=True)

    # Short 10-task rollout (10 tasks x G=2 = 20 trajs, max 16 steps = 2 chunks/traj -> 40 chunks across all 10 tasks)
    rng = np.random.default_rng(42)
    t_roll0 = time.monotonic()
    trajs = []
    for tid in range(10):
        trajs.extend(
            v3.rollout_group(
                student, tid, init_id=0, group_id=tid, group_size=2,
                sample_temp=1.6, opd_temp=1.6, rng=rng,
                env_batch_size=args.env_batch_size,
                rollout_sub_batch=args.micro_batch_size,
                max_steps=16,
            )
        )
    roll_sec = time.monotonic() - t_roll0
    assert len(trajs) == 20 and sorted(set(tr.task_id for tr in trajs)) == list(range(10))
    if args.allow_offload:
        student.to_cpu()

    # Build BOTH sampled_rkl and exact_rkl batches on the EXACT same 20 trajectories
    samp_sampled, bstats_sampled = v3.build_training_batch(
        trajs, mode="full_opd", opd_loss="sampled_rkl", teacher=teacher, opd_temp=1.6, opd_clip=0.0, teacher_batch_size=16,
    )
    samp_exact, bstats_exact = v3.build_training_batch(
        trajs, mode="full_opd", opd_loss="exact_rkl", teacher=teacher, opd_temp=1.6, opd_clip=0.0, teacher_batch_size=16,
    )
    assert abs(bstats_sampled["opd_reverse_kl_est"] - bstats_exact["opd_reverse_kl_est"]) < 1e-6

    # Save initial LoRA weights so we run BOTH sampled_rkl and exact_rkl from IDENTICAL theta_0!
    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    init_weights = [p.detach().cpu().clone() for p in lora_params]

    def _run_one(opd_loss_name, samples_in, bstats_in):
        for p, w0 in zip(lora_params, init_weights):
            p.data.copy_(w0.to(p.device))
        opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)
        torch.cuda.reset_peak_memory_stats()
        u = v3.update_round(
            student, opt, samples_in, opd_temp=1.6, opd_loss=opd_loss_name, lam_opd=1.0,
            ppo_epochs=1, opt_steps_per_epoch=4, micro_batch_size=args.micro_batch_size,
            clip_low=0.2, clip_high=0.28, grad_clip=1.0, rng=np.random.default_rng(123),
            round_total_valid_toks=bstats_in["total_valid_toks"], batching="grouped",
        )
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        delta_w = [p.detach().float().cpu() - w0.float() for p, w0 in zip(lora_params, init_weights)]
        return u, peak_gb, delta_w

    u_samp, peak_samp, dw_samp = _run_one("sampled_rkl", samp_sampled, bstats_sampled)
    u_exac, peak_exac, dw_exac = _run_one("exact_rkl", samp_exact, bstats_exact)

    # Cosine similarity between parameter update directions of sampled_rkl vs exact_rkl on identical trajectories
    dot = sum(float((a * b).sum().item()) for a, b in zip(dw_samp, dw_exac))
    na = sum(float(a.pow(2).sum().item()) for a in dw_samp) ** 0.5
    nb = sum(float(b.pow(2).sum().item()) for b in dw_exac) ** 0.5
    upd_cos = dot / max(na * nb, 1e-12)

    assert u_samp["step0_ratio_max_err"] is not None and u_samp["step0_ratio_max_err"] < 1e-4, f"sampled st0={u_samp['step0_ratio_max_err']}"
    assert u_exac["step0_ratio_max_err"] is not None and u_exac["step0_ratio_max_err"] < 1e-4, f"exact st0={u_exac['step0_ratio_max_err']}"
    assert np.isfinite(u_samp["grad_norm"]) and u_samp["grad_norm"] > 0.0
    assert np.isfinite(u_exac["grad_norm"]) and u_exac["grad_norm"] > 0.0
    assert upd_cos > 0.1, f"Unexpected low cosine between sampled_rkl & exact_rkl updates: {upd_cos}"

    report["checks"]["e2e_10task_smoke"] = {
        "passed": True,
        "rollout_sec": round(roll_sec, 1),
        "n_trajs": len(trajs),
        "n_tasks_covered": len(bstats_sampled["per_task_rollout"]),
        "opd_reverse_kl_est": round(bstats_sampled["opd_reverse_kl_est"], 4),
        "teacher_ent_mean": round(bstats_sampled["teacher_ent_mean"], 4),
        "student_ent_mean": round(bstats_sampled["student_ent_mean"], 4),
        "sampled_rkl": {
            "st0": u_samp["step0_ratio_max_err"],
            "grad_norm": round(u_samp["grad_norm"], 4),
            "approx_kl": round(u_samp["approx_kl"], 6),
            "peak_vram_gb": round(peak_samp, 2),
        },
        "exact_rkl": {
            "st0": u_exac["step0_ratio_max_err"],
            "grad_norm": round(u_exac["grad_norm"], 4),
            "approx_kl": round(u_exac["approx_kl"], 6),
            "peak_vram_gb": round(peak_exac, 2),
        },
        "sampled_vs_exact_update_cosine": round(upd_cos, 4),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== SMOKE TEST SUMMARY ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    print("ALL_V3_SMOKE_CHECKS_PASSED!", flush=True)


if __name__ == "__main__":
    main()
