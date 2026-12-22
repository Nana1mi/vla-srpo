"""60-second root-cause diagnostic on S17 GPU 0:
1. Compare current forward_chunk_logits (no STOP_INDEX) vs exact official (with STOP_INDEX=2)
   on Student & Teacher at t=0 AND student rollout states (t=0..500), plus T2 Val 30-39 Greedy SR!
2. Verify gradient norms across vision_backbone / projector / language_model / lm_head LoRA layers.
3. Inspect Teacher vs Student entropy, top-1 prob, and r_OPD on matching vs mismatching tokens
   across T_stu & T_tea combos on REAL T2 rollout chunks!
"""
import os
import sys
import time
from pathlib import Path
import numpy as np

for p in ("v2", "native/deps", "native", "horizon", "."):
    if Path(p).exists():
        sys.path.insert(0, str(Path(p).resolve()))

import torch
import libero10_srpo_opd_v2 as eng


def forward_with_stop(wrapper, imgs_u8, prompt_ids_cpu, fixed_batch_size=4, append_stop=True):
    orig_B = len(imgs_u8)
    if fixed_batch_size > 0:
        if orig_B > fixed_batch_size:
            return torch.cat([
                forward_with_stop(wrapper, imgs_u8[s:s + fixed_batch_size], prompt_ids_cpu, fixed_batch_size, append_stop)
                for s in range(0, orig_B, fixed_batch_size)
            ], dim=0)
        if orig_B < fixed_batch_size:
            imgs_u8 = list(imgs_u8) + [imgs_u8[-1]] * (fixed_batch_size - orig_B)
    B = len(imgs_u8)
    pix = wrapper.preprocess_imgs(imgs_u8)
    p_ids = prompt_ids_cpu.to(wrapper.device).expand(B, -1)
    n_prompt_tokens = p_ids.shape[1] - 1
    lm = wrapper.base.language_model
    text_emb = lm.model.embed_tokens(p_ids)
    vision_emb = wrapper.base.projector(wrapper.base.vision_backbone(pix))
    n_patches = vision_emb.shape[1]
    zero_act_emb = torch.zeros((B, eng.N_ACT_TOKENS, text_emb.shape[-1]), device=wrapper.device, dtype=text_emb.dtype)
    parts = [text_emb[:, :1], vision_emb, text_emb[:, 1:], zero_act_emb]
    if append_stop:
        stop_ids = torch.full((B, 1), 2, device=wrapper.device, dtype=p_ids.dtype)
        parts.append(lm.model.embed_tokens(stop_ids))
    mm_emb = torch.cat(parts, dim=1)
    S = mm_emb.shape[1]
    bidi_mask = torch.zeros((B, 1, S, S), device=wrapper.device, dtype=mm_emb.dtype)
    pos_ids = torch.arange(S, device=wrapper.device).unsqueeze(0).expand(B, -1)
    out = lm.model(inputs_embeds=mm_emb, attention_mask=bidi_mask, position_ids=pos_ids, use_cache=False, return_dict=True)
    start = n_patches + n_prompt_tokens
    act_hidden = out.last_hidden_state[:, start:start + eng.N_ACT_TOKENS, :]
    act_logits = lm.lm_head(act_hidden).float()[:, :, eng.LO:eng.HI]
    return act_logits.view(B, eng.NUM_CHUNKS, eng.ACTION_DIM, 256)[:orig_B]


def eval_with_stop(wrapper, task_id, inits, append_stop):
    wrapper.to_gpu()
    wrapper.model.eval()
    instruction, envs, obs_list = eng.make_libero10_envs(task_id, inits)
    p_cpu = wrapper.encode_prompt_cpu(instruction)
    n = len(inits)
    done = [False] * n
    succ = [False] * n
    st = [0] * n
    try:
        while any(not d for d in done):
            active = [i for i, d in enumerate(done) if not d]
            imgs = [eng.obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
            with torch.no_grad():
                logits = forward_with_stop(wrapper, imgs, p_cpu, fixed_batch_size=4, append_stop=append_stop)
                idx = logits.argmax(dim=-1)
                toks = (idx + eng.LO).cpu().numpy().astype(np.int64)
            raw = eng.decode_action_tokens(toks.reshape(-1, eng.ACTION_DIM), wrapper.stats).reshape(len(active), eng.NUM_CHUNKS, eng.ACTION_DIM)
            env_acts = eng.libero_env_action(raw)
            for bi, i in enumerate(active):
                for k in range(eng.NUM_CHUNKS):
                    if done[i] or st[i] >= eng.MAX_STEPS:
                        done[i] = True
                        break
                    obs_list[i], _, env_done, _ = envs[i].step(env_acts[bi, k].tolist())
                    st[i] += 1
                    if envs[i].check_success():
                        succ[i] = True
                        done[i] = True
                        break
                    elif env_done or st[i] >= eng.MAX_STEPS:
                        done[i] = True
                        break
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:
                pass
    return sum(succ), n, succ


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", default="Haozhan72/Openvla-oft-SFT-libero10-traj1")
    ap.add_argument("--teacher-dir", default="RLinf/RLinf-OpenVLAOFT-GRPO-LIBERO-long")
    args = ap.parse_args()
    stu = eng.OpenVLAOFTModelWrapper(args.student_dir, is_student=True)
    tea = eng.OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False)

    # 1. Collect 1 real T2 group (init 0, 2 rollouts: 1 likely succ, 1 likely fail)
    stu.to_gpu()
    rng = np.random.default_rng(42)
    trajs = eng.rollout_group(stu, task_id=2, init_id=9, group_id=0, group_size=2, temp=0.7, rng=rng, rollout_sub_batch=4)
    # Also grab T2 init 0 (mostly succ)
    trajs += eng.rollout_group(stu, task_id=2, init_id=0, group_id=1, group_size=2, temp=0.7, rng=rng, rollout_sub_batch=4)
    inst = trajs[0].instruction
    p_cpu = stu.encode_prompt_cpu(inst)
    sample_imgs = []
    sample_tags = []
    for tr in trajs:
        M = len(tr.imgs)
        for frac, lbl in [(0.0, "start"), (0.3, "early"), (0.6, "mid"), (0.95, "late")]:
            k = min(M - 1, int(frac * M))
            sample_imgs.append(tr.imgs[k])
            sample_tags.append(f"r={int(tr.reward)}_{lbl}_c{k}/{M}")
    print(f"Collected {len(sample_imgs)} states from 4 T2 trajs (rewards={[int(t.reward) for t in trajs]})", flush=True)

    # 2. Compare NO-STOP vs WITH-STOP on Student
    with torch.no_grad():
        s_nostop = forward_with_stop(stu, sample_imgs, p_cpu, 4, append_stop=False).cpu().numpy()
        s_stop = forward_with_stop(stu, sample_imgs, p_cpu, 4, append_stop=True).cpu().numpy()
    print(f"\n=== [1] STOP_INDEX=2 EFFECT ON STUDENT ({len(sample_imgs)} states) ===", flush=True)
    print(f"  max|logit_diff|={np.abs(s_nostop - s_stop).max():.4f} mean|diff|={np.abs(s_nostop - s_stop).mean():.4f} "
          f"argmax_match={100*(s_nostop.argmax(-1)==s_stop.argmax(-1)).mean():.1f}%", flush=True)
    for name, arr in [("STU_NO_STOP", s_nostop), ("STU_W_STOP ", s_stop)]:
        for T in (0.7, 1.0, 1.6):
            x = arr / T; x -= x.max(-1, keepdims=True); p = np.exp(x); p /= p.sum(-1, keepdims=True)
            ent = -(p * np.log(p + 1e-12)).sum(-1).mean()
            print(f"  {name} T={T}: ent={ent:.4f} top1={p.max(-1).mean():.4f}", flush=True)

    # 3. Gradient flow check across submodules
    print("\n=== [2] GRADIENT FLOW CHECK ACROSS 439 LoRA MODULES ===", flush=True)
    logits = stu.forward_chunk_logits(sample_imgs[:4], p_cpu, fixed_batch_size=4)
    loss = logits.mean()
    loss.backward()
    groups = {"vision_backbone": [], "projector": [], "language_model.model": [], "lm_head": []}
    for n, p in stu.model.named_parameters():
        if not p.requires_grad:
            continue
        gn = 0.0 if p.grad is None else float(p.grad.detach().norm().item())
        for g in groups:
            if g in n:
                groups[g].append(gn)
                break
    for g, vals in groups.items():
        nz = sum(v > 0 for v in vals)
        print(f"  {g:22s}: n_tensors={len(vals):4d} nonzero={nz:4d} mean_gn={np.mean(vals) if vals else 0:.5f}", flush=True)
    stu.model.zero_grad(set_to_none=True)

    # 4. Eval Student on T2 val 30-39 WITH vs WITHOUT STOP_INDEX
    ok0, n0, s0 = eval_with_stop(stu, 2, list(range(30, 40)), append_stop=False)
    ok1, n1, s1 = eval_with_stop(stu, 2, list(range(30, 40)), append_stop=True)
    print(f"\n=== [3] T2 VAL (30-39) STUDENT GREEDY: NO_STOP={ok0}/{n0} vs WITH_STOP={ok1}/{n1} ===", flush=True)
    print(f"  NO_STOP  : {[int(x) for x in s0]}", flush=True)
    print(f"  WITH_STOP: {[int(x) for x in s1]}", flush=True)
    stu.to_cpu()

    # 5. Compare NO-STOP vs WITH-STOP on Teacher
    tea.to_gpu()
    with torch.no_grad():
        t_nostop = forward_with_stop(tea, sample_imgs, p_cpu, 4, append_stop=False).cpu().numpy()
        t_stop = forward_with_stop(tea, sample_imgs, p_cpu, 4, append_stop=True).cpu().numpy()
    print(f"\n=== [4] STOP_INDEX=2 EFFECT ON TEACHER ({len(sample_imgs)} states) ===", flush=True)
    print(f"  max|logit_diff|={np.abs(t_nostop - t_stop).max():.4f} mean|diff|={np.abs(t_nostop - t_stop).mean():.4f} "
          f"argmax_match={100*(t_nostop.argmax(-1)==t_stop.argmax(-1)).mean():.1f}%", flush=True)
    for name, arr in [("TEA_NO_STOP", t_nostop), ("TEA_W_STOP ", t_stop)]:
        for T in (0.7, 1.0, 1.6):
            x = arr / T; x -= x.max(-1, keepdims=True); p = np.exp(x); p /= p.sum(-1, keepdims=True)
            ent = -(p * np.log(p + 1e-12)).sum(-1).mean()
            print(f"  {name} T={T}: ent={ent:.4f} top1={p.max(-1).mean():.4f}", flush=True)

    # Per-state breakdown: why was tea_ent so huge?!
    print("\n=== [5] PER-STATE ENTROPY (T=1.0) NO_STOP vs WITH_STOP ===", flush=True)
    def ent_per_state(arr, T=1.0):
        x = arr / T; x -= x.max(-1, keepdims=True); p = np.exp(x); p /= p.sum(-1, keepdims=True)
        return -(p * np.log(p + 1e-12)).sum(-1).mean(axis=(1, 2))
    es0, es1 = ent_per_state(s_nostop, 1.0), ent_per_state(s_stop, 1.0)
    et0, et1 = ent_per_state(t_nostop, 1.0), ent_per_state(t_stop, 1.0)
    for i, tag in enumerate(sample_tags):
        am0 = (s_nostop[i].argmax(-1) == t_nostop[i].argmax(-1)).mean()
        am1 = (s_stop[i].argmax(-1) == t_stop[i].argmax(-1)).mean()
        print(f"  {tag:18s}: stu_ent={es0[i]:.3f}->{es1[i]:.3f} | tea_ent={et0[i]:.3f}->{et1[i]:.3f} | am={100*am0:.0f}%->{100*am1:.0f}%", flush=True)

    ok_t0, n_t0, st0 = eval_with_stop(tea, 2, list(range(30, 40)), append_stop=False)
    ok_t1, n_t1, st1 = eval_with_stop(tea, 2, list(range(30, 40)), append_stop=True)
    print(f"\n=== [6] T2 VAL (30-39) TEACHER GREEDY: NO_STOP={ok_t0}/{n_t0} vs WITH_STOP={ok_t1}/{n_t1} ===", flush=True)
    print(f"  NO_STOP  : {[int(x) for x in st0]}", flush=True)
    print(f"  WITH_STOP: {[int(x) for x in st1]}", flush=True)


if __name__ == "__main__":
    main()
