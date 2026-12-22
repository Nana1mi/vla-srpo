"""Offline Diagnostic Audit Suite (Zero interference with Phase 2A outputs).

Modes:
  1. `--audit-batch-ratio`: Pinpoints root cause of Round 1 `st0_err = 13.67` (B=8 vs B=4 vs grad_ckpt vs offload).
  2. `--audit-parity-dump <out.npz>`: Dumps exact LIBERO T5 init=0 RGB frame + Student/Teacher 56-token logits on a shared input.
  3. `--audit-parity-compare <s17.npz> <hmts.npz>`: Computes cross-machine pixel diff, logit diff, argmax match, KL, action diff.
  4. `--audit-teacher-temp`: Scores ONE fixed batch of Student T=0.7 rollout trajectories with Teacher at T=0.7, 1.0, 1.6
     and reports teacher_ent, opd_raw quantiles, opd_clip_frac, % pos/neg, and exact 256-bin categorical RKL & FKL.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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


def audit_batch_ratio(student_dir: str, task_id: int = 5, temp: float = 0.7):
    try:
        from libero10_srpo_opd_v1 import OpenVLAOFTModelWrapper, make_libero10_envs, obs_to_rgb224, LO
    except ImportError:
        from libero10_srpo_opd import OpenVLAOFTModelWrapper, make_libero10_envs, obs_to_rgb224, LO

    print('=== AUDIT A: STEP-0 RATIO DRIFT (st0_err=13.67) ROOT-CAUSE ISOLATION ===', flush=True)
    stu = OpenVLAOFTModelWrapper(student_dir, is_student=True, lora_rank=32, lora_alpha=16, grad_ckpt=True)
    stu.to_gpu()
    stu.model.eval()

    # Collect 8 real distinct frames from T5 init 12 (8 different trajectories step 0 + step 5)
    inst, envs, obs_list = make_libero10_envs(task_id, [12] * 8)
    p_cpu = stu.encode_prompt_cpu(inst)
    rng = np.random.default_rng(42)
    try:
        for _ in range(3):
            imgs8 = [obs_to_rgb224(o, jpeg_roundtrip=False) for o in obs_list]
            acts, toks8, lps8, _ = stu.sample_chunk_batch(imgs8, p_cpu, temp=temp, rng=rng)
            for i in range(8):
                for k in range(8):
                    obs_list[i], *_ = envs[i].step(acts[i, k].tolist())
        # Final snapshot: 8 distinct observations
        imgs8 = [obs_to_rgb224(o, jpeg_roundtrip=False) for o in obs_list]
        _, toks8, lps8_nograd, _ = stu.sample_chunk_batch(imgs8, p_cpu, temp=temp, rng=rng)
    finally:
        for e in envs:
            e.close()

    def compare(label: str, new_logits: torch.Tensor, ref_lps: np.ndarray, ref_toks: np.ndarray):
        lp_all = (new_logits / temp).log_softmax(dim=-1)
        idx = torch.as_tensor(ref_toks - LO, device=stu.device, dtype=torch.long)[..., None]
        new_lp = lp_all.gather(-1, idx).squeeze(-1)
        old_lp = torch.as_tensor(ref_lps, device=stu.device, dtype=torch.float32)
        log_r = (new_lp - old_lp).clamp(-20.0, 20.0)
        r = log_r.exp()
        k3 = (r - 1.0 - log_r).mean().item()
        max_err = (r - 1.0).abs().max().item()
        cf = ((r < 0.8) | (r > 1.28)).float().mean().item()
        print(f'  [{label:36s}] max|r-1|={max_err:.6f}  k3_kl={k3:.6f}  clip_frac={100*cf:.2f}%  max|d_lp|={(new_lp-old_lp).abs().max().item():.4f}', flush=True)

    # Test 1: Same B=8, no_grad
    with torch.no_grad():
        compare('B=8 no_grad (identical)', stu.forward_chunk_logits(imgs8, p_cpu), lps8_nograd, toks8)

    # Test 2: B=4 no_grad (first 4 of the 8)
    with torch.no_grad():
        compare('B=4 no_grad (vs B=8 old_lp)', stu.forward_chunk_logits(imgs8[:4], p_cpu), lps8_nograd[:4], toks8[:4])

    # Test 3: B=4 WITH grad + grad_ckpt=True (exact Phase 3 forward!)
    logits_b4_grad = stu.forward_chunk_logits(imgs8[:4], p_cpu)
    compare('B=4 with_grad+ckpt (vs B=8 old_lp)', logits_b4_grad.detach(), lps8_nograd[:4], toks8[:4])

    # Test 4: Compare B=4 with_grad+ckpt vs B=4 no_grad!
    with torch.no_grad():
        l4_ng = stu.forward_chunk_logits(imgs8[:4], p_cpu)
        lp4_ng = (l4_ng / temp).log_softmax(dim=-1).gather(-1, torch.as_tensor(toks8[:4] - LO, device=stu.device)[..., None]).squeeze(-1).cpu().numpy()
    compare('B=4 with_grad+ckpt (vs B=4 old_lp)', logits_b4_grad.detach(), lp4_ng, toks8[:4])
    del logits_b4_grad, l4_ng
    torch.cuda.empty_cache()

    # Test 5: B=4 with_grad+ckpt AFTER CPU offload -> GPU reload vs B=4 no_grad BEFORE offload!
    stu.to_cpu()
    stu.to_gpu()
    stu.model.eval()
    logits_b4_post = stu.forward_chunk_logits(imgs8[:4], p_cpu)
    compare('B=4 post-offload (vs B=4 old_lp)', logits_b4_post.detach(), lp4_ng, toks8[:4])
    del logits_b4_post

    # Test 6: B=1 with_grad+ckpt vs B=8 old_lp and vs B=4 old_lp
    logits_b1 = stu.forward_chunk_logits(imgs8[:1], p_cpu)
    compare('B=1 with_grad+ckpt (vs B=8 old_lp)', logits_b1.detach(), lps8_nograd[:1], toks8[:1])
    compare('B=1 with_grad+ckpt (vs B=4 old_lp)', logits_b1.detach(), lp4_ng[:1], toks8[:1])
    del logits_b1

    # Test 7: Permuted B=4 (indices [3,1,0,2]) AND Mixed B=4 (2 from first 4 + 2 from second 4!) vs original B=4 old_lp
    perm = [3, 1, 0, 2]
    logits_perm = stu.forward_chunk_logits([imgs8[i] for i in perm], p_cpu)
    compare('B=4 permuted (vs B=4 old_lp)', logits_perm.detach(), lp4_ng[perm], toks8[perm])
    del logits_perm
    mix_imgs = [imgs8[0], imgs8[1], imgs8[4], imgs8[5]]
    logits_mix = stu.forward_chunk_logits(mix_imgs, p_cpu)
    compare('B=4 mixed-set (vs B=4 old_lp[:2])', logits_mix.detach()[:2], lp4_ng[:2], toks8[:2])
    del logits_mix
    stu.to_cpu()
    del stu
    torch.cuda.empty_cache()


def audit_parity_dump(student_dir: str, teacher_dir: str, shared_img_path: str, out_npz: str, task_id: int = 5):
    from libero10_srpo_opd import OpenVLAOFTModelWrapper, make_libero10_envs, obs_to_rgb224, decode_action_tokens, libero_env_action, LO

    print(f'=== AUDIT B: CROSS-MACHINE PARITY DUMP -> {out_npz} ===', flush=True)
    inst, envs, obs_list = make_libero10_envs(task_id, [0])
    local_img = obs_to_rgb224(obs_list[0], jpeg_roundtrip=False)
    for e in envs:
        e.close()

    if shared_img_path and Path(shared_img_path).exists():
        shared_img = np.load(shared_img_path)
    else:
        shared_img = local_img.copy()
        if shared_img_path:
            Path(shared_img_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(shared_img_path, shared_img)

    # Evaluate Student on BOTH shared_img and local_img (batch_size=1)
    stu = OpenVLAOFTModelWrapper(student_dir, is_student=False)
    stu.to_gpu()
    p_cpu = stu.encode_prompt_cpu(inst)
    with torch.no_grad():
        stu_pix_shared = stu.preprocess_imgs([shared_img]).float().cpu().numpy()
        stu_logits_shared = stu.forward_chunk_logits([shared_img], p_cpu)[0].cpu().numpy()  # [8,7,256]
        stu_logits_local = stu.forward_chunk_logits([local_img], p_cpu)[0].cpu().numpy()
    stu_toks_shared = stu_logits_shared.argmax(axis=-1) + LO
    stu_act_shared = libero_env_action(decode_action_tokens(stu_toks_shared.reshape(-1, 7), stu.stats)).reshape(8, 7)
    stu.to_cpu()
    del stu

    tea = OpenVLAOFTModelWrapper(teacher_dir, is_student=False)
    tea.to_gpu()
    with torch.no_grad():
        tea_logits_shared = tea.forward_chunk_logits([shared_img], p_cpu)[0].cpu().numpy()
    tea_toks_shared = tea_logits_shared.argmax(axis=-1) + LO
    tea_act_shared = libero_env_action(decode_action_tokens(tea_toks_shared.reshape(-1, 7), tea.stats)).reshape(8, 7)
    tea.to_cpu()

    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        instruction=np.array([inst]),
        local_img=local_img,
        shared_img=shared_img,
        stu_pix_shared=stu_pix_shared,
        stu_logits_shared=stu_logits_shared,
        stu_logits_local=stu_logits_local,
        stu_toks_shared=stu_toks_shared,
        stu_act_shared=stu_act_shared,
        tea_logits_shared=tea_logits_shared,
        tea_toks_shared=tea_toks_shared,
        tea_act_shared=tea_act_shared,
    )
    print(f'Saved parity dump to {out_npz} (inst={inst!r})', flush=True)


def audit_parity_compare(path_a: str, path_b: str):
    a = np.load(path_a)
    b = np.load(path_b)
    print(f'=== AUDIT B: CROSS-MACHINE PARITY COMPARISON ({path_a} vs {path_b}) ===')

    def sym_kl(la, lb, T=1.0):
        ta = torch.from_numpy(la / T)
        tb = torch.from_numpy(lb / T)
        pa = ta.softmax(-1); lpa = ta.log_softmax(-1)
        pb = tb.softmax(-1); lpb = tb.log_softmax(-1)
        kl_ab = (pa * (lpa - lpb)).sum(-1).mean().item()
        kl_ba = (pb * (lpb - lpa)).sum(-1).mean().item()
        max_prob_diff = (pa - pb).abs().max().item()
        return kl_ab, kl_ba, max_prob_diff

    img_diff = np.abs(a['local_img'].astype(np.float32) - b['local_img'].astype(np.float32))
    print(f'[1] LIBERO T5 init=0 local RGB diff: max={img_diff.max():.2f}, mean={img_diff.mean():.4f}, pct_diff_px={100*(img_diff>0).mean():.2f}%')

    pix_diff = np.abs(a['stu_pix_shared'] - b['stu_pix_shared'])
    print(f'[2] Preprocessed tensor diff (same shared RGB): max={pix_diff.max():.6f}, mean={pix_diff.mean():.6f}')

    for name, ka, kt, kact in (
        ('Student (shared RGB)', 'stu_logits_shared', 'stu_toks_shared', 'stu_act_shared'),
        ('Student (local RGB)',  'stu_logits_local',  None, None),
        ('Teacher (shared RGB)', 'tea_logits_shared', 'tea_toks_shared', 'tea_act_shared'),
    ):
        ld = np.abs(a[ka] - b[ka])
        ag = (a[ka].argmax(-1) == b[ka].argmax(-1)).mean()
        kl1, kl2, mpd = sym_kl(a[ka], b[ka], T=1.0)
        kl1_07, _, mpd_07 = sym_kl(a[ka], b[ka], T=0.7)
        line = (
            f'[{name:20s}] logit max_diff={ld.max():.4f} mean_diff={ld.mean():.4f} '
            f'argmax_match={100*ag:.1f}% ({int(round(ag*56))}/56) '
            f'KL(T=1)={kl1:.5f} max_dp(T=1)={mpd:.4f} KL(T=0.7)={kl1_07:.5f}'
        )
        print(line)
        if kact:
            ad = np.abs(a[kact] - b[kact])
            print(f'   first-step phys action max_diff={ad[0].max():.5f}, chunk max_diff={ad.max():.5f}')


def audit_teacher_temp(student_dir: str, teacher_dir: str, task_id: int = 5, init_id: int = 12, train_temp: float = 0.7):
    from libero10_srpo_opd import OpenVLAOFTModelWrapper, rollout_group, LO

    print(f'=== AUDIT C: OFFLINE TEACHER TEMP (0.7 / 1.0 / 1.6) ON FIXED STUDENT T={train_temp} ROLLOUTS ===', flush=True)
    stu = OpenVLAOFTModelWrapper(student_dir, is_student=False)
    stu.to_gpu()
    rng = np.random.default_rng(42)
    trajs = rollout_group(stu, task_id=task_id, init_id=init_id, group_id=0, group_size=8, temp=train_temp, rng=rng)
    print(f'Collected G=8 rollouts on T{task_id} init={init_id}: succ={sum(t.reward>0.5 for t in trajs)}/8, total_chunks={sum(len(t.imgs) for t in trajs)}', flush=True)

    # Sample up to 256 chunks (mix of all trajs) and get full 256-bin Student logits
    all_imgs, all_toks, all_old_lp = [], [], []
    inst = trajs[0].instruction
    for tr in trajs:
        for m in range(len(tr.imgs)):
            all_imgs.append(tr.imgs[m])
            all_toks.append(tr.token_ids[m])
            all_old_lp.append(tr.old_log_probs[m])
    # Subsample evenly to 256 chunks for fast exact 256-bin KL
    idx_sub = np.linspace(0, len(all_imgs) - 1, min(256, len(all_imgs))).round().astype(int)
    s_imgs = [all_imgs[i] for i in idx_sub]
    s_toks = np.stack([all_toks[i] for i in idx_sub], axis=0)      # [N, 8, 7]
    s_old_lp = np.stack([all_old_lp[i] for i in idx_sub], axis=0)  # [N, 8, 7]

    p_cpu = stu.encode_prompt_cpu(inst)
    stu_logits_list = []
    with torch.no_grad():
        for s in range(0, len(s_imgs), 16):
            stu_logits_list.append(stu.forward_chunk_logits(s_imgs[s:s + 16], p_cpu).cpu())
    stu_logits = torch.cat(stu_logits_list, dim=0)  # [N, 8, 7, 256]
    stu.to_cpu()
    del stu

    tea = OpenVLAOFTModelWrapper(teacher_dir, is_student=False)
    tea.to_gpu()
    tea_logits_list = []
    with torch.no_grad():
        for s in range(0, len(s_imgs), 16):
            tea_logits_list.append(tea.forward_chunk_logits(s_imgs[s:s + 16], p_cpu).cpu())
    tea_logits = torch.cat(tea_logits_list, dim=0)  # [N, 8, 7, 256]
    tea.to_cpu()

    stu_lp_all = (stu_logits / train_temp).log_softmax(dim=-1)
    stu_p_all = stu_lp_all.exp()
    stu_ent = -(stu_p_all * stu_lp_all).sum(dim=-1).mean().item()
    tok_idx = torch.from_numpy(s_toks - LO)[..., None]
    stu_taken_lp = stu_lp_all.gather(-1, tok_idx).squeeze(-1).numpy()

    print(f'Student (T={train_temp}): ent={stu_ent:.3f} (N={len(s_imgs)} chunks, {s_toks.size} tokens)')
    print('T_tea | tea_ent | raw_mean | raw_std | p05    | p50   | p95   | clip@5 | clip@10 | pos%  | exact_RKL | exact_FKL | argmax_match')
    print('-' * 126)
    for t_tea in (0.7, 1.0, 1.3, 1.6):
        tlp_all = (tea_logits / t_tea).log_softmax(dim=-1)
        tp_all = tlp_all.exp()
        t_ent = -(tp_all * tlp_all).sum(dim=-1).mean().item()
        t_taken = tlp_all.gather(-1, tok_idx).squeeze(-1).numpy()
        raw = (t_taken - stu_taken_lp).reshape(-1)
        exact_rkl = (stu_p_all * (stu_lp_all - tlp_all)).sum(dim=-1).mean().item()
        exact_fkl = (tp_all * (tlp_all - stu_lp_all)).sum(dim=-1).mean().item()
        am = (stu_logits.argmax(-1) == tea_logits.argmax(-1)).float().mean().item()
        print(
            f'{t_tea:5.1f} | {t_ent:7.3f} | {raw.mean():8.3f} | {raw.std():7.3f} | '
            f'{np.percentile(raw, 5):6.2f} | {np.percentile(raw, 50):5.2f} | {np.percentile(raw, 95):5.2f} | '
            f'{100*(np.abs(raw)>=5).mean():5.1f}% | {100*(np.abs(raw)>=10).mean():6.1f}% | '
            f'{100*(raw>0).mean():4.1f}% | {exact_rkl:9.3f} | {exact_fkl:9.3f} | {100*am:5.1f}%'
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--student-dir', default='')
    ap.add_argument('--teacher-dir', default='')
    ap.add_argument('--audit-batch-ratio', action='store_true')
    ap.add_argument('--audit-parity-dump', default='')
    ap.add_argument('--shared-img', default='')
    ap.add_argument('--audit-parity-compare', nargs=2, default=None)
    ap.add_argument('--audit-teacher-temp', action='store_true')
    ap.add_argument('--task-id', type=int, default=5)
    ap.add_argument('--train-temp', type=float, default=0.7)
    a = ap.parse_args()

    if a.audit_batch_ratio:
        audit_batch_ratio(a.student_dir, task_id=a.task_id, temp=a.train_temp)
    if a.audit_parity_dump:
        audit_parity_dump(a.student_dir, a.teacher_dir, a.shared_img, a.audit_parity_dump, task_id=a.task_id)
    if a.audit_parity_compare:
        audit_parity_compare(a.audit_parity_compare[0], a.audit_parity_compare[1])
    if a.audit_teacher_temp:
        audit_teacher_temp(a.student_dir, a.teacher_dir, task_id=a.task_id, train_temp=a.train_temp)


if __name__ == '__main__':
    main()
