#!/usr/bin/env python3
"""SimpleVLA-RL-aligned GRPO trainer (v1) for LIBERO-Long 10-task joint training.

Exact alignment with PRIME-RL/SimpleVLA-RL:
  - Group-relative outcome advantage with torch.std semantics (ddof=1) + 1e-6 eps
  - Dynamic filtering: drop all-fail (0/G) and all-succ (G/G) groups; backfill from a
    shared, epoch-shuffled, task-balanced (task_id, init_id) stream up to target_mixed_groups
  - Never carries over old-policy trajectories across rounds; hard backfill cap stops safely
  - Token-level PPO ratio = exp(new_lp - old_lp) with asymmetric clip (low=0.2, high=0.28)
  - Trajectory-mean loss reduction: each active trajectory weighted equally regardless of length
  - kl_coef=0.0, entropy_coeff=0.0, grad_clip=1.0, ppo_epochs=1, fresh AdamW optimizer

Tracks BOTH RL-only and End-to-End (pre-OPD + GRPO) budgets, per-task group outcomes,
discarded env steps, backfill multipliers, raw-traj milestone checkpoints (800/1600/2400/3200),
and full ratio/KL/clip/entropy/st0 diagnostics.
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


class BalancedPairStream:
    """Deterministic, infinite, epoch-by-epoch task-balanced (task_id, init_id) stream.

    Within each epoch of len(train_inits) * len(tasks) pairs, every (task_id, init_id)
    appears exactly once, interleaved round-robin across tasks.
    Identical seed + tasks + train_inits yields the EXACT same stream across arms.
    """

    def __init__(self, tasks: list[int], train_inits: list[int], seed: int):
        self.tasks = list(tasks)
        self.train_inits = list(train_inits)
        self.rng = np.random.default_rng(seed + 424242)
        self._buf: list[tuple[int, int]] = []
        self.cursor = 0

    def _refill(self) -> None:
        perms = {
            tid: [self.train_inits[int(k)] for k in self.rng.permutation(len(self.train_inits))]
            for tid in self.tasks
        }
        for j in range(len(self.train_inits)):
            for tid in self.tasks:
                self._buf.append((tid, perms[tid][j]))

    def next_pair(self) -> tuple[int, int]:
        if self.cursor >= len(self._buf):
            self._refill()
        pair = self._buf[self.cursor]
        self.cursor += 1
        return pair


def build_group_samples(group_trajs: list, group_id: int, ddof: int = 1) -> tuple[str, list[dict], dict]:
    """Classify one group (all_fail / mixed / all_succ) and return active samples if mixed."""
    rews = np.array([tr.reward for tr in group_trajs], dtype=np.float32)
    ok_cnt = int((rews >= 0.5).sum())
    n_g = len(group_trajs)
    env_steps = int(sum(tr.env_steps for tr in group_trajs))
    tid = int(group_trajs[0].task_id)
    iid = int(group_trajs[0].init_id)
    if ok_cnt == 0:
        return "all_fail", [], {"group_id": group_id, "task_id": tid, "init_id": iid, "ok": 0, "n": n_g, "env_steps": env_steps, "cls": "all_fail"}
    if ok_cnt == n_g:
        return "all_succ", [], {"group_id": group_id, "task_id": tid, "init_id": iid, "ok": ok_cnt, "n": n_g, "env_steps": env_steps, "cls": "all_succ"}

    mu = float(rews.mean())
    sd = float(rews.std(ddof=ddof))
    samples = []
    for loc_i, tr in enumerate(group_trajs):
        adv = float((tr.reward - mu) / (sd + 1e-6))
        t_toks = float(tr.valid_mask.sum())
        if t_toks <= 0.0:
            continue
        traj_uid = group_id * 100 + loc_i
        for m in range(len(tr.imgs)):
            vm = tr.valid_mask[m]
            if not vm.any():
                continue
            samples.append({
                "traj_uid": traj_uid,
                "traj_valid_toks": t_toks,
                "task_id": tid,
                "img": tr.imgs[m],
                "instruction": tr.instruction,
                "token_ids": tr.token_ids[m],
                "old_log_probs": tr.old_log_probs[m],
                "valid_mask": vm,
                "adv": adv,
                "reward": float(tr.reward),
            })
    return "mixed", samples, {"group_id": group_id, "task_id": tid, "init_id": iid, "ok": ok_cnt, "n": n_g, "env_steps": env_steps, "cls": "mixed"}


def verify_traj_mean_weights(samples: list[dict]) -> dict:
    """Audit that sum of per-token weights equals 1/N per active trajectory."""
    by_t: dict[int, float] = {}
    by_r: dict[int, float] = {}
    for s in samples:
        uid = s["traj_uid"]
        w = float(s["valid_mask"].sum()) / float(s["traj_valid_toks"])
        by_t[uid] = by_t.get(uid, 0.0) + w
        by_r[uid] = s["reward"]
    n_t = len(by_t)
    ws = [v / max(n_t, 1) for v in by_t.values()]
    succ_w = sum(v / max(n_t, 1) for u, v in by_t.items() if by_r[u] >= 0.5)
    fail_w = sum(v / max(n_t, 1) for u, v in by_t.items() if by_r[u] < 0.5)
    return {
        "n_active_trajs": n_t,
        "min_traj_weight": round(min(ws), 6) if ws else 0.0,
        "max_traj_weight": round(max(ws), 6) if ws else 0.0,
        "expected_weight": round(1.0 / max(n_t, 1), 6),
        "succ_weight_share": round(succ_w, 4),
        "fail_weight_share": round(fail_w, 4),
    }


def grpo_update_round(
    torch,
    student,
    optimizer,
    samples: list[dict],
    prompt_cache: dict,
    opd_temp: float,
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
    if recompute_old_lp:
        by_i: dict[str, list[int]] = {}
        for i, s in enumerate(samples):
            by_i.setdefault(s["instruction"], []).append(i)
        student.model.eval()
        diffs = []
        with torch.no_grad():
            for inst, arr in by_i.items():
                p_cpu = prompt_cache[inst]
                for s in range(0, len(arr), micro_bs):
                    sub = arr[s : s + micro_bs]
                    logits = student.forward_chunk_logits([samples[i]["img"] for i in sub], p_cpu, fixed_batch_size=micro_bs)
                    lp_all = (logits / opd_temp).log_softmax(dim=-1)
                    toks = torch.as_tensor(np.stack([samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                    rec = lp_all.gather(-1, (toks - 31744)[..., None]).squeeze(-1).cpu().numpy()
                    for k, i in enumerate(sub):
                        vm = samples[i]["valid_mask"]
                        if vm.any():
                            diffs.append(float(np.abs(rec[k][vm] - samples[i]["old_log_probs"][vm]).max()))
                        samples[i]["old_log_probs"] = rec[k]
        max_recompute_diff = max(diffs) if diffs else 0.0

    student.model.train()
    traj_ids = sorted({s["traj_uid"] for s in samples})
    steps_per_ep = max(1, min(opt_steps_per_epoch, max(1, len(traj_ids))))
    t0 = time.monotonic()

    st0_max_err: Optional[float] = None
    losses, gnorms, step_kls, step_clips, step_ents = [], [], [], [], []
    all_ratios = []
    total_opt_steps = 0

    for _ep in range(ppo_epochs):
        perm_t = rng.permutation(traj_ids)
        splits = np.array_split(perm_t, steps_per_ep)
        for t_split in splits:
            t_set = {int(x) for x in t_split}
            idxs = [i for i, s in enumerate(samples) if s["traj_uid"] in t_set]
            if not idxs:
                continue
            n_mb_trajs = len(t_set)
            optimizer.zero_grad(set_to_none=True)

            by_inst: dict[str, list[int]] = {}
            for i in idxs:
                by_inst.setdefault(samples[i]["instruction"], []).append(i)

            mb_loss = kl_num = clip_num = tok_cnt = 0.0
            mb_ratios, mb_ents = [], []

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
                    t_toks = torch.as_tensor(
                        np.array([samples[i]["traj_valid_toks"] for i in sub], dtype=np.float32)[:, None, None],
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
                    # Exact SimpleVLA-RL trajectory-mean reduction
                    micro_loss = (tok_loss / t_toks).sum() / float(n_mb_trajs)
                    micro_loss.backward()
                    mb_loss += float(micro_loss.detach().item())

                    with torch.no_grad():
                        vm_b = vm > 0.5
                        if vm_b.any():
                            rv = ratio.detach()[vm_b]
                            lrv = log_ratio.detach()[vm_b]
                            ev = (-(lp_all.detach().exp() * lp_all.detach()).sum(dim=-1))[vm_b]
                            if total_opt_steps == 0:
                                err = float((rv - 1.0).abs().max().item())
                                st0_max_err = err if st0_max_err is None else max(st0_max_err, err)
                            kl_num += float((rv - 1.0 - lrv).sum().item())
                            clip_num += float(((rv < 1.0 - clip_low) | (rv > 1.0 + clip_high)).sum().item())
                            tok_cnt += float(vm_b.sum().item())
                            mb_ratios.append(rv.cpu().numpy())
                            mb_ents.append(ev.cpu().numpy())

            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
            optimizer.step()
            total_opt_steps += 1
            losses.append(mb_loss)
            gnorms.append(gn)
            step_kls.append(kl_num / max(tok_cnt, 1.0))
            step_clips.append(clip_num / max(tok_cnt, 1.0))
            if mb_ents:
                step_ents.append(float(np.concatenate(mb_ents).mean()))
            if mb_ratios:
                all_ratios.append(np.concatenate(mb_ratios))

    # Post-update ratio & KL audit on the same round batch
    student.model.eval()
    post_kl = post_clip = post_tok = 0.0
    post_r, post_e = [], []
    by_i_all: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        by_i_all.setdefault(s["instruction"], []).append(i)
    with torch.no_grad():
        for inst, arr in by_i_all.items():
            p_cpu = prompt_cache[inst]
            for s in range(0, len(arr), micro_bs):
                sub = arr[s : s + micro_bs]
                logits = student.forward_chunk_logits([samples[i]["img"] for i in sub], p_cpu, fixed_batch_size=micro_bs)
                lp_all = (logits / opd_temp).log_softmax(dim=-1)
                toks = torch.as_tensor(np.stack([samples[i]["token_ids"] for i in sub]), device=student.device, dtype=torch.long)
                old_lp = torch.as_tensor(np.stack([samples[i]["old_log_probs"] for i in sub]), device=student.device, dtype=torch.float32)
                vm = torch.as_tensor(np.stack([samples[i]["valid_mask"] for i in sub]), device=student.device, dtype=torch.float32)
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

    pr = np.concatenate(post_r) if post_r else np.array([1.0])
    pe = np.concatenate(post_e) if post_e else np.array([0.0])
    qs = np.percentile(pr, [1, 5, 50, 95, 99]).tolist()
    return {
        "opt_steps": total_opt_steps,
        "loss": round(float(np.mean(losses)), 6) if losses else 0.0,
        "grad_norm_mean": round(float(np.mean(gnorms)), 4) if gnorms else 0.0,
        "grad_norm_max": round(float(np.max(gnorms)), 4) if gnorms else 0.0,
        "approx_kl_step_mean": round(float(np.mean(step_kls)), 6) if step_kls else 0.0,
        "clip_frac_step_mean": round(float(np.mean(step_clips)), 5) if step_clips else 0.0,
        "post_kl_k3": round(post_kl / max(post_tok, 1.0), 6),
        "post_clip_frac": round(post_clip / max(post_tok, 1.0), 5),
        "post_ent_mean": round(float(pe.mean()), 4),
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
    stream_a = BalancedPairStream(list(range(10)), list(range(30)), seed=42)
    stream_b = BalancedPairStream(list(range(10)), list(range(30)), seed=42)
    pairs_a = [stream_a.next_pair() for _ in range(300)]
    pairs_b = [stream_b.next_pair() for _ in range(300)]
    assert pairs_a == pairs_b, "Stream determinism failed!"
    assert len(set(pairs_a)) == 300, "Epoch 0 must cover all 300 (task, init) pairs exactly once!"
    for tid in range(10):
        assert sum(1 for t, _ in pairs_a[:10] if t == tid) == 1, "First 10 pairs must cover all 10 tasks!"

    # Test ddof=1 & traj_mean equal weighting across unequal lengths (160 vs 512)
    class FakeTraj:
        def __init__(self, task_id, init_id, reward, n_chunks):
            self.task_id = task_id
            self.init_id = init_id
            self.reward = reward
            self.instruction = f"t{task_id}"
            self.imgs = [None] * n_chunks
            self.token_ids = np.zeros((n_chunks, 8, 7), dtype=np.int64)
            self.old_log_probs = np.zeros((n_chunks, 8, 7), dtype=np.float32)
            self.valid_mask = np.ones((n_chunks, 8, 7), dtype=bool)
            self.env_steps = n_chunks * 8

    # 2 succ (short: 20 chunks) + 6 fail (long: 64 chunks)
    gt = [FakeTraj(0, 5, 1.0, 20) for _ in range(2)] + [FakeTraj(0, 5, 0.0, 64) for _ in range(6)]
    cls, samples, info = build_group_samples(gt, group_id=0, ddof=1)
    assert cls == "mixed" and info["ok"] == 2
    expected_sd = float(np.std([1, 1, 0, 0, 0, 0, 0, 0], ddof=1))
    assert abs(samples[0]["adv"] - (0.75 / (expected_sd + 1e-6))) < 1e-5
    wt = verify_traj_mean_weights(samples)
    assert abs(wt["min_traj_weight"] - 0.125) < 1e-6 and abs(wt["max_traj_weight"] - 0.125) < 1e-6
    assert abs(wt["succ_weight_share"] - 0.25) < 1e-4 and abs(wt["fail_weight_share"] - 0.75) < 1e-4
    # Verify all_fail & all_succ dropped
    assert build_group_samples([FakeTraj(0, 5, 0.0, 64) for _ in range(8)], 1)[0] == "all_fail"
    assert build_group_samples([FakeTraj(0, 5, 1.0, 20) for _ in range(8)], 2)[0] == "all_succ"
    print("GRPO_V1 SELFTEST PASSED:", json.dumps(wt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--engine-dir", default="v2")
    ap.add_argument("--student-dir", default="v2/ext/models/Openvla-oft-SFT-libero10-traj1")
    ap.add_argument("--lora-init", required=False)
    ap.add_argument("--out-dir", required=False)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--train-inits", default="0-29")
    ap.add_argument("--eval-inits", default="30-39")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--target-mixed-groups", type=int, default=10)
    ap.add_argument("--max-raw-groups-per-round", type=int, default=40)
    ap.add_argument("--max-cum-raw-trajs", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--env-batch-size", type=int, default=4)
    ap.add_argument("--rollout-sub-batch", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=5)
    ap.add_argument("--train-max-steps", type=int, default=512)
    ap.add_argument("--train-temp", type=float, default=1.6)
    ap.add_argument("--opd-temp", type=float, default=1.6)
    ap.add_argument("--eval-temps", default="0.0,1.6")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--save-milestone-rounds", default="10,20,30")
    ap.add_argument("--raw-traj-milestones", default="800,1600,2400,3200")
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
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-smoke", action="store_true")
    ap.add_argument("--eval-tag", type=int, default=0)
    ap.add_argument("--min-disk-gb", type=float, default=8.0)
    ap.add_argument("--min-student-ent", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=100.0)
    ap.add_argument("--max-consec-zero-roll", type=int, default=3)
    ap.add_argument("--init-opd-trajs", type=int, default=0)
    ap.add_argument("--init-opd-env-steps", type=int, default=0)
    ap.add_argument("--init-opd-wall-sec", type=float, default=0.0)
    ap.add_argument("--init-opd-teacher-chunks", type=int, default=0)
    ap.add_argument("--init-opd-student-toks", type=int, default=0)
    ap.add_argument("--load-optimizer", default="")
    ap.add_argument("--start-round", type=int, default=1)
    ap.add_argument("--stream-skip", type=int, default=0)
    ap.add_argument("--init-rl-raw-groups", type=int, default=0)
    ap.add_argument("--init-rl-raw-trajs", type=int, default=0)
    ap.add_argument("--init-rl-active-groups", type=int, default=0)
    ap.add_argument("--init-rl-active-trajs", type=int, default=0)
    ap.add_argument("--init-rl-fail-groups", type=int, default=0)
    ap.add_argument("--init-rl-succ-groups", type=int, default=0)
    ap.add_argument("--init-rl-raw-env", type=int, default=0)
    ap.add_argument("--init-rl-active-env", type=int, default=0)
    ap.add_argument("--init-rl-disc-env", type=int, default=0)
    ap.add_argument("--init-rl-opt-steps", type=int, default=0)
    ap.add_argument("--init-rl-wall-sec", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.selftest:
        _run_selftest()
        return

    assert args.out_dir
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
        "pipeline": "simplevla_native",
        "reduction": "traj_mean",
        "kl_coef": 0.0,
        "entropy_coeff": 0.0,
        "optimizer_reset": True,
    }, indent=2))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    stream = BalancedPairStream(tasks, train_inits, args.seed)
    for _ in range(args.stream_skip):
        stream.next_pair()
    if args.stream_skip > 0:
        print(f"[RESUME] skipped {args.stream_skip} stream pairs; cursor={stream.cursor}", flush=True)

    lora_init_val = args.lora_init if (args.lora_init and args.lora_init.strip()) else None
    student = eng.AlignedOFTWrapper(
        args.student_dir, pipeline="simplevla_native", is_student=True,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_init_path=lora_init_val, lora_fp32=True, grad_ckpt=True, allow_offload=False,
    )
    if lora_init_val is None:
        max_b = max((float(p.detach().abs().max().item()) for n, p in student.model.named_parameters() if "lora_B" in n), default=0.0)
        print(f"[FRESH_SFT_INIT] lora_init=None, max|lora_B|={max_b:.6f}", flush=True)
        assert max_b == 0.0, f"Expected fresh LoRA B==0 for exact SFT R0 parity, got {max_b}"
    student.to_gpu()
    optimizer = torch.optim.AdamW(
        [p for p in student.model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.wd,
    )
    if args.load_optimizer:
        opt_sd = torch.load(args.load_optimizer, map_location="cpu")
        optimizer.load_state_dict(opt_sd)
        steps_set = sorted({float(v["step"].item()) if torch.is_tensor(v["step"]) else float(v["step"])
                            for v in optimizer.state.values() if "step" in v})
        print(f"[RESUME] loaded optimizer {args.load_optimizer}: n_states={len(optimizer.state)}, steps={steps_set}", flush=True)

    eval_temps = [float(x.strip()) for x in args.eval_temps.split(",") if x.strip()]
    eval_max_steps = int(eng.PIPELINE_PRESETS["simplevla_native"]["max_steps"])
    milestone_rounds = set(eng.parse_int_list(args.save_milestone_rounds)) if args.save_milestone_rounds else set()
    raw_milestones = sorted(eng.parse_int_list(args.raw_traj_milestones)) if args.raw_traj_milestones else []
    raw_ms_done: dict[str, dict] = {}

    metrics_path = out_dir / "metrics.jsonl"
    eval_csv = out_dir / "eval.csv"
    eval_ep_log = out_dir / "eval_episodes.jsonl"
    with eval_csv.open("w", newline="") as f:
        csv.writer(f).writerow([
            "round", "temp", "ok", "n", "sr",
            "rl_raw_trajs", "rl_active_trajs", "rl_raw_env_steps", "rl_discarded_env_steps",
            "e2e_raw_trajs", "e2e_raw_env_steps", "rl_opt_steps", "rl_wall_sec", "e2e_wall_sec", "eval_wall_sec",
        ])

    cum_raw_groups = args.init_rl_raw_groups
    cum_raw_trajs = args.init_rl_raw_trajs
    cum_raw_env = args.init_rl_raw_env
    cum_active_groups = args.init_rl_active_groups
    cum_active_trajs = args.init_rl_active_trajs
    cum_active_env = args.init_rl_active_env
    cum_discarded_env = args.init_rl_disc_env
    cum_fail_groups = args.init_rl_fail_groups
    cum_succ_groups = args.init_rl_succ_groups
    cum_opt_steps = args.init_rl_opt_steps
    cum_rl_wall = args.init_rl_wall_sec
    consec_zero_roll = 0

    def _run_eval(r: int):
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
                    cum_raw_trajs, cum_active_trajs, cum_raw_env, cum_discarded_env,
                    args.init_opd_trajs + cum_raw_trajs, args.init_opd_env_steps + cum_raw_env,
                    cum_opt_steps, f"{cum_rl_wall:.1f}", f"{args.init_opd_wall_sec + cum_rl_wall:.1f}",
                    f"{ev['wall_sec']:.1f}",
                ])
            with eval_ep_log.open("a") as ef:
                for tid_e, tinfo in ev["per_task"].items():
                    for iid_e, ok_e in tinfo["per_init"].items():
                        ef.write(json.dumps({
                            "task_id": int(tid_e), "train_seed": int(args.seed), "round": int(r),
                            "split": "val", "init_id": int(iid_e),
                            "eval_seed": 0,
                            "temperature": float(et), "mode": "grpo_v1",
                            "success": int(ok_e), "steps": int(tinfo["per_init_steps"][iid_e]),
                        }) + "\n")
            pt_s = " ".join(f"T{t}:{ev['per_task'][t]['ok']}/{ev['per_task'][t]['n']}" for t in tasks)
            print(f"  ==> [GRPO R{r:02d} VAL T={et}] SR={ev['ok']}/{ev['n']} ({100*ev['sr']:.1f}%) [{pt_s}] ({ev['wall_sec']:.1f}s)", flush=True)

    if args.eval_smoke:
        ev = eng.eval_student(
            student, [tasks[0]], [eval_inits[0]], temp=0.0, opd_temp=args.opd_temp,
            eval_batch_size=1, seed=0, fixed_sub_batch=0, max_steps=16,
        )
        print("EVAL_SMOKE_OK:", json.dumps({"ok": ev["ok"], "n": ev["n"], "wall_sec": round(ev["wall_sec"], 1)}), flush=True)
        return

    if args.eval_only:
        _run_eval(args.eval_tag)
        print("EVAL_ONLY_DONE", flush=True)
        return

    if not args.skip_r0_eval:
        _run_eval(0)

    for r in range(args.start_round, args.rounds + 1):
        t_r0 = time.monotonic()
        student.model.eval()
        t_roll0 = time.monotonic()

        active_samples: list[dict] = []
        r_raw_groups = r_fail = r_mix = r_succ = 0
        r_raw_trajs = r_active_trajs = r_raw_env = r_active_env = r_raw_succ = 0
        r_raw_ents: list[float] = []
        per_task_raw = {str(t): 0 for t in tasks}
        per_task_mix = {str(t): 0 for t in tasks}
        per_task_fail = {str(t): 0 for t in tasks}
        per_task_succ = {str(t): 0 for t in tasks}
        group_log = []

        cap_hit = False
        while r_mix < args.target_mixed_groups:
            if args.max_cum_raw_trajs > 0 and (cum_raw_trajs + r_raw_trajs) >= args.max_cum_raw_trajs:
                cap_hit = True
                break
            if r_raw_groups >= args.max_raw_groups_per_round:
                ck = out_dir / f"ckpt_cap_r{r:02d}"
                student.model.save_pretrained(ck)
                torch.save(optimizer.state_dict(), ck / "optimizer.pt")
                (out_dir / "stopped_backfill_cap.json").write_text(json.dumps({
                    "round": r, "raw_groups": r_raw_groups, "mixed_groups": r_mix,
                    "fail_groups": r_fail, "succ_groups": r_succ,
                    "per_task_raw": per_task_raw, "per_task_mix": per_task_mix,
                    "per_task_fail": per_task_fail, "per_task_succ": per_task_succ,
                    "cum_raw_trajs": cum_raw_trajs + r_raw_trajs,
                    "cum_active_groups": cum_active_groups + r_mix,
                    "cum_active_trajs": cum_active_trajs + r_active_trajs,
                }, indent=2))
                print(f"[BACKFILL_CAP] R{r:02d} hit cap {args.max_raw_groups_per_round} with only {r_mix}/{args.target_mixed_groups} mixed groups", flush=True)
                _run_eval(r)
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
            r_raw_ents.extend([float(tr.student_ent.mean()) for tr in g_trajs])

            cls, g_samples, g_info = build_group_samples(g_trajs, group_id=r_raw_groups - 1, ddof=args.ddof)
            group_log.append(g_info)
            if cls == "all_fail":
                r_fail += 1
                per_task_fail[str(tid)] += 1
            elif cls == "all_succ":
                r_succ += 1
                per_task_succ[str(tid)] += 1
            else:
                r_mix += 1
                per_task_mix[str(tid)] += 1
                r_active_trajs += len(g_trajs)
                r_active_env += int(sum(tr.env_steps for tr in g_trajs))
                active_samples.extend(g_samples)

            # Record raw-traj milestones at the exact group crossing threshold
            cur_raw_tr = cum_raw_trajs + r_raw_trajs
            for ms in raw_milestones:
                key = f"raw{ms:04d}"
                if key not in raw_ms_done and cur_raw_tr >= ms:
                    ck = out_dir / f"ckpt_{key}"
                    student.model.save_pretrained(ck)
                    raw_ms_done[key] = {
                        "round": r, "in_round_raw_groups": r_raw_groups,
                        "in_round_mixed_groups": r_mix,
                        "cum_raw_trajs": cur_raw_tr,
                        "cum_active_trajs": cum_active_trajs + r_active_trajs,
                        "cum_raw_env_steps": cum_raw_env + r_raw_env,
                        "e2e_raw_trajs": args.init_opd_trajs + cur_raw_tr,
                        "e2e_raw_env_steps": args.init_opd_env_steps + cum_raw_env + r_raw_env,
                        "cum_rl_wall_sec": round(cum_rl_wall + (time.monotonic() - t_r0), 1),
                    }
                    (out_dir / "raw_milestones.json").write_text(json.dumps(raw_ms_done, indent=2))
                    print(f"  [RAW_MILESTONE] saved {ck} (cum_raw_trajs={cur_raw_tr}, r={r}, r_mix={r_mix})", flush=True)

        if cap_hit:
            cum_raw_groups += r_raw_groups
            cum_raw_trajs += r_raw_trajs
            cum_raw_env += r_raw_env
            cum_fail_groups += r_fail
            cum_succ_groups += r_succ
            cum_discarded_env += (r_raw_env - r_active_env)
            cum_rl_wall += (time.monotonic() - t_r0)
            # Note: if partial round collected mixed groups, record them transparently before exiting (no partial update)
            ck = out_dir / f"ckpt_cap_raw{args.max_cum_raw_trajs}"
            student.model.save_pretrained(ck)
            torch.save(optimizer.state_dict(), ck / "optimizer.pt")
            cap_info = {
                "reason": "max_cum_raw_trajs",
                "cap": args.max_cum_raw_trajs,
                "stopped_in_round": r,
                "completed_rounds": r - 1,
                "partial_round_raw_groups": r_raw_groups,
                "partial_round_mixed_groups_unused": r_mix,
                "partial_round_fail_groups": r_fail,
                "partial_round_succ_groups": r_succ,
                "partial_per_task_raw": per_task_raw,
                "partial_per_task_mix": per_task_mix,
                "partial_per_task_fail": per_task_fail,
                "partial_per_task_succ": per_task_succ,
                "cum_raw_groups": cum_raw_groups,
                "cum_raw_trajs": cum_raw_trajs,
                "cum_active_groups_trained": cum_active_groups,
                "cum_active_trajs_trained": cum_active_trajs,
                "cum_fail_groups": cum_fail_groups,
                "cum_succ_groups": cum_succ_groups,
                "cum_raw_env_steps": cum_raw_env,
                "cum_active_env_steps_trained": cum_active_env,
                "cum_discarded_env_steps": cum_discarded_env,
                "cum_opt_steps": cum_opt_steps,
                "cum_rl_wall_sec": round(cum_rl_wall, 1),
            }
            (out_dir / "stopped_raw_traj_cap.json").write_text(json.dumps(cap_info, indent=2) + "\n")
            print(f"[RAW_TRAJ_CAP] R{r:02d} reached cum_raw_trajs={cum_raw_trajs} >= {args.max_cum_raw_trajs}; saved {ck} and evaluating!", flush=True)
            _run_eval(r)
            (out_dir / "done_budget.json").write_text(json.dumps(cap_info, indent=2) + "\n")
            sys.exit(0)

        rollout_sec = time.monotonic() - t_roll0
        r_disc_env = r_raw_env - r_active_env
        wt_audit = verify_traj_mean_weights(active_samples)
        prompt_cache = {inst: student.encode_prompt_cpu(inst) for inst in {s["instruction"] for s in active_samples}}

        ustats = grpo_update_round(
            torch, student, optimizer, active_samples, prompt_cache,
            opd_temp=args.opd_temp, ppo_epochs=args.ppo_epochs,
            opt_steps_per_epoch=args.opt_steps_per_epoch, micro_bs=args.micro_batch_size,
            clip_low=args.clip_low, clip_high=args.clip_high, grad_clip=args.grad_clip,
            rng=rng, recompute_old_lp=args.recompute_old_lp,
        )

        cum_raw_groups += r_raw_groups
        cum_raw_trajs += r_raw_trajs
        cum_raw_env += r_raw_env
        cum_active_groups += r_mix
        cum_active_trajs += r_active_trajs
        cum_active_env += r_active_env
        cum_discarded_env += r_disc_env
        cum_fail_groups += r_fail
        cum_succ_groups += r_succ
        cum_opt_steps += ustats["opt_steps"]
        consec_zero_roll = (consec_zero_roll + 1) if r_raw_succ == 0 else 0

        round_wall = time.monotonic() - t_r0
        cum_rl_wall += round_wall
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        free_disk_gb = round(shutil.disk_usage(out_dir).free / (1024 ** 3), 2)
        bf_mult = round(r_raw_groups / max(r_mix, 1), 3)
        raw_sr = round(100.0 * r_raw_succ / max(r_raw_trajs, 1), 2)
        raw_ent = round(float(np.mean(r_raw_ents)), 4) if r_raw_ents else 0.0

        rec = {
            "round": r, "seed": args.seed, "lr": args.lr,
            "raw_groups": r_raw_groups, "raw_trajs": r_raw_trajs, "raw_sr_pct": raw_sr,
            "active_groups": r_mix, "active_trajs": r_active_trajs,
            "n_all_fail": r_fail, "n_mixed": r_mix, "n_all_succ": r_succ,
            "all_fail_pct": round(100.0 * r_fail / max(r_raw_groups, 1), 2),
            "mixed_pct": round(100.0 * r_mix / max(r_raw_groups, 1), 2),
            "all_succ_pct": round(100.0 * r_succ / max(r_raw_groups, 1), 2),
            "backfill_mult": bf_mult,
            "raw_env_steps": r_raw_env, "active_env_steps": r_active_env, "discarded_env_steps": r_disc_env,
            "raw_student_ent_mean": raw_ent,
            "per_task_raw_groups": per_task_raw, "per_task_mixed_groups": per_task_mix,
            "per_task_fail_groups": per_task_fail, "per_task_succ_groups": per_task_succ,
            "weight_audit": wt_audit,
            "rollout_sec": round(rollout_sec, 1), "round_wall_sec": round(round_wall, 1),
            "peak_vram_gb": peak_vram_gb, "free_disk_gb": free_disk_gb,
            "cum_raw_groups": cum_raw_groups, "cum_raw_trajs": cum_raw_trajs,
            "cum_active_groups": cum_active_groups, "cum_active_trajs": cum_active_trajs,
            "cum_fail_groups": cum_fail_groups, "cum_succ_groups": cum_succ_groups,
            "cum_raw_env_steps": cum_raw_env, "cum_active_env_steps": cum_active_env,
            "cum_discarded_env_steps": cum_discarded_env, "cum_opt_steps": cum_opt_steps,
            "cum_rl_wall_sec": round(cum_rl_wall, 1),
            "e2e_raw_trajs": args.init_opd_trajs + cum_raw_trajs,
            "e2e_raw_env_steps": args.init_opd_env_steps + cum_raw_env,
            "e2e_wall_sec": round(args.init_opd_wall_sec + cum_rl_wall, 1),
            "group_log": group_log,
            **ustats,
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        print(
            f"[GRPO R{r:02d}/{args.rounds}] sr={raw_sr:.1f}% grp={r_fail}/{r_mix}/{r_succ}(raw={r_raw_groups},bf={bf_mult:.2f}x) "
            f"env={r_raw_env}(disc={r_disc_env}) st0={ustats['st0_ratio_max_err']:.6f} "
            f"kl={ustats['post_kl_k3']:.5f} clip={100*ustats['post_clip_frac']:.2f}% "
            f"r=[{ustats['ratio_p05']:.3f},{ustats['ratio_p50']:.3f},{ustats['ratio_p95']:.3f},max={ustats['ratio_max']:.2f}] "
            f"gn={ustats['grad_norm_mean']:.3f}/{ustats['grad_norm_max']:.3f} ent={ustats['post_ent_mean']:.3f} "
            f"vram={peak_vram_gb:.1f}G disk={free_disk_gb:.0f}G wall={round_wall:.1f}s (e2e_tr={args.init_opd_trajs+cum_raw_trajs})",
            flush=True,
        )

        # Save raw-trajectory milestone checkpoints (first round reaching >= milestone)
        for ms in raw_milestones:
            key = f"raw{ms:04d}"
            if key not in raw_ms_done and cum_raw_trajs >= ms:
                ck = out_dir / f"ckpt_{key}"
                student.model.save_pretrained(ck)
                raw_ms_done[key] = {
                    "round": r, "cum_raw_trajs": cum_raw_trajs, "cum_active_trajs": cum_active_trajs,
                    "cum_raw_env_steps": cum_raw_env, "e2e_raw_trajs": args.init_opd_trajs + cum_raw_trajs,
                    "e2e_raw_env_steps": args.init_opd_env_steps + cum_raw_env,
                    "cum_rl_wall_sec": round(cum_rl_wall, 1),
                }
                (out_dir / "raw_milestones.json").write_text(json.dumps(raw_ms_done, indent=2))
                print(f"  [RAW_MILESTONE] saved {ck} (cum_raw_trajs={cum_raw_trajs})", flush=True)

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
        "cum_fail_groups": cum_fail_groups, "cum_succ_groups": cum_succ_groups,
        "cum_raw_env_steps": cum_raw_env, "cum_active_env_steps": cum_active_env,
        "cum_discarded_env_steps": cum_discarded_env, "cum_opt_steps": cum_opt_steps,
        "cum_rl_wall_sec": round(cum_rl_wall, 1),
        "e2e_raw_trajs": args.init_opd_trajs + cum_raw_trajs,
        "e2e_raw_env_steps": args.init_opd_env_steps + cum_raw_env,
        "e2e_wall_sec": round(args.init_opd_wall_sec + cum_rl_wall, 1),
    }, indent=2) + "\n")
    print(f"DONE_GRPO_V1 seed={args.seed} cum_raw_trajs={cum_raw_trajs} cum_active_trajs={cum_active_trajs}", flush=True)


if __name__ == "__main__":
    main()
