#!/usr/bin/env python3
"""Standalone gradient mechanism diagnostic for Entropy-Gated VLA On-Policy Distillation.

Measures, on a shared fixed state bank split into disjoint (fit_states, heldout_states):
  - Low-entropy (H_T < thresh) vs high-entropy (H_T >= thresh) Exact 256-bin RKL gradients g_L, g_H
  - Norms ||g_L||, ||g_H||, ratio, actual token-weighted shares in g_tot = w_L g_L + w_H g_H
  - Global gradient cosine cos(g_L, g_H), cos(g_L, g_tot), cos(g_H, g_tot)
  - Per-layer / per-module gradient cosines (q/k/v/o, gate/up/down, early/mid/late LLM, lm_head, other)
  - Multi-minibatch conflict fraction P(cos < 0) across K disjoint stratified batches
  - AdamW-preconditioned update direction cosine (when --optimizer-pt is provided)
  - Virtual 1-step cross-loss impact on DISJOINT heldout_states (with exact parameter restore)

Does NOT assume high-entropy states interfere negatively; reports objective metrics only.
Includes --selftest to run a pure-CPU unit test with zero GPU usage.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np


def _cosine_vec(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> Optional[float]:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return None
    return float(np.dot(a, b) / (na * nb))


def _module_bucket(name: str) -> str:
    low = name.lower()
    if "lm_head" in low:
        return "lm_head"
    if "projector" in low:
        return "projector"
    for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        if k in low:
            return k
    return "other"


def _depth_bucket(name: str) -> str:
    low = name.lower()
    if "lm_head" in low:
        return "lm_head"
    m = re.search(r"layers\.(\d+)\.", low)
    if m:
        idx = int(m.group(1))
        if idx <= 10:
            return "llm_early_0_10"
        if idx <= 21:
            return "llm_mid_11_21"
        return "llm_late_22_31"
    return "non_llm"


def _flatten_grads(named_params: list[tuple[str, object]], torch) -> dict[str, np.ndarray]:
    out = {}
    for name, p in named_params:
        if p.grad is None:
            out[name] = np.zeros(p.numel(), dtype=np.float32)
        else:
            out[name] = p.grad.detach().float().cpu().reshape(-1).numpy().copy()
    return out


def _concat_dict(gdict: dict[str, np.ndarray], keys: list[str]) -> np.ndarray:
    if not keys:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([gdict[k] for k in keys], axis=0)


def _group_cosines(gL: dict[str, np.ndarray], gH: dict[str, np.ndarray], keys: list[str], fn) -> dict:
    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault(fn(k), []).append(k)
    res = {}
    for gk, gkeys in sorted(groups.items()):
        vL = _concat_dict(gL, gkeys)
        vH = _concat_dict(gH, gkeys)
        res[gk] = {
            "n_tensors": len(gkeys),
            "norm_L": round(float(np.linalg.norm(vL)), 6),
            "norm_H": round(float(np.linalg.norm(vH)), 6),
            "cos": _round_opt(_cosine_vec(vL, vH), 6),
        }
    return res


def _round_opt(x: Optional[float], nd: int = 6) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _adamw_virtual_dir(
    gdict: dict[str, np.ndarray],
    keys: list[str],
    opt_state_by_name: dict[str, dict],
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Compute one-step AdamW preconditioned direction u = m_hat / (sqrt(v_hat) + eps)."""
    out = {}
    for k in keys:
        g = gdict[k].astype(np.float64)
        st = opt_state_by_name.get(k, None)
        if st is None:
            m_prev = np.zeros_like(g)
            v_prev = np.zeros_like(g)
            step = 1.0
        else:
            m_prev = st["exp_avg"].astype(np.float64)
            v_prev = st["exp_avg_sq"].astype(np.float64)
            step = float(st["step"]) + 1.0
        m = beta1 * m_prev + (1.0 - beta1) * g
        v = beta2 * v_prev + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v / (1.0 - beta2 ** step)
        out[k] = (m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)
    return out


def _apply_step_and_eval(
    torch,
    named_params: list[tuple[str, object]],
    orig_params: dict[str, np.ndarray],
    direction: dict[str, np.ndarray],
    lr: float,
    wd: float,
    eval_fn,
) -> dict:
    with torch.no_grad():
        for name, p in named_params:
            d = torch.as_tensor(direction[name].reshape(p.shape), device=p.device, dtype=p.dtype)
            orig = torch.as_tensor(orig_params[name].reshape(p.shape), device=p.device, dtype=p.dtype)
            if wd > 0.0:
                p.copy_(orig * (1.0 - lr * wd) - lr * d)
            else:
                p.copy_(orig - lr * d)
    res = eval_fn()
    with torch.no_grad():
        for name, p in named_params:
            orig = torch.as_tensor(orig_params[name].reshape(p.shape), device=p.device, dtype=p.dtype)
            p.copy_(orig)
    return res


def _clip_dict(gdict: dict[str, np.ndarray], keys: list[str], max_norm: float) -> dict[str, np.ndarray]:
    if max_norm <= 0.0:
        return gdict
    tot = math.sqrt(sum(float(np.dot(gdict[k], gdict[k])) for k in keys))
    if tot <= max_norm or tot < 1e-12:
        return gdict
    scale = max_norm / tot
    return {k: gdict[k] * scale for k in keys}


def _stratified_split(states: list[dict], thresh: float, seed: int = 42, heldout_frac: float = 0.5):
    """Split states into disjoint fit & heldout, stratified by (task_id, is_high_ent)."""
    rng = np.random.default_rng(seed)
    buckets: dict[tuple[int, bool], list[int]] = {}
    for i, s in enumerate(states):
        buckets.setdefault((int(s["task_id"]), bool(s["t_ent"] >= thresh)), []).append(i)
    fit_idx, hold_idx = [], []
    for _, idxs in sorted(buckets.items()):
        perm = rng.permutation(idxs)
        n_hold = max(1, int(round(len(perm) * heldout_frac))) if len(perm) >= 2 else 0
        hold_idx.extend([int(x) for x in perm[:n_hold]])
        fit_idx.extend([int(x) for x in perm[n_hold:]])
    return sorted(fit_idx), sorted(hold_idx)


def _make_subbatches(indices: list[int], n_batches: int, seed: int = 0) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(indices)
    splits = np.array_split(perm, max(1, n_batches))
    return [[int(x) for x in sp] for sp in splits if len(sp) > 0]


def _analyze_core(
    torch,
    named_params: list[tuple[str, object]],
    states: list[dict],
    grad_fn,
    loss_eval_fn,
    thresh: float,
    opt_state_by_name: Optional[dict[str, dict]],
    n_subbatches: int,
    lr: float,
    wd: float,
    grad_clip: float,
    split_seed: int,
) -> dict:
    keys = [n for n, _ in named_params]
    fit_idx, hold_idx = _stratified_split(states, thresh=thresh, seed=split_seed, heldout_frac=0.5)
    fit_L = [i for i in fit_idx if states[i]["t_ent"] < thresh]
    fit_H = [i for i in fit_idx if states[i]["t_ent"] >= thresh]
    hold_L = [i for i in hold_idx if states[i]["t_ent"] < thresh]
    hold_H = [i for i in hold_idx if states[i]["t_ent"] >= thresh]
    assert fit_L and fit_H and hold_L and hold_H, (
        f"Empty split: fit_L={len(fit_L)} fit_H={len(fit_H)} hold_L={len(hold_L)} hold_H={len(hold_H)}"
    )

    gL, toks_L, loss_L = grad_fn(fit_L)
    gH, toks_H, loss_H = grad_fn(fit_H)
    tot_toks = toks_L + toks_H
    wL = toks_L / max(tot_toks, 1.0)
    wH = toks_H / max(tot_toks, 1.0)
    gTot = {k: (wL * gL[k] + wH * gH[k]).astype(np.float32) for k in keys}

    vL = _concat_dict(gL, keys)
    vH = _concat_dict(gH, keys)
    vT = _concat_dict(gTot, keys)
    nL, nH, nT = float(np.linalg.norm(vL)), float(np.linalg.norm(vH)), float(np.linalg.norm(vT))
    wnL, wnH = wL * nL, wH * nH

    # Multi-minibatch conflict fraction P(cos < 0)
    sb_L = _make_subbatches(fit_L, n_subbatches, seed=split_seed + 1)
    sb_H = _make_subbatches(fit_H, n_subbatches, seed=split_seed + 2)
    n_pairs = min(len(sb_L), len(sb_H))
    mb_cos = []
    for b in range(n_pairs):
        gbL, _, _ = grad_fn(sb_L[b])
        gbH, _, _ = grad_fn(sb_H[b])
        c = _cosine_vec(_concat_dict(gbL, keys), _concat_dict(gbH, keys))
        if c is not None:
            mb_cos.append(c)
    conflict_frac = float(np.mean([c < 0.0 for c in mb_cos])) if mb_cos else None

    # AdamW preconditioned direction (using saved optimizer.pt if available)
    adam_info = {"has_optimizer_state": bool(opt_state_by_name)}
    orig_params = {n: p.detach().float().cpu().reshape(-1).numpy().copy() for n, p in named_params}
    uL = uH = uT = None
    if opt_state_by_name:
        uL = _adamw_virtual_dir(_clip_dict(gL, keys, grad_clip), keys, opt_state_by_name)
        uH = _adamw_virtual_dir(_clip_dict(gH, keys, grad_clip), keys, opt_state_by_name)
        uT = _adamw_virtual_dir(_clip_dict(gTot, keys, grad_clip), keys, opt_state_by_name)
        vuL, vuH, vuT = _concat_dict(uL, keys), _concat_dict(uH, keys), _concat_dict(uT, keys)
        adam_info.update({
            "norm_uL": round(float(np.linalg.norm(vuL)), 6),
            "norm_uH": round(float(np.linalg.norm(vuH)), 6),
            "norm_uTot": round(float(np.linalg.norm(vuT)), 6),
            "ratio_uH_over_uL": _round_opt(float(np.linalg.norm(vuH)) / max(float(np.linalg.norm(vuL)), 1e-12), 4),
            "cos_uL_uH": _round_opt(_cosine_vec(vuL, vuH), 6),
            "cos_uL_uTot": _round_opt(_cosine_vec(vuL, vuT), 6),
            "cos_uH_uTot": _round_opt(_cosine_vec(vuH, vuT), 6),
        })

    # Virtual 1-step cross-loss impact on DISJOINT heldout_states
    def _eval_hold():
        lL, _ = loss_eval_fn(hold_L)
        lH, _ = loss_eval_fn(hold_H)
        tL = sum(float(states[i]["n_valid_toks"]) for i in hold_L)
        tH = sum(float(states[i]["n_valid_toks"]) for i in hold_H)
        lAll = (lL * tL + lH * tH) / max(tL + tH, 1.0)
        return {"L": float(lL), "H": float(lH), "All": float(lAll)}

    base_hold = _eval_hold()
    virtual_steps = {}
    # Always report clipped raw-grad virtual step (SGD)
    for label, d_raw, step_lr in [
        ("sgd_clip_L_only", _clip_dict(gL, keys, grad_clip), lr),
        ("sgd_clip_H_only", _clip_dict(gH, keys, grad_clip), lr),
        ("sgd_clip_All", _clip_dict(gTot, keys, grad_clip), lr),
    ]:
        after = _apply_step_and_eval(torch, named_params, orig_params, d_raw, step_lr, 0.0, _eval_hold)
        virtual_steps[label] = {
            "lr": step_lr,
            "dL": round(after["L"] - base_hold["L"], 6),
            "dH": round(after["H"] - base_hold["H"], 6),
            "dAll": round(after["All"] - base_hold["All"], 6),
            "dL_pct": _round_opt(100.0 * (after["L"] - base_hold["L"]) / max(base_hold["L"], 1e-12), 4),
            "dH_pct": _round_opt(100.0 * (after["H"] - base_hold["H"]) / max(base_hold["H"], 1e-12), 4),
        }
    if uL is not None:
        for label, d_adam in [
            ("adamw_L_only", uL),
            ("adamw_H_only", uH),
            ("adamw_All", uT),
        ]:
            after = _apply_step_and_eval(torch, named_params, orig_params, d_adam, lr, wd, _eval_hold)
            virtual_steps[label] = {
                "lr": lr,
                "wd": wd,
                "dL": round(after["L"] - base_hold["L"], 6),
                "dH": round(after["H"] - base_hold["H"], 6),
                "dAll": round(after["All"] - base_hold["All"], 6),
                "dL_pct": _round_opt(100.0 * (after["L"] - base_hold["L"]) / max(base_hold["L"], 1e-12), 4),
                "dH_pct": _round_opt(100.0 * (after["H"] - base_hold["H"]) / max(base_hold["H"], 1e-12), 4),
            }

    # Verify exact parameter restoration
    max_restore_err = max(
        float(np.max(np.abs(p.detach().float().cpu().reshape(-1).numpy() - orig_params[n])))
        for n, p in named_params
    )

    return {
        "counts": {
            "n_fit_L": len(fit_L), "n_fit_H": len(fit_H),
            "n_hold_L": len(hold_L), "n_hold_H": len(hold_H),
            "toks_fit_L": int(toks_L), "toks_fit_H": int(toks_H),
            "w_L": round(wL, 4), "w_H": round(wH, 4),
        },
        "fit_loss": {"L": round(loss_L, 6), "H": round(loss_H, 6)},
        "heldout_base_loss": {k: round(v, 6) for k, v in base_hold.items()},
        "raw_grad": {
            "norm_L": round(nL, 6),
            "norm_H": round(nH, 6),
            "norm_Tot": round(nT, 6),
            "ratio_H_over_L": _round_opt(nH / max(nL, 1e-12), 4),
            "weighted_norm_L": round(wnL, 6),
            "weighted_norm_H": round(wnH, 6),
            "ratio_weighted_H_over_L": _round_opt(wnH / max(wnL, 1e-12), 4),
            "cos_L_H": _round_opt(_cosine_vec(vL, vH), 6),
            "cos_L_Tot": _round_opt(_cosine_vec(vL, vT), 6),
            "cos_H_Tot": _round_opt(_cosine_vec(vH, vT), 6),
        },
        "subbatch_conflict": {
            "n_pairs": len(mb_cos),
            "conflict_frac_neg": _round_opt(conflict_frac, 4),
            "cos_mean": _round_opt(float(np.mean(mb_cos)) if mb_cos else None, 6),
            "cos_std": _round_opt(float(np.std(mb_cos)) if mb_cos else None, 6),
            "cos_min": _round_opt(float(np.min(mb_cos)) if mb_cos else None, 6),
            "cos_max": _round_opt(float(np.max(mb_cos)) if mb_cos else None, 6),
            "cos_values": [round(float(x), 5) for x in mb_cos],
        },
        "by_module_type": _group_cosines(gL, gH, keys, _module_bucket),
        "by_depth_bucket": _group_cosines(gL, gH, keys, _depth_bucket),
        "adamw_preconditioned": adam_info,
        "virtual_1step_heldout": virtual_steps,
        "max_param_restore_err": max_restore_err,
    }


def _load_opt_state_by_name(torch, named_params: list[tuple[str, object]], optimizer_pt: str) -> dict[str, dict]:
    sd = torch.load(optimizer_pt, map_location="cpu", weights_only=False)
    param_ids = sd["param_groups"][0]["params"]
    if len(param_ids) != len(named_params):
        raise ValueError(f"Optimizer param count {len(param_ids)} != LoRA param count {len(named_params)}")
    out = {}
    for pid, (name, _) in zip(param_ids, named_params):
        st = sd["state"].get(pid, None)
        if st is None:
            continue
        out[name] = {
            "step": float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"]),
            "exp_avg": st["exp_avg"].detach().float().cpu().reshape(-1).numpy().copy(),
            "exp_avg_sq": st["exp_avg_sq"].detach().float().cpu().reshape(-1).numpy().copy(),
        }
    return out


def _run_selftest() -> None:
    import torch

    torch.manual_seed(0)
    d_in, d_out = 32, 16
    layer = torch.nn.Linear(d_in, d_out, bias=False)
    named = [("model.layers.2.self_attn.q_proj.lora_A.default.weight", layer.weight)]
    # Synthetic states: matched x pairs where L targets +w0 and H targets -w0 (designed conflict!)
    w0 = torch.randn(d_out, d_in)
    states = []
    for i in range(20):
        x = torch.randn(d_in)
        states.append({"task_id": i % 5, "t_ent": 0.2, "n_valid_toks": 56.0, "x": x, "y": w0 @ x})
        states.append({"task_id": i % 5, "t_ent": 4.5, "n_valid_toks": 56.0, "x": x, "y": -w0 @ x})

    def _loss(idxs):
        tot = 0.0
        for i in idxs:
            pred = layer(states[i]["x"])
            tot = tot + ((pred - states[i]["y"]) ** 2).mean()
        return tot / len(idxs), 56.0 * len(idxs)

    def _grad(idxs):
        layer.zero_grad(set_to_none=True)
        lv, nt = _loss(idxs)
        lv.backward()
        return _flatten_grads(named, torch), nt, float(lv.item())

    def _eval(idxs):
        with torch.no_grad():
            lv, nt = _loss(idxs)
        return float(lv.item()), nt

    opt_state = {
        named[0][0]: {
            "step": 40.0,
            "exp_avg": np.zeros(d_in * d_out, dtype=np.float32),
            "exp_avg_sq": np.ones(d_in * d_out, dtype=np.float32) * 0.01,
        }
    }
    res = _analyze_core(
        torch, named, states, _grad, _eval, thresh=2.0, opt_state_by_name=opt_state,
        n_subbatches=4, lr=1e-3, wd=0.01, grad_clip=1.0, split_seed=42,
    )
    assert res["max_param_restore_err"] == 0.0, res["max_param_restore_err"]
    assert res["raw_grad"]["cos_L_H"] < -0.5, res["raw_grad"]
    assert res["virtual_1step_heldout"]["adamw_H_only"]["dL"] > 0.0, res["virtual_1step_heldout"]
    assert res["virtual_1step_heldout"]["adamw_L_only"]["dL"] < 0.0, res["virtual_1step_heldout"]
    print("SELFTEST PASSED:")
    print(json.dumps({
        "cos_L_H": res["raw_grad"]["cos_L_H"],
        "conflict_frac_neg": res["subbatch_conflict"]["conflict_frac_neg"],
        "cos_uL_uH": res["adamw_preconditioned"]["cos_uL_uH"],
        "adamw_H_only_dL": res["virtual_1step_heldout"]["adamw_H_only"]["dL"],
        "max_param_restore_err": res["max_param_restore_err"],
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="Run CPU unit test without loading VLA models")
    ap.add_argument("--engine-dir", default="v2")
    ap.add_argument("--student-dir", default="v2/ext/models/Openvla-oft-SFT-libero10-traj1")
    ap.add_argument("--teacher-dir", default="v2/ext/models/openvla-oft-libero10-traj1-rl")
    ap.add_argument("--bank-pt", required=False, help="Path to cached state bank .pt (created if missing)")
    ap.add_argument("--build-bank-only", action="store_true")
    ap.add_argument("--lora-dir", default=None, help="Checkpoint LoRA dir (omit for R0)")
    ap.add_argument("--optimizer-pt", default=None, help="Optional optimizer.pt for AdamW preconditioning")
    ap.add_argument("--tag", default="ckpt")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--bank-inits", default="30,31,32", help="Strictly val/train inits; NEVER test 40..49")
    ap.add_argument("--states-per-traj", type=int, default=8)
    ap.add_argument("--ent-thresh", type=float, default=2.0)
    ap.add_argument("--opd-temp", type=float, default=1.6)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--teacher-batch-size", type=int, default=16)
    ap.add_argument("--n-subbatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.selftest:
        _run_selftest()
        return

    assert args.bank_pt, "--bank-pt is required"
    import sys
    sys.path.insert(0, args.engine_dir)
    import libero10_opd_v3_gate as eng

    torch, *_ = eng._import_runtime()
    tasks = eng.parse_int_list(args.tasks)
    bank_inits = eng.parse_int_list(args.bank_inits)
    eng.guard_no_test_inits(bank_inits, "bank_inits", allow_test=False)

    bank_path = Path(args.bank_pt)
    if not bank_path.exists():
        print(f"[BANK] building shared state bank at {bank_path} ...", flush=True)
        stu0 = eng.AlignedOFTWrapper(
            args.student_dir, pipeline="simplevla_native", is_student=True,
            lora_rank=32, lora_alpha=32, lora_fp32=True, grad_ckpt=False, allow_offload=False,
        )
        tea = eng.AlignedOFTWrapper(
            args.teacher_dir, pipeline="simplevla_native", is_student=False, allow_offload=False,
        )
        stu0.to_gpu()
        d_rng = np.random.default_rng(777)
        raw_states = []
        by_inst: dict[str, list[int]] = {}
        max_steps = int(eng.PIPELINE_PRESETS["simplevla_native"]["max_steps"])
        for tid in tasks:
            for iid in bank_inits:
                trs = eng.rollout_group(
                    stu0, tid, init_id=iid, group_id=0, group_size=1,
                    sample_temp=args.opd_temp, opd_temp=args.opd_temp, rng=d_rng,
                    env_batch_size=1, rollout_sub_batch=1, max_steps=max_steps,
                )
                for tr in trs:
                    idxs = np.linspace(0, len(tr.imgs) - 1, min(args.states_per_traj, len(tr.imgs))).round().astype(int)
                    for k in idxs:
                        si = len(raw_states)
                        raw_states.append({
                            "task_id": int(tid), "init_id": int(iid), "instruction": tr.instruction,
                            "img": tr.imgs[k], "n_valid_toks": float(tr.valid_mask[k].sum()),
                        })
                        by_inst.setdefault(tr.instruction, []).append(si)
        stu0.to_cpu()
        del stu0
        torch.cuda.empty_cache()

        tea.to_gpu()
        for inst, sidxs in by_inst.items():
            p_cpu = tea.encode_prompt_cpu(inst)
            imgs = [raw_states[i]["img"] for i in sidxs]
            dummy_toks = np.full((len(imgs), eng.NUM_CHUNKS, eng.ACTION_DIM), eng.LO, dtype=np.int64)
            _, t_ents, t_all = tea.score_chunks_full(
                imgs, p_cpu, dummy_toks, opd_temp=args.opd_temp,
                batch_size=args.teacher_batch_size, return_logprobs_all=True,
            )
            for k, i in enumerate(sidxs):
                raw_states[i]["t_ent"] = float(t_ents[k])
                raw_states[i]["tea_lp_all"] = t_all[k].astype(np.float16)
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(raw_states, bank_path)
        n_l = sum(s["t_ent"] < args.ent_thresh for s in raw_states)
        print(f"[BANK] saved {len(raw_states)} states (L={n_l}, H={len(raw_states)-n_l}) -> {bank_path}", flush=True)
        if args.build_bank_only:
            return
        del tea
        torch.cuda.empty_cache()

    states = torch.load(bank_path, map_location="cpu", weights_only=False)
    print(f"[DIAG] tag={args.tag} loaded {len(states)} states from {bank_path}", flush=True)

    student = eng.AlignedOFTWrapper(
        args.student_dir, pipeline="simplevla_native", is_student=True,
        lora_rank=32, lora_alpha=32, lora_init_path=args.lora_dir,
        lora_fp32=True, grad_ckpt=True, allow_offload=False,
    )
    student.to_gpu()
    student.model.eval()
    named_params = [(n, p) for n, p in student.model.named_parameters() if p.requires_grad]
    opt_state = _load_opt_state_by_name(torch, named_params, args.optimizer_pt) if args.optimizer_pt else None
    prompt_cache = {inst: student.encode_prompt_cpu(inst) for inst in {s["instruction"] for s in states}}

    def _batch_by_inst(idxs: list[int]):
        by_i: dict[str, list[int]] = {}
        for i in idxs:
            by_i.setdefault(states[i]["instruction"], []).append(i)
        out = []
        for inst, arr in by_i.items():
            for s in range(0, len(arr), args.micro_batch_size):
                out.append((inst, arr[s : s + args.micro_batch_size]))
        return out

    def _compute_loss_or_grad(idxs: list[int], backward: bool):
        if backward:
            for _, p in named_params:
                p.grad = None
        tot_toks = sum(float(states[i]["n_valid_toks"]) for i in idxs)
        tot_loss_val = 0.0
        ctx = torch.enable_grad() if backward else torch.no_grad()
        with ctx:
            for inst, sub in _batch_by_inst(idxs):
                imgs = [states[i]["img"] for i in sub]
                logits = student.forward_chunk_logits(imgs, prompt_cache[inst], fixed_batch_size=args.micro_batch_size)
                lp_all = (logits / args.opd_temp).log_softmax(dim=-1)
                t_lp = torch.as_tensor(
                    np.stack([states[i]["tea_lp_all"].astype(np.float32) for i in sub]),
                    device=student.device, dtype=torch.float32,
                )
                tok_div = (lp_all.exp() * (lp_all - t_lp)).sum(dim=-1)
                # valid tokens = 56 per chunk in bank
                loss_sum = tok_div.sum()
                loss_mb = loss_sum / max(tot_toks, 1.0)
                if backward:
                    loss_mb.backward()
                tot_loss_val += float(loss_mb.detach().item())
        return tot_loss_val, tot_toks

    def _grad(idxs: list[int]):
        lv, nt = _compute_loss_or_grad(idxs, backward=True)
        return _flatten_grads(named_params, torch), nt, lv

    def _eval(idxs: list[int]):
        return _compute_loss_or_grad(idxs, backward=False)

    t0 = time.monotonic()
    report = _analyze_core(
        torch, named_params, states, _grad, _eval,
        thresh=args.ent_thresh, opt_state_by_name=opt_state,
        n_subbatches=args.n_subbatches, lr=args.lr, wd=args.wd,
        grad_clip=args.grad_clip, split_seed=args.split_seed,
    )
    report["tag"] = args.tag
    report["lora_dir"] = args.lora_dir
    report["optimizer_pt"] = args.optimizer_pt
    report["ent_thresh"] = args.ent_thresh
    report["wall_sec"] = round(time.monotonic() - t0, 1)

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2))
        print(f"[DIAG] saved -> {p}", flush=True)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
