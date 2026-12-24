"""Fixed-Gripper Full-State Takeover & Recoverability Probe (Phi(h) Cross-Init AUC Gate) for RePop-OPD.

Uses `libero_state_snapshot.{capture_full_env_state, restore_full_env_state}` (preserving MuJoCo state,
`sim.data.ctrl`, `qacc_warmstart`, `gripper.current_action`, OSC controller state, and step counters)
to collect ~108 stratified states per task on val [30..39] (test [40..49] strictly untouched), measure
ground-truth Teacher recoverability V_T(s) (both remaining horizon `520 - t0` and generous `+300` steps)
and Student continuation V_S(s), and run strict 5-fold Leave-2-Inits-Out GroupKFold CV for Phi(h) AUC.
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import libero10_srpo_opd_v2 as eng  # noqa: E402
from libero_state_snapshot import capture_full_env_state, restore_full_env_state  # noqa: E402

LN256 = math.log(256.0)
STRATA = ["succ_early", "succ_mid", "succ_late", "fail_early", "fail_mid", "fail_late"]


def roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Exact tie-aware average ranks for Mann-Whitney U
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)  # 1-indexed average rank
        ranks[order[i:j]] = avg_r
        i = j
    u = float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def spearman_np(a: np.ndarray, b: np.ndarray) -> float:
    v = eng._spearman_np(a, b)
    return float("nan") if v is None else float(v)


def pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    v = eng._pearson_np(a, b)
    return float("nan") if v is None else float(v)


def fit_ridge_cpu(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    w = np.ones(len(y), dtype=np.float64)
    return eng.DualHeadRidgeRouter._fit_weighted_ridge_head(
        np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), w, float(alpha), device="cpu"
    )


def pred_ridge_cpu(head, X: np.ndarray) -> np.ndarray:
    return eng.DualHeadRidgeRouter._predict_head(head, np.asarray(X, dtype=np.float32))


def collect_full_snapshots(
    student: eng.OpenVLAOFTModelWrapper,
    task_id: int,
    val_inits: list[int],
    trajs_per_init: int = 4,
    temp: float = 1.6,
    seed: int = 909,
    target_total: int = 108,
) -> list[dict]:
    assert all(30 <= i <= 39 for i in val_inits), f"Refusing non-val inits: {val_inits}"
    print(f"[T{task_id}] Rolling out Student R0 ({len(val_inits)} inits x {trajs_per_init}) saving FULL env states ...", flush=True)
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[dict]] = {s: [] for s in STRATA}
    total_succ_trajs = 0
    total_trajs = 0

    for iid in val_inits:
        instruction, envs, obs_list = eng.make_libero10_envs(task_id, [iid] * trajs_per_init)
        p_cpu = student.encode_prompt_cpu(instruction)
        done = [False] * trajs_per_init
        succ = [False] * trajs_per_init
        steps = [0] * trajs_per_init
        snaps = [[] for _ in range(trajs_per_init)]
        try:
            while any(not d for d in done):
                active = [i for i, d in enumerate(done) if not d]
                batch_imgs = [eng.obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                for bi, i in enumerate(active):
                    ca = np.asarray(envs[i].env.robots[0].gripper.current_action)
                    snaps[i].append({
                        "step": steps[i],
                        "full_snap": capture_full_env_state(envs[i], step_count=steps[i]),
                        "img": batch_imgs[bi],
                        "grip_ca_max": float(np.max(np.abs(ca))),
                        "grip_closed": bool(ca.size >= 2 and ca[1] > 0.5),
                    })
                env_acts, _, _, _ = student.sample_chunk_batch(batch_imgs, p_cpu, temp=temp, rng=rng, sub_batch=4)
                for bi, i in enumerate(active):
                    for k in range(eng.NUM_CHUNKS):
                        if done[i] or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
                        obs_list[i], _, env_done, _ = envs[i].step(env_acts[bi, k].tolist())
                        steps[i] += 1
                        if envs[i].check_success():
                            succ[i] = True
                            done[i] = True
                            break
                        elif env_done or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
        finally:
            for env in envs:
                env.close()

        for i in range(trajs_per_init):
            total_trajs += 1
            total_succ_trajs += int(succ[i])
            M = len(snaps[i])
            if M < 6:
                continue
            pref = "succ" if succ[i] else "fail"
            for st_name, fracs in [("early", [0.15, 0.28]), ("mid", [0.45, 0.60]), ("late", [0.75, 0.88])]:
                for fr in fracs:
                    idx = int(round(fr * (M - 1)))
                    sp = snaps[i][idx]
                    by_stratum[f"{pref}_{st_name}"].append({
                        "init_id": int(iid),
                        "traj_local_id": int(i),
                        "instruction": instruction,
                        "stratum": f"{pref}_{st_name}",
                        "stage": st_name,
                        "orig_succ": int(succ[i]),
                        "chunk_idx": int(idx),
                        "traj_chunks": int(M),
                        "rel_pos": float(idx) / float(max(M - 1, 1)),
                        "t0_step": int(sp["step"]),
                        "full_snap": sp["full_snap"],
                        "img": sp["img"],
                        "grip_ca_max": sp["grip_ca_max"],
                        "grip_closed": sp["grip_closed"],
                    })

    print(f"[T{task_id}] Rollout done: {total_succ_trajs}/{total_trajs} ({100*total_succ_trajs/max(total_trajs,1):.1f}%) succ trajs", flush=True)

    # Balanced sampling across strata AND across all 10 init_ids up to target_total (~108 states)
    base_cap = target_total // 6  # 18 per stratum
    quotas = {st: min(len(by_stratum[st]), base_cap) for st in STRATA}
    rem = target_total - sum(quotas.values())
    # Redistribute unused succ quotas evenly across fail_early / fail_mid / fail_late so total stays ~108
    while rem > 0:
        progressed = False
        for st in ("fail_early", "fail_mid", "fail_late", "succ_early", "succ_mid", "succ_late"):
            if quotas[st] < len(by_stratum[st]) and rem > 0:
                quotas[st] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    sel = []
    rng_sel = np.random.default_rng(123 + task_id)
    for st in STRATA:
        pool = by_stratum[st]
        q = quotas[st]
        if q == 0:
            print(f"  stratum {st:10s}: selected  0 / {len(pool)}", flush=True)
            continue
        # Round-robin across init_ids so every layout is well-represented in every stratum
        by_iid: dict[int, list[dict]] = {}
        for item in pool:
            by_iid.setdefault(item["init_id"], []).append(item)
        for v in by_iid.values():
            rng_sel.shuffle(v)
        chosen = []
        iids = sorted(by_iid.keys())
        while len(chosen) < q:
            any_left = False
            for iid in iids:
                if by_iid[iid] and len(chosen) < q:
                    chosen.append(by_iid[iid].pop())
                    any_left = True
            if not any_left:
                break
        print(f"  stratum {st:10s}: selected {len(chosen):2d} / {len(pool):3d} (inits={len(set(x['init_id'] for x in chosen))})", flush=True)
        sel.extend(chosen)
    return sel


def eval_continuation_full(
    model: eng.OpenVLAOFTModelWrapper,
    task_id: int,
    states: list[dict],
    horizon_mode: str,  # 'rem' (520 - t0) or 'fixed300'
    reps: int = 3,
    temp: float = 1.6,
    seed: int = 555,
    batch_size: int = 12,
) -> tuple[np.ndarray, float, float]:
    """Restores exact FULL env state (including gripper.current_action, ctrl, warmstart, OSC) and runs `reps` rollouts."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(task_id)
    bddl = str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)

    rng = np.random.default_rng(seed)
    N = len(states)
    succ_cnt = np.zeros(N, dtype=np.float64)
    max_img_mean_diff = 0.0
    max_img_pix_diff = 0.0
    p_cpu = model.encode_prompt_cpu(states[0]["instruction"])

    # Reuse a single pool of `batch_size` env instances across batches via in-place restore_full_env_state!
    pool_size = min(batch_size, N)
    envs = []
    for _ in range(pool_size):
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        envs.append(env)

    try:
        for rep in range(reps):
            for s0 in range(0, N, pool_size):
                sub = states[s0 : s0 + pool_size]
                B = len(sub)
                obs_list, limits = [], []
                for bi, st in enumerate(sub):
                    obs, step_r = restore_full_env_state(envs[bi], st["full_snap"])
                    assert step_r == st["t0_step"]
                    if rep == 0:
                        img_check = eng.obs_to_rgb224(obs, jpeg_roundtrip=False)
                        diff_arr = np.abs(img_check.astype(np.float32) - st["img"].astype(np.float32))
                        max_img_mean_diff = max(max_img_mean_diff, float(diff_arr.mean()))
                        max_img_pix_diff = max(max_img_pix_diff, float(diff_arr.max()))
                    obs_list.append(obs)
                    lim = max(1, eng.MAX_STEPS - st["t0_step"]) if horizon_mode == "rem" else 300
                    limits.append(lim)

                done = [False] * B
                succ = [False] * B
                cur_st = [0] * B
                while any(not d for d in done):
                    active = [i for i, d in enumerate(done) if not d]
                    imgs = [eng.obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                    env_acts, _, _, _ = model.sample_chunk_batch(imgs, p_cpu, temp=temp, rng=rng, sub_batch=4)
                    for bi, i in enumerate(active):
                        for k in range(eng.NUM_CHUNKS):
                            if done[i] or cur_st[i] >= limits[i]:
                                done[i] = True
                                break
                            obs_list[i], _, env_done, _ = envs[i].step(env_acts[bi, k].tolist())
                            cur_st[i] += 1
                            if envs[i].check_success():
                                succ[i] = True
                                done[i] = True
                                break
                            elif env_done or cur_st[i] >= limits[i]:
                                done[i] = True
                                break
                for loc_i in range(B):
                    succ_cnt[s0 + loc_i] += float(succ[loc_i])
    finally:
        for env in envs:
            env.close()

    return succ_cnt / float(reps), max_img_mean_diff, max_img_pix_diff


def run_cross_init_cv(
    H: np.ndarray,
    stats14: np.ndarray,
    rel_pos: np.ndarray,
    inits: np.ndarray,
    stages: np.ndarray,
    ht_true: np.ndarray,
    rkl_true: np.ndarray,
    v_exp_true: np.ndarray,
    vt_rem: np.ndarray,
    vt_300: np.ndarray,
    dv_rem: np.ndarray,
    alpha: float = 5000.0,
) -> dict:
    """Strict 5-fold Leave-2-Inits-Out GroupKFold CV evaluating Phi(h) for predicting Teacher recoverability."""
    uniq_inits = sorted(set(inits.tolist()))
    # Pair consecutive val inits into 5 disjoint folds of 2 inits each
    folds = [uniq_inits[k : k + 2] for k in range(0, len(uniq_inits), 2)]
    N = len(inits)

    oof = {
        "oracle_neg_H_T": -ht_true.copy(),
        "oracle_v_exp": v_exp_true.copy(),
        "oracle_RKL": rkl_true.copy(),
        "neg_rel_pos": -rel_pos.copy(),
        "two_stage_pred_neg_H_T": np.zeros(N, dtype=np.float64),
        "direct_hidden_VT_rem": np.zeros(N, dtype=np.float64),
        "direct_hidden_stats14_VT_rem": np.zeros(N, dtype=np.float64),
        "direct_hidden_relpos_VT_rem": np.zeros(N, dtype=np.float64),
        "direct_stats14_only_VT_rem": np.zeros(N, dtype=np.float64),
        "two_stage_HT_calib_VT_rem": np.zeros(N, dtype=np.float64),
        "direct_hidden_VT_300": np.zeros(N, dtype=np.float64),
        "direct_hidden_relpos_VT_300": np.zeros(N, dtype=np.float64),
    }
    X_hs = np.concatenate([H, stats14], axis=1)
    X_hr = np.concatenate([H, rel_pos[:, None].astype(np.float32)], axis=1)

    for te_iids in folds:
        te = np.isin(inits, te_iids)
        tr = ~te
        if not te.any() or tr.sum() < 10:
            continue
        # 1. Two-stage: predict H_T from hidden4096 (ZERO takeover labels!), score = -H_T_hat
        hd_ht = fit_ridge_cpu(H[tr], ht_true[tr], alpha=alpha)
        ht_hat_te = pred_ridge_cpu(hd_ht, H[te])
        ht_hat_tr = pred_ridge_cpu(hd_ht, H[tr])
        oof["two_stage_pred_neg_H_T"][te] = -ht_hat_te

        # 2. Direct hidden -> V_T_rem (and with stats14 / rel_pos)
        oof["direct_hidden_VT_rem"][te] = pred_ridge_cpu(fit_ridge_cpu(H[tr], vt_rem[tr], alpha=alpha), H[te])
        oof["direct_hidden_stats14_VT_rem"][te] = pred_ridge_cpu(fit_ridge_cpu(X_hs[tr], vt_rem[tr], alpha=alpha), X_hs[te])
        oof["direct_hidden_relpos_VT_rem"][te] = pred_ridge_cpu(fit_ridge_cpu(X_hr[tr], vt_rem[tr], alpha=alpha), X_hr[te])
        oof["direct_stats14_only_VT_rem"][te] = pred_ridge_cpu(fit_ridge_cpu(stats14[tr], vt_rem[tr], alpha=10.0), stats14[te])

        # 3. RePop 2-stage calibrated: [pred_H_T, rel_pos, stats14] -> V_T_rem
        Z_tr = np.concatenate([ht_hat_tr[:, None], rel_pos[tr, None], stats14[tr]], axis=1)
        Z_te = np.concatenate([ht_hat_te[:, None], rel_pos[te, None], stats14[te]], axis=1)
        oof["two_stage_HT_calib_VT_rem"][te] = pred_ridge_cpu(fit_ridge_cpu(Z_tr, vt_rem[tr], alpha=10.0), Z_te)

        # 4. Direct hidden -> V_T_300 (physical recoverability independent of remaining clock)
        oof["direct_hidden_VT_300"][te] = pred_ridge_cpu(fit_ridge_cpu(H[tr], vt_300[tr], alpha=alpha), H[te])
        oof["direct_hidden_relpos_VT_300"][te] = pred_ridge_cpu(fit_ridge_cpu(X_hr[tr], vt_300[tr], alpha=alpha), X_hr[te])

    y_rem_any = (vt_rem > 0.0).astype(np.int64)
    y_rem_maj = (vt_rem >= 0.5).astype(np.int64)
    y_300_any = (vt_300 > 0.0).astype(np.int64)

    out = {
        "n_states": int(N),
        "n_folds": len(folds),
        "pos_rates": {
            "Y_T_rem_any_pct": round(100.0 * float(y_rem_any.mean()), 2),
            "Y_T_rem_maj_pct": round(100.0 * float(y_rem_maj.mean()), 2),
            "Y_T_300_any_pct": round(100.0 * float(y_300_any.mean()), 2),
            "mean_VT_rem": round(float(vt_rem.mean()), 4),
            "mean_VT_300": round(float(vt_300.mean()), 4),
        },
        "pred_H_T_cv_spearman": round(spearman_np(-oof["two_stage_pred_neg_H_T"], ht_true), 4),
        "predictors": {},
    }

    for pname, sc in oof.items():
        # Overall OOF metrics + per-fold mean AUC + within-stage mean AUC
        fold_aucs_rem = []
        fold_aucs_300 = []
        for te_iids in folds:
            te = np.isin(inits, te_iids)
            a_r = roc_auc_np(y_rem_any[te], sc[te])
            a_3 = roc_auc_np(y_300_any[te], sc[te])
            if not math.isnan(a_r):
                fold_aucs_rem.append(a_r)
            if not math.isnan(a_3):
                fold_aucs_300.append(a_3)

        ws_aucs_rem = {}
        ws_aucs_300 = {}
        for st_name in ("early", "mid", "late"):
            m = stages == st_name
            a_r = roc_auc_np(y_rem_any[m], sc[m])
            a_3 = roc_auc_np(y_300_any[m], sc[m])
            ws_aucs_rem[st_name] = None if math.isnan(a_r) else round(a_r, 4)
            ws_aucs_300[st_name] = None if math.isnan(a_3) else round(a_3, 4)

        valid_ws_r = [v for v in ws_aucs_rem.values() if v is not None]
        valid_ws_3 = [v for v in ws_aucs_300.values() if v is not None]
        out["predictors"][pname] = {
            "auc_Y_T_rem_any": None if math.isnan(roc_auc_np(y_rem_any, sc)) else round(roc_auc_np(y_rem_any, sc), 4),
            "auc_Y_T_rem_maj": None if math.isnan(roc_auc_np(y_rem_maj, sc)) else round(roc_auc_np(y_rem_maj, sc), 4),
            "auc_Y_T_300_any": None if math.isnan(roc_auc_np(y_300_any, sc)) else round(roc_auc_np(y_300_any, sc), 4),
            "fold_mean_auc_rem": round(float(np.mean(fold_aucs_rem)), 4) if fold_aucs_rem else None,
            "fold_mean_auc_300": round(float(np.mean(fold_aucs_300)), 4) if fold_aucs_300 else None,
            "within_stage_auc_rem": ws_aucs_rem,
            "within_stage_mean_auc_rem": round(float(np.mean(valid_ws_r)), 4) if valid_ws_r else None,
            "within_stage_auc_300": ws_aucs_300,
            "within_stage_mean_auc_300": round(float(np.mean(valid_ws_3)), 4) if valid_ws_3 else None,
            "spearman_VT_rem": None if math.isnan(spearman_np(sc, vt_rem)) else round(spearman_np(sc, vt_rem), 4),
            "spearman_VT_300": None if math.isnan(spearman_np(sc, vt_300)) else round(spearman_np(sc, vt_300), 4),
            "spearman_dV_rem": None if math.isnan(spearman_np(sc, dv_rem)) else round(spearman_np(sc, dv_rem), 4),
        }
    return out


def run_task(
    student: eng.OpenVLAOFTModelWrapper,
    teacher: eng.OpenVLAOFTModelWrapper,
    task_id: int,
    val_inits: list[int],
    out_json: Path,
    out_npz: Path,
    trajs_per_init: int = 4,
    target_total: int = 108,
    tea_rem_reps: int = 3,
    tea_300_reps: int = 2,
    stu_rem_reps: int = 2,
):
    t0 = time.monotonic()
    student.to_gpu()
    states = collect_full_snapshots(
        student, task_id, val_inits, trajs_per_init=trajs_per_init, temp=1.6, seed=909 + task_id, target_total=target_total,
    )
    N = len(states)
    imgs = [st["img"] for st in states]
    p_cpu = student.encode_prompt_cpu(states[0]["instruction"])
    torch = student.torch

    # 1. Extract FREE Student R0 hidden4096 + stats14 + 256-bin logprobs
    H_list, stats14_list, s_lp_list = [], [], []
    with torch.no_grad():
        for s in range(0, N, 4):
            e = min(s + 4, N)
            logits, h_b = student.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=4, return_hidden=True)
            lp = (logits / 1.6).log_softmax(-1)
            p = lp.exp()
            ent7 = (-(p * lp).sum(-1)).mean(dim=1)       # [b, 7]
            maxp7 = p.max(dim=-1).values.mean(dim=1)     # [b, 7]
            st14 = torch.cat([ent7, maxp7], dim=-1)      # [b, 14]
            H_list.append(h_b.float().cpu().numpy())
            stats14_list.append(st14.float().cpu().numpy())
            s_lp_list.append(lp.cpu().numpy().astype(np.float16))
    H = np.concatenate(H_list, axis=0).astype(np.float32)
    stats14 = np.concatenate(stats14_list, axis=0).astype(np.float32)
    s_lp_all = np.concatenate(s_lp_list, axis=0)

    # 2. Student continuation (rem = 520 - t0) while Student is already on GPU!
    print(f"[T{task_id}] Running Student R0 rem continuations (reps={stu_rem_reps}) on {N} FULL-restored states ...", flush=True)
    vs_rem, diff_sr_mean, diff_sr_pix = eval_continuation_full(
        student, task_id, states, "rem", reps=stu_rem_reps, temp=1.6, seed=101 + task_id, batch_size=12,
    )
    student.to_cpu()
    torch.cuda.empty_cache()

    # 3. Teacher scoring (H_T, RKL, v_exp) + Teacher Takeover (rem & fixed300)
    teacher.to_gpu()
    rkl_arr, hs_arr, ht_arr, v_exp_arr, v_lin_arr = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, N, 4):
            e = min(s + 4, N)
            tl = teacher.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=4)
            tlp = (tl / 1.6).log_softmax(-1)
            tp = tlp.exp()
            slp = torch.as_tensor(s_lp_all[s:e], device=teacher.device, dtype=torch.float32)
            sp = slp.exp()
            rkl_b = (sp * (slp - tlp)).sum(-1).mean(dim=(1, 2)).cpu().numpy()
            hs_b = (-(sp * slp).sum(-1)).mean(dim=(1, 2)).cpu().numpy()
            ht_b = (-(tp * tlp).sum(-1)).mean(dim=(1, 2)).cpu().numpy()
            for r, hs, ht in zip(rkl_b, hs_b, ht_b):
                rkl_arr.append(float(r))
                hs_arr.append(float(hs))
                ht_arr.append(float(ht))
                v_exp_arr.append(float(r * math.exp(-ht)))
                v_lin_arr.append(float(r * (1.0 - ht / LN256)))

    print(f"[T{task_id}] Running Teacher rem takeovers (reps={tea_rem_reps}) on {N} FULL-restored states ...", flush=True)
    vt_rem, diff_tr_mean, diff_tr_pix = eval_continuation_full(
        teacher, task_id, states, "rem", reps=tea_rem_reps, temp=1.6, seed=202 + task_id, batch_size=12,
    )
    print(f"[T{task_id}] Running Teacher fixed300 takeovers (reps={tea_300_reps}) on {N} FULL-restored states ...", flush=True)
    vt_300, _, _ = eval_continuation_full(
        teacher, task_id, states, "fixed300", reps=tea_300_reps, temp=1.6, seed=303 + task_id, batch_size=12,
    )
    teacher.to_cpu()
    torch.cuda.empty_cache()

    rkl_arr = np.asarray(rkl_arr, dtype=np.float64)
    hs_arr = np.asarray(hs_arr, dtype=np.float64)
    ht_arr = np.asarray(ht_arr, dtype=np.float64)
    v_exp_arr = np.asarray(v_exp_arr, dtype=np.float64)
    v_lin_arr = np.asarray(v_lin_arr, dtype=np.float64)
    dv_rem = vt_rem - vs_rem
    strata_arr = np.asarray([st["stratum"] for st in states])
    stage_arr = np.asarray([st["stage"] for st in states])
    inits_arr = np.asarray([st["init_id"] for st in states], dtype=np.int64)
    rel_pos_arr = np.asarray([st["rel_pos"] for st in states], dtype=np.float64)
    grip_closed_arr = np.asarray([st["grip_closed"] for st in states], dtype=bool)

    by_stratum = {}
    print(f"\n[T{task_id}] FULL-Restore img diff: mean={max(diff_sr_mean, diff_tr_mean):.4f}px, max={max(diff_sr_pix, diff_tr_pix):.1f}px", flush=True)
    print("  Stratum     |  n | gripC | H_tea |  RKL | v_exp | V_S(rem) | V_T(rem) | dV(rem) | V_T(300)", flush=True)
    for st in STRATA:
        m = strata_arr == st
        if not m.any():
            continue
        row = {
            "n": int(m.sum()),
            "grip_closed_pct": round(100.0 * float(grip_closed_arr[m].mean()), 1),
            "H_stu": round(float(hs_arr[m].mean()), 4),
            "H_tea": round(float(ht_arr[m].mean()), 4),
            "RKL": round(float(rkl_arr[m].mean()), 4),
            "v_exp": round(float(v_exp_arr[m].mean()), 4),
            "V_S_rem": round(float(vs_rem[m].mean()), 4),
            "V_T_rem": round(float(vt_rem[m].mean()), 4),
            "dV_rem": round(float(dv_rem[m].mean()), 4),
            "V_T_300": round(float(vt_300[m].mean()), 4),
        }
        by_stratum[st] = row
        print(
            f"  {st:11s} | {row['n']:2d} | {row['grip_closed_pct']:4.0f}% | {row['H_tea']:5.2f} | {row['RKL']:4.2f} | {row['v_exp']:5.2f} | "
            f"{100*row['V_S_rem']:7.1f}% | {100*row['V_T_rem']:7.1f}% | {100*row['dV_rem']:+6.1f}% | {100*row['V_T_300']:7.1f}%",
            flush=True,
        )

    cv_res = run_cross_init_cv(
        H, stats14, rel_pos_arr, inits_arr, stage_arr, ht_arr, rkl_arr, v_exp_arr, vt_rem, vt_300, dv_rem, alpha=5000.0,
    )
    print(f"\n[T{task_id}] 5-Fold Cross-Init GroupKFold AUC Summary (pos_rem={cv_res['pos_rates']['Y_T_rem_any_pct']:.1f}%, pos_300={cv_res['pos_rates']['Y_T_300_any_pct']:.1f}%):", flush=True)
    for pname, info in cv_res["predictors"].items():
        print(
            f"  {pname:30s} | AUC_rem={info['auc_Y_T_rem_any']} (fold={info['fold_mean_auc_rem']}, ws={info['within_stage_mean_auc_rem']}) "
            f"| AUC_300={info['auc_Y_T_300_any']} (ws={info['within_stage_mean_auc_300']}) | sp_rem={info['spearman_VT_rem']}",
            flush=True,
        )

    per_state = []
    for i, st in enumerate(states):
        per_state.append({
            "idx": i,
            "init_id": int(st["init_id"]),
            "stratum": st["stratum"],
            "stage": st["stage"],
            "orig_succ": int(st["orig_succ"]),
            "t0_step": int(st["t0_step"]),
            "rel_pos": round(float(st["rel_pos"]), 4),
            "grip_closed": bool(st["grip_closed"]),
            "H_stu": round(float(hs_arr[i]), 4),
            "H_tea": round(float(ht_arr[i]), 4),
            "RKL": round(float(rkl_arr[i]), 4),
            "v_exp": round(float(v_exp_arr[i]), 4),
            "V_S_rem": round(float(vs_rem[i]), 4),
            "V_T_rem": round(float(vt_rem[i]), 4),
            "dV_rem": round(float(dv_rem[i]), 4),
            "V_T_300": round(float(vt_300[i]), 4),
        })

    report = {
        "protocol": f"Fixed-gripper full-state Takeover & Phi(h) Cross-Init AUC Probe on Task {task_id} val [30..39]; test [40..49] strictly untouched",
        "task_id": int(task_id),
        "n_states": int(N),
        "tea_rem_reps": int(tea_rem_reps),
        "tea_300_reps": int(tea_300_reps),
        "stu_rem_reps": int(stu_rem_reps),
        "restore_max_img_mean_diff_px": round(max(diff_sr_mean, diff_tr_mean), 4),
        "restore_max_img_pix_diff_px": round(max(diff_sr_pix, diff_tr_pix), 2),
        "wall_sec": round(time.monotonic() - t0, 1),
        "by_stratum": by_stratum,
        "cross_init_cv": cv_res,
        "per_state": per_state,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(
        out_npz,
        hidden=H.astype(np.float16), stats14=stats14.astype(np.float32),
        rel_pos=rel_pos_arr.astype(np.float32), inits=inits_arr,
        ht_true=ht_arr.astype(np.float32), rkl_true=rkl_arr.astype(np.float32),
        vt_rem=vt_rem.astype(np.float32), vt_300=vt_300.astype(np.float32), vs_rem=vs_rem.astype(np.float32),
    )
    print(f"[T{task_id}] SAVED -> {out_json} & {out_npz} ({report['wall_sec']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--tasks", required=True, help="Comma-separated task IDs e.g. 2,6 or 9")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-inits", default="30-39")
    ap.add_argument("--trajs-per-init", type=int, default=4)
    ap.add_argument("--target-total", type=int, default=108)
    ap.add_argument("--tea-rem-reps", type=int, default=3)
    ap.add_argument("--tea-300-reps", type=int, default=2)
    ap.add_argument("--stu-rem-reps", type=int, default=2)
    args = ap.parse_args()

    val_inits = eng.parse_int_list(args.val_inits)
    tasks = eng.parse_int_list(args.tasks)
    out_dir = Path(args.out_dir)

    student = eng.OpenVLAOFTModelWrapper(args.student_dir, is_student=True, lora_rank=32, lora_alpha=16, grad_ckpt=False, allow_offload=True)
    teacher = eng.OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False, allow_offload=True)

    for tid in tasks:
        run_task(
            student, teacher, task_id=tid, val_inits=val_inits,
            out_json=out_dir / f"takeover_recoverability_T{tid}.json",
            out_npz=out_dir / f"takeover_recoverability_T{tid}.npz",
            trajs_per_init=args.trajs_per_init, target_total=args.target_total,
            tea_rem_reps=args.tea_rem_reps, tea_300_reps=args.tea_300_reps, stu_rem_reps=args.stu_rem_reps,
        )


if __name__ == "__main__":
    main()
