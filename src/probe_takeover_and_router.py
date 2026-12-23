"""H20-1 Observation & Router Feasibility Probe:
  Part A: Physical Teacher Takeover Recovery Rate Delta_V(s) = P(succ|s, pi_T) - P(succ|s, pi_S)
          across all 6 strata (succ/fail x early/mid/late), testing BOTH remaining episode horizon
          (520 - t0) AND fixed generous recovery horizon (300 steps) to separate clock-timeout from
          true physical unrecoverability; correlates Delta_V(s) with H(Q_t), RKL(s), and v_t.
  Part B: Strict 5-Fold Cross-Init CV (Leave-2-Inits-Out across val 30..39) on the shared 640-state
          bank testing pre-query Value-Aware Routers (Stats-only, Hidden+Stats, Pure-State Hidden
          without outcome/time) and measuring Top-65% Oracle Value Capture vs Temporal/Random/Outcome.
  Part C: True Per-Dimension LoRA Gradient Norms ||grad L_pos||, ||grad L_rot||, ||grad L_grip||
          and pairwise cosines (verifying loss share vs gradient norm share).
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
from diag_640_dim_subtask import build_bin_decode_table  # noqa: E402

LN256 = math.log(256.0)
STRATA = ["succ_early", "succ_mid", "succ_late", "fail_early", "fail_mid", "fail_late"]


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def collect_sim_snapshots(
    student: eng.OpenVLAOFTModelWrapper,
    task_id: int,
    val_inits: list[int],
    trajs_per_init: int = 3,
    temp: float = 1.6,
    seed: int = 909,
    max_per_stratum: int = 18,
) -> list[dict]:
    """Rolls out Student R0 saving exact MuJoCo flattened sim states at early/mid/late checkpoints."""
    print(f"[Part A] Rolling out Student R0 ({len(val_inits)} inits x {trajs_per_init}) saving sim states ...", flush=True)
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[dict]] = {s: [] for s in STRATA}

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
                    snaps[i].append({
                        "step": steps[i],
                        "sim_state": envs[i].env.sim.get_state().flatten().copy(),
                        "img": batch_imgs[bi],
                        "stove_on": bool(envs[i].env._eval_predicate(["turnon", "flat_stove_1"])),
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
            M = len(snaps[i])
            if M < 6:
                continue
            pref = "succ" if succ[i] else "fail"
            # Pick 2 states per stage (early: 0.15, 0.28; mid: 0.45, 0.60; late: 0.75, 0.88)
            for st_name, fracs in [("early", [0.15, 0.28]), ("mid", [0.45, 0.60]), ("late", [0.75, 0.88])]:
                for fr in fracs:
                    idx = int(round(fr * (M - 1)))
                    sp = snaps[i][idx]
                    by_stratum[f"{pref}_{st_name}"].append({
                        "init_id": iid,
                        "instruction": instruction,
                        "stratum": f"{pref}_{st_name}",
                        "orig_succ": int(succ[i]),
                        "chunk_idx": idx,
                        "traj_chunks": M,
                        "rel_pos": float(idx) / float(max(M - 1, 1)),
                        "t0_step": int(sp["step"]),
                        "sim_state": sp["sim_state"],
                        "img": sp["img"],
                        "stove_on": sp["stove_on"],
                    })

    # Subsample evenly to max_per_stratum per stratum
    sel = []
    rng_sel = np.random.default_rng(123)
    for st in STRATA:
        pool = by_stratum[st]
        if len(pool) > max_per_stratum:
            pick = sorted(rng_sel.choice(len(pool), size=max_per_stratum, replace=False).tolist())
            pool = [pool[k] for k in pick]
        print(f"  stratum {st:10s}: selected {len(pool)} states (from {len(by_stratum[st])})", flush=True)
        sel.extend(pool)
    return sel


def eval_continuation(
    model: eng.OpenVLAOFTModelWrapper,
    task_id: int,
    states: list[dict],
    horizon_mode: str,  # 'rem' (520 - t0) or 'fixed300'
    reps: int = 2,
    temp: float = 1.6,
    seed: int = 555,
    batch_size: int = 12,
) -> tuple[np.ndarray, float]:
    """Restores exact sim_state for each snapshot and runs `reps` continuations. Returns (succ_rate[N], max_restore_img_diff)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(task_id)
    bddl = str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file)

    rng = np.random.default_rng(seed)
    N = len(states)
    succ_cnt = np.zeros(N, dtype=np.float64)
    max_img_diff = 0.0
    p_cpu = model.encode_prompt_cpu(states[0]["instruction"])

    for rep in range(reps):
        for s0 in range(0, N, batch_size):
            sub = states[s0 : s0 + batch_size]
            B = len(sub)
            envs, obs_list, limits = [], [], []
            for st in sub:
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                env.seed(0)
                env.reset()
                obs = env.set_init_state(st["sim_state"])
                if rep == 0:
                    img_check = eng.obs_to_rgb224(obs, jpeg_roundtrip=False)
                    diff = float(np.abs(img_check.astype(np.float32) - st["img"].astype(np.float32)).mean())
                    if diff > max_img_diff:
                        max_img_diff = diff
                envs.append(env)
                obs_list.append(obs)
                lim = max(1, eng.MAX_STEPS - st["t0_step"]) if horizon_mode == "rem" else 300
                limits.append(lim)

            done = [False] * B
            succ = [False] * B
            cur_st = [0] * B
            try:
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
            finally:
                for env in envs:
                    env.close()

            for loc_i in range(B):
                succ_cnt[s0 + loc_i] += float(succ[loc_i])

    return succ_cnt / float(reps), max_img_diff


def run_part_a_takeover(student, teacher, task_id: int, val_inits: list[int]) -> dict:
    t0 = time.monotonic()
    states = collect_sim_snapshots(student, task_id, val_inits, trajs_per_init=3, temp=1.6, max_per_stratum=18)
    imgs = [st["img"] for st in states]
    p_cpu = student.encode_prompt_cpu(states[0]["instruction"])
    torch = student.torch

    # Compute exact RKL, H_s, H_t, v_t at each snapshot state
    rkl_arr, hs_arr, ht_arr, vt_arr = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(imgs), 4):
            e = min(s + 4, len(imgs))
            sl = student.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=4)
            tl = teacher.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=4)
            slp = (sl / 1.6).log_softmax(-1)
            tlp = (tl / 1.6).log_softmax(-1)
            sp, tp = slp.exp(), tlp.exp()
            rkl_b = (sp * (slp - tlp)).sum(-1).mean(dim=(1, 2)).cpu().numpy()
            hs_b = (-(sp * slp).sum(-1)).mean(dim=(1, 2)).cpu().numpy()
            ht_b = (-(tp * tlp).sum(-1)).mean(dim=(1, 2)).cpu().numpy()
            for r, hs, ht in zip(rkl_b, hs_b, ht_b):
                rkl_arr.append(float(r))
                hs_arr.append(float(hs))
                ht_arr.append(float(ht))
                vt_arr.append(float(r * (1.0 - ht / LN256)))

    print(f"[Part A] Running Teacher & Student continuations on {len(states)} restored states (rem & fixed300) ...", flush=True)
    p_s_rem, diff_sr = eval_continuation(student, task_id, states, "rem", reps=2, temp=1.6, seed=101)
    p_t_rem, diff_tr = eval_continuation(teacher, task_id, states, "rem", reps=2, temp=1.6, seed=202)
    p_s_300, _ = eval_continuation(student, task_id, states, "fixed300", reps=2, temp=1.6, seed=303)
    p_t_300, _ = eval_continuation(teacher, task_id, states, "fixed300", reps=2, temp=1.6, seed=404)

    dv_rem = p_t_rem - p_s_rem
    dv_300 = p_t_300 - p_s_300
    rkl_arr = np.asarray(rkl_arr)
    hs_arr = np.asarray(hs_arr)
    ht_arr = np.asarray(ht_arr)
    vt_arr = np.asarray(vt_arr)
    strata_arr = np.asarray([st["stratum"] for st in states])

    summary_by_stratum = {}
    print(f"\n[Part A] Restore max img diff: stu={diff_sr:.4f}, tea={diff_tr:.4f}", flush=True)
    print("  Stratum     |  n | H_tea |  RKL |  v_t | P_S(rem) | P_T(rem) | dV(rem) | P_S(300) | P_T(300) | dV(300)", flush=True)
    for st in STRATA:
        m = strata_arr == st
        if not m.any():
            continue
        row = {
            "n": int(m.sum()),
            "H_stu": float(hs_arr[m].mean()),
            "H_tea": float(ht_arr[m].mean()),
            "RKL": float(rkl_arr[m].mean()),
            "v_t": float(vt_arr[m].mean()),
            "P_S_rem": float(p_s_rem[m].mean()),
            "P_T_rem": float(p_t_rem[m].mean()),
            "dV_rem": float(dv_rem[m].mean()),
            "P_S_300": float(p_s_300[m].mean()),
            "P_T_300": float(p_t_300[m].mean()),
            "dV_300": float(dv_300[m].mean()),
        }
        summary_by_stratum[st] = row
        print(
            f"  {st:11s} | {row['n']:2d} | {row['H_tea']:5.2f} | {row['RKL']:4.2f} | {row['v_t']:4.2f} | "
            f"{100*row['P_S_rem']:7.1f}% | {100*row['P_T_rem']:7.1f}% | {100*row['dV_rem']:+6.1f}% | "
            f"{100*row['P_S_300']:7.1f}% | {100*row['P_T_300']:7.1f}% | {100*row['dV_300']:+6.1f}%",
            flush=True,
        )

    corrs = {}
    for target_name, y in [("P_T_rem", p_t_rem), ("dV_rem", dv_rem), ("P_T_300", p_t_300), ("dV_300", dv_300)]:
        corrs[target_name] = {
            "vs_H_tea_spearman": spearman_corr(ht_arr, y),
            "vs_RKL_spearman": spearman_corr(rkl_arr, y),
            "vs_v_t_spearman": spearman_corr(vt_arr, y),
            "vs_H_tea_pearson": pearson_corr(ht_arr, y),
            "vs_v_t_pearson": pearson_corr(vt_arr, y),
        }
    print("[Part A] Correlations:", json.dumps(corrs, indent=2), flush=True)
    return {
        "wall_sec": round(time.monotonic() - t0, 1),
        "max_restore_img_diff": round(max(diff_sr, diff_tr), 4),
        "by_stratum": summary_by_stratum,
        "correlations": corrs,
    }


def extract_student_features_and_targets(student, bank: dict, bin_vals: np.ndarray, grip_is_open: np.ndarray):
    """Extracts FREE student hidden repr (4096-d) + compact action/entropy stats + exact teacher targets on 640 states."""
    torch = student.torch
    imgs = list(bank["imgs"])
    instruction = str(bank["instruction"])
    p_cpu = student.encode_prompt_cpu(instruction)
    N = len(imgs)

    h_list = []
    logits_list = []
    student.model.eval()
    with torch.no_grad():
        for s in range(0, N, 4):
            e = min(s + 4, N)
            sub_imgs = imgs[s:e]
            orig_B = len(sub_imgs)
            if orig_B < 4:
                sub_imgs = sub_imgs + [sub_imgs[-1]] * (4 - orig_B)
            pix = student.preprocess_imgs(sub_imgs)
            p_ids = p_cpu.to(student.device).expand(4, -1)
            n_prompt_tokens = p_ids.shape[1] - 1
            lm = student.base.language_model
            text_emb = lm.model.embed_tokens(p_ids)
            vision_emb = student.base.projector(student.base.vision_backbone(pix))
            n_patches = vision_emb.shape[1]
            zero_act_emb = torch.zeros((4, eng.N_ACT_TOKENS, text_emb.shape[-1]), device=student.device, dtype=text_emb.dtype)
            mm_emb = torch.cat([text_emb[:, :1], vision_emb, text_emb[:, 1:], zero_act_emb], dim=1)
            S = mm_emb.shape[1]
            bidi_mask = torch.zeros((4, 1, S, S), device=student.device, dtype=mm_emb.dtype)
            pos_ids = torch.arange(S, device=student.device).unsqueeze(0).expand(4, -1)
            out = lm.model(inputs_embeds=mm_emb, attention_mask=bidi_mask, position_ids=pos_ids, use_cache=False, return_dict=True)
            start = n_patches + n_prompt_tokens
            act_h = out.last_hidden_state[:orig_B, start : start + eng.N_ACT_TOKENS, :]  # [B, 56, 4096]
            act_logits = lm.lm_head(act_h).float()[:, :, eng.LO : eng.HI].view(orig_B, eng.NUM_CHUNKS, eng.ACTION_DIM, 256)
            h_list.append(act_h.float().mean(dim=1).cpu().numpy())  # [B, 4096]
            logits_list.append(act_logits.cpu().numpy())

    H_repr = np.concatenate(h_list, axis=0)  # [640, 4096]
    stu_logits = np.concatenate(logits_list, axis=0)  # [640, 8, 7, 256]
    tea_lp = bank["tea_lp_1p6"].astype(np.float32)

    scaled = stu_logits / 1.6
    m = scaled.max(axis=-1, keepdims=True)
    stu_lp = scaled - (m + np.log(np.exp(scaled - m).sum(axis=-1, keepdims=True)))
    stu_p = np.exp(stu_lp)
    tea_p = np.exp(tea_lp)

    rkl_state = (stu_p * (stu_lp - tea_lp)).sum(axis=-1).mean(axis=(1, 2))
    ht_state = (-(tea_p * tea_lp).sum(axis=-1)).mean(axis=(1, 2))
    v_state = rkl_state * (1.0 - ht_state / LN256)  # Exact per-state value proxy!

    # Compact FREE student stats [640, D_stat]
    hs_tok = -(stu_p * stu_lp).sum(axis=-1)  # [640, 8, 7]
    hs_dim_mean = hs_tok.mean(axis=1)        # [640, 7]
    hs_dim_std = hs_tok.std(axis=1)          # [640, 7]
    hs_all = hs_tok.mean(axis=(1, 2), keepdims=False)[:, None]  # [640, 1]
    stu_am = stu_lp.argmax(axis=-1)          # [640, 8, 7]
    act_am = np.stack([bin_vals[d][stu_am[:, :, d]] for d in range(7)], axis=-1)  # [640, 8, 7]
    pos_norm = np.linalg.norm(act_am[:, :, :3], axis=-1).mean(axis=1, keepdims=True)
    rot_norm = np.linalg.norm(act_am[:, :, 3:6], axis=-1).mean(axis=1, keepdims=True)
    p_open = stu_p[:, :, 6, grip_is_open].sum(axis=-1)  # [640, 8]
    grip_feats = np.stack([
        p_open.mean(axis=1), p_open.min(axis=1), p_open.max(axis=1), p_open.std(axis=1),
        (grip_is_open[stu_am[:, 1:, 6]] != grip_is_open[stu_am[:, :-1, 6]]).any(axis=1).astype(np.float32),
    ], axis=1)  # [640, 5]
    rel_pos = bank["rel_pos"].astype(np.float32)[:, None]
    outcome = bank["traj_succs"].astype(np.float32)[:, None]

    X_pure_stats = np.concatenate([hs_dim_mean, hs_dim_std, hs_all, pos_norm, rot_norm, grip_feats], axis=1).astype(np.float32)  # 22-d (NO u, NO R)
    X_stats_ur = np.concatenate([X_pure_stats, rel_pos, outcome, rel_pos * outcome], axis=1).astype(np.float32)  # 25-d
    return H_repr.astype(np.float32), X_pure_stats, X_stats_ur, rkl_state, ht_state, v_state


def ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    # Dual ridge when D > N, primal when N >= D
    N, D = Z_tr.shape
    y_mu = float(y_tr.mean())
    yc = y_tr - y_mu
    if D > N:
        K = Z_tr @ Z_tr.T + alpha * np.eye(N, dtype=np.float64)
        dual = np.linalg.solve(K, yc.astype(np.float64))
        pred = (Z_te @ Z_tr.T) @ dual + y_mu
    else:
        A = Z_tr.T @ Z_tr + alpha * np.eye(D, dtype=np.float64)
        w = np.linalg.solve(A, Z_tr.T @ yc.astype(np.float64))
        pred = Z_te @ w + y_mu
    return pred.astype(np.float64)


def run_part_b_router_cv(student, bank: dict, bin_vals: np.ndarray, grip_is_open: np.ndarray) -> dict:
    t0 = time.monotonic()
    print("\n[Part B] Extracting FREE student features & running strict 5-Fold Cross-Init CV (val 30..39) ...", flush=True)
    H_repr, X_pure, X_stats_ur, rkl_s, ht_s, v_s = extract_student_features_and_targets(student, bank, bin_vals, grip_is_open)

    # Exact per-state mean of v_t by stratum (vs earlier product-of-means approximation!)
    succ = bank["traj_succs"]
    st_ids = bank["stage_ids"]
    st_names = ["early", "mid", "late"]
    per_state_v_by_stratum = {}
    print("  [Exact per-state v_t = RKL*(1 - H_t/ln256) on 640-state bank]:", flush=True)
    for sc, pref in [(1, "succ"), (0, "fail")]:
        for sg, sn in enumerate(st_names):
            m = (succ == sc) & (st_ids == sg)
            key = f"{pref}_{sn}"
            per_state_v_by_stratum[key] = {
                "n": int(m.sum()), "rkl": float(rkl_s[m].mean()), "ht": float(ht_s[m].mean()),
                "v_t_mean": float(v_s[m].mean()), "v_t_std": float(v_s[m].std()),
            }
            print(f"    {key:10s}: RKL={rkl_s[m].mean():.3f} H_t={ht_s[m].mean():.2f} exact_mean(v_t)={v_s[m].mean():.3f} +/- {v_s[m].std():.3f}", flush=True)

    # 5-fold cross-init split: (30,31), (32,33), (34,35), (36,37), (38,39)
    inits = bank["init_ids"]
    folds = [[30, 31], [32, 33], [34, 35], [36, 37], [38, 39]]

    configs = {
        "stats_plus_uR": (X_stats_ur, 10.0),
        "hidden_only_no_uR": (H_repr, 5000.0),
        "hidden_plus_stats_no_uR": (np.concatenate([H_repr, X_pure * 10.0], axis=1), 5000.0),
        "hidden_plus_stats_uR": (np.concatenate([H_repr, X_stats_ur * 10.0], axis=1), 5000.0),
    }

    cv_results = {}
    for target_name, y in [("v_t", v_s), ("H_tea", ht_s), ("RKL", rkl_s)]:
        cv_results[target_name] = {}
        for cname, (X, alpha) in configs.items():
            preds = np.zeros_like(y, dtype=np.float64)
            for test_inits in folds:
                te_m = np.isin(inits, test_inits)
                tr_m = ~te_m
                preds[te_m] = ridge_fit_predict(X[tr_m], y[tr_m], X[te_m], alpha=alpha)
            sp = spearman_corr(preds, y)
            pr = pearson_corr(preds, y)
            ss_res = float(((y - preds) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            entry = {"spearman": round(sp, 4), "pearson": round(pr, 4), "r2": round(r2, 4)}
            if target_name == "v_t":
                # Measure Top-65% value capture on unseen inits (65% of 640 = 416 states)
                K = int(round(0.65 * len(y)))
                top_oracle = np.argsort(y)[-K:]
                top_pred = np.argsort(preds)[-K:]
                entry["top65_mean_v"] = round(float(y[top_pred].mean()), 4)
                entry["top65_capture_pct_of_oracle"] = round(100.0 * float(y[top_pred].sum() / y[top_oracle].sum()), 2)
            cv_results[target_name][cname] = entry
            if target_name == "v_t":
                print(f"  [5-Fold Cross-Init CV -> {target_name:5s}] {cname:24s}: rho={sp:.3f} r={pr:.3f} R2={r2:.3f} | Top65 mean_v={entry['top65_mean_v']:.3f} ({entry['top65_capture_pct_of_oracle']:.1f}% of oracle)", flush=True)
            else:
                print(f"  [5-Fold Cross-Init CV -> {target_name:5s}] {cname:24s}: rho={sp:.3f} r={pr:.3f} R2={r2:.3f}", flush=True)

    # Baselines on same 640 states at 65% budget (K=416): Oracle, Temporal-65%, Random-65%, Outcome-SRPO (fail only)
    K = int(round(0.65 * len(v_s)))
    oracle_sum = float(np.sort(v_s)[-K:].sum())
    rng_b = np.random.default_rng(42)
    rand_mean_v = float(np.mean([v_s[rng_b.choice(len(v_s), size=K, replace=False)].mean() for _ in range(200)]))
    # Temporal-65% ranking on 640 states
    ranked = []
    for idx in range(len(v_s)):
        u = float(bank["rel_pos"][idx])
        is_s = int(succ[idx]) == 1
        key = (0, u) if ((not is_s) and u < 1/3) else ((1, -u) if (is_s and u >= 1/3) else ((2, u) if (not is_s) else (3, -u)))
        ranked.append((key, idx))
    ranked.sort(key=lambda x: x[0])
    temp_idxs = [x[1] for x in ranked[:K]]
    fail_idxs = np.where(succ == 0)[0]
    baselines = {
        "oracle_top65_mean_v": round(float(np.sort(v_s)[-K:].mean()), 4),
        "temporal65_mean_v": round(float(v_s[temp_idxs].mean()), 4),
        "temporal65_capture_pct": round(100.0 * float(v_s[temp_idxs].sum() / oracle_sum), 2),
        "random65_mean_v": round(rand_mean_v, 4),
        "random65_capture_pct": round(100.0 * (rand_mean_v * K) / oracle_sum, 2),
        "outcome_srpo_fail_only_mean_v": round(float(v_s[fail_idxs].mean()), 4),
    }
    print("  [65% Selection Baselines on 640-bank]:", json.dumps(baselines), flush=True)
    return {
        "wall_sec": round(time.monotonic() - t0, 1),
        "per_state_v_by_stratum": per_state_v_by_stratum,
        "cv_results": cv_results,
        "baselines_65pct": baselines,
    }


def run_part_c_per_dim_grad_norms(student_dir: str, bank: dict, n_states: int = 64) -> dict:
    """Computes exact LoRA gradient norms ||grad L_pos||, ||grad L_rot||, ||grad L_grip|| and pairwise cosines."""
    t0 = time.monotonic()
    print(f"\n[Part C] Measuring TRUE LoRA gradient norms for Pos (0-2), Rot (3-5), Gripper (6) on {n_states} stratified states ...", flush=True)
    stu_lora = eng.OpenVLAOFTModelWrapper(
        student_dir, is_student=True, lora_rank=32, lora_alpha=16, grad_ckpt=True, allow_offload=False
    )
    stu_lora.to_gpu()
    stu_lora.model.eval()
    torch = stu_lora.torch
    params = [p for p in stu_lora.model.parameters() if p.requires_grad]

    idxs = np.linspace(0, len(bank["imgs"]) - 1, n_states).round().astype(int)
    imgs = [bank["imgs"][i] for i in idxs]
    tea_lp = bank["tea_lp_1p6"][idxs].astype(np.float32)
    p_cpu = stu_lora.encode_prompt_cpu(str(bank["instruction"]))

    groups = {"pos_0_2": [0, 1, 2], "rot_3_5": [3, 4, 5], "grip_6": [6]}
    grads_cpu = {}
    losses = {}
    norms = {}
    for gname, dims in groups.items():
        for p in params:
            p.grad = None
        tot_loss = 0.0
        for s in range(0, len(imgs), 4):
            e = min(s + 4, len(imgs))
            logits = stu_lora.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=4)
            s_lp = (logits / 1.6).log_softmax(-1)
            t_lp = torch.as_tensor(tea_lp[s:e], device=stu_lora.device, dtype=torch.float32)
            # Loss contribution in the FULL 7-dim equal-weight average: sum over dims in group / (N * 8 * 7)
            div = (s_lp.exp() * (s_lp - t_lp)).sum(dim=-1)  # [B, 8, 7]
            loss_g = div[:, :, dims].sum() / float(len(imgs) * eng.NUM_CHUNKS * eng.ACTION_DIM)
            loss_g.backward()
            tot_loss += float(loss_g.detach().item())
        gn = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params if p.grad is not None))
        grads_cpu[gname] = [p.grad.detach().float().cpu().clone() if p.grad is not None else None for p in params]
        losses[gname] = tot_loss
        norms[gname] = gn

    tot_l = sum(losses.values())
    tot_gn = sum(norms.values())
    cosines = {}
    gnames = list(groups.keys())
    for i in range(len(gnames)):
        for j in range(i + 1, len(gnames)):
            a, b = gnames[i], gnames[j]
            dot = sum(float((ga * gb).sum().item()) for ga, gb in zip(grads_cpu[a], grads_cpu[b]) if ga is not None and gb is not None)
            cosines[f"{a}_vs_{b}"] = round(dot / max(norms[a] * norms[b], 1e-12), 4)

    out = {
        "wall_sec": round(time.monotonic() - t0, 1),
        "n_states": n_states,
        "loss_contrib": {k: round(v, 5) for k, v in losses.items()},
        "loss_share_pct": {k: round(100.0 * v / max(tot_l, 1e-12), 2) for k, v in losses.items()},
        "grad_l2_norm": {k: round(v, 4) for k, v in norms.items()},
        "grad_norm_share_pct": {k: round(100.0 * v / max(tot_gn, 1e-12), 2) for k, v in norms.items()},
        "pairwise_cosines": cosines,
    }
    print("  [Part C] Loss share vs TRUE LoRA grad norm:", json.dumps(out, indent=2), flush=True)
    del stu_lora
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--bank-path", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--task-id", type=int, default=2)
    ap.add_argument("--val-inits", default="30-39")
    args = ap.parse_args()

    val_inits = eng.parse_int_list(args.val_inits)
    raw_bank = np.load(args.bank_path, allow_pickle=False)
    bank = {k: raw_bank[k] for k in raw_bank.files}
    stats = json.loads(str(bank["stats_json"]))
    bin_vals, grip_is_open = build_bin_decode_table(stats)

    student = eng.OpenVLAOFTModelWrapper(args.student_dir, is_student=False, allow_offload=False)
    student.to_gpu()
    teacher = eng.OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False, allow_offload=False)
    teacher.to_gpu()

    res_b = run_part_b_router_cv(student, bank, bin_vals, grip_is_open)
    res_a = run_part_a_takeover(student, teacher, args.task_id, val_inits)

    del student, teacher
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    res_c = run_part_c_per_dim_grad_norms(args.student_dir, bank, n_states=64)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"part_a_takeover": res_a, "part_b_router_cv": res_b, "part_c_per_dim_grads": res_c}
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nALL PROBES COMPLETED & SAVED TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
