"""Offline trajectory-bank query coverage, temporal redundancy, and hidden-space coverage audit.

Evaluates Random-30%, Temporal-30%, Oracle-30%, and within-task V-SRPO-30% (Ridge fitted on
train [0..29] cache, evaluated on val [30..39] cache with 15% Explore-First + 85% Exploit)
across all 4 LIBERO-10 tasks {T2, T3, T6, T9} using the saved LOTO caches on S17.

Reports:
  - Per-trajectory query count distribution (min, p25, median, p75, max, zero-query traj %)
  - Gini coefficient of per-trajectory query counts
  - Mean temporal distance between consecutive queried states (within trajectory, in bank indices 0..15)
  - Mean & max contiguous query run length
  - Exact Early / Mid / Late and Succ / Fail Selection Lift = P(c | selected) / P(c)
  - Hidden-space Facility-Location Coverage: mean_{j in all} max_{t in S} cos(h_j, h_t)
  - Hidden-space Selected Redundancy: mean_{t in S} max_{t' != t in S} cos(h_t, h_{t'})
  - Distinct k-means cluster coverage (k=16 clusters over all 640 states; fraction of clusters hit >=1 time)
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def _gini(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    s = float(x.sum())
    if x.size == 0 or s <= 1e-12:
        return 0.0
    xs = np.sort(x)
    n = xs.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * xs) / (n * s)) - (n + 1.0) / n)


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 5000.0):
    mu_x = X.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    Xn = (X - mu_x) / sd_x
    mu_y = float(y.mean())
    yc = y - mu_y
    N, D = Xn.shape
    if N <= D:
        G = Xn @ Xn.T
        G[np.diag_indices_from(G)] += alpha
        w = Xn.T @ np.linalg.solve(G, yc)
    else:
        A = Xn.T @ Xn
        A[np.diag_indices_from(A)] += alpha
        w = np.linalg.solve(A, Xn.T @ yc)
    return mu_x, sd_x, mu_y, w


def _pred_ridge(X: np.ndarray, model) -> np.ndarray:
    mu_x, sd_x, mu_y, w = model
    return ((X - mu_x) / sd_x) @ w + mu_y


def _kmeans_labels(Hn: np.ndarray, k: int = 16, seed: int = 42, iters: int = 30) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = Hn.shape[0]
    cent = Hn[rng.choice(N, size=k, replace=False)].copy()
    labels = np.zeros(N, dtype=int)
    for _ in range(iters):
        sims = Hn @ cent.T
        new_labels = sims.argmax(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            m = labels == c
            if m.any():
                v = Hn[m].mean(axis=0)
                cent[c] = v / max(float(np.linalg.norm(v)), 1e-8)
    return labels


def _select_mask(method: str, v_true: np.ndarray, v_hat: np.ndarray, succ: np.ndarray, u: np.ndarray, budget_frac: float, rng: np.random.Generator) -> np.ndarray:
    N = len(v_true)
    k = max(1, int(round(budget_frac * N)))
    mask = np.zeros(N, dtype=bool)
    if method == 'random':
        mask[rng.choice(N, size=k, replace=False)] = True
    elif method == 'temporal':
        # Exact libero10_srpo_opd_v2.py state_temporal priority:
        # 1. fail early (u < 1/3), earliest first
        # 2. succ mid/late (u >= 1/3), latest first
        # 3. fail mid/late (u >= 1/3), earliest first
        # 4. succ early (u < 1/3), latest first
        keys = []
        for i in range(N):
            s = int(succ[i] >= 0.5)
            ui = float(u[i])
            if (not s) and ui < (1.0 / 3.0):
                keys.append((0, ui, i))
            elif s and ui >= (1.0 / 3.0):
                keys.append((1, -ui, i))
            elif (not s) and ui >= (1.0 / 3.0):
                keys.append((2, ui, i))
            else:
                keys.append((3, -ui, i))
        keys.sort()
        for _, _, idx in keys[:k]:
            mask[idx] = True
    elif method == 'oracle':
        mask[np.argsort(v_true, kind='mergesort')[-k:]] = True
    elif method == 'vsrpo_explore15':
        k_exp = min(k, max(1, int(round(0.15 * k))))
        exp_idx = rng.choice(N, size=k_exp, replace=False)
        mask[exp_idx] = True
        rem = np.flatnonzero(~mask)
        k_xpl = k - k_exp
        if k_xpl > 0:
            xpl_idx = rem[np.argsort(v_hat[rem], kind='mergesort')[-k_xpl:]]
            mask[xpl_idx] = True
    elif method == 'vsrpo_pure':
        mask[np.argsort(v_hat, kind='mergesort')[-k:]] = True
    else:
        raise ValueError(method)
    return mask


def _eval_mask(mask: np.ndarray, Hn: np.ndarray, cluster_labels: np.ndarray, v_true: np.ndarray, succ: np.ndarray, stage: np.ndarray, states_per_traj: int = 16) -> dict:
    N = len(mask)
    assert N % states_per_traj == 0
    n_trajs = N // states_per_traj
    M = mask.reshape(n_trajs, states_per_traj)
    q_counts = M.sum(axis=1)

    gaps, runs = [], []
    for ti in range(n_trajs):
        idxs = np.flatnonzero(M[ti])
        if idxs.size >= 2:
            gaps.extend(np.diff(idxs).tolist())
        if idxs.size >= 1:
            run = 1
            for a, b in zip(idxs[:-1], idxs[1:]):
                if b == a + 1:
                    run += 1
                else:
                    runs.append(run)
                    run = 1
            runs.append(run)

    # Selection Lift for Early/Mid/Late (stage 0/1/2) and 6 strata
    sel_n = int(mask.sum())
    lift_stage = {}
    for st_id, st_name in [(0, 'early'), (1, 'mid'), (2, 'late')]:
        p_all = float((stage == st_id).mean())
        p_sel = float((stage[mask] == st_id).mean()) if sel_n > 0 else 0.0
        lift_stage[st_name] = {
            'all_pct': round(100.0 * p_all, 2),
            'sel_pct': round(100.0 * p_sel, 2),
            'lift': round(p_sel / p_all, 3) if p_all > 1e-9 else None,
        }

    # Hidden-space Facility-Location Coverage & Selected Redundancy
    Hs = Hn[mask]
    sim = Hn @ Hs.T
    fl_cov = float(sim.max(axis=1).mean())
    sim_ss = sim[mask]
    np.fill_diagonal(sim_ss, -2.0)
    sel_nn_red = float(sim_ss.max(axis=1).mean())
    sel_mean_pair = float((sim_ss.sum() + 2.0 * sel_n) / max(sel_n * (sel_n - 1), 1))

    # Cluster coverage (k=16) & cluster count entropy
    k_cl = int(cluster_labels.max()) + 1
    cl_sel = np.bincount(cluster_labels[mask], minlength=k_cl)
    cl_hit_frac = float((cl_sel > 0).mean())
    cl_gini = _gini(cl_sel)

    # Value capture vs Oracle
    top_ora = np.argsort(v_true, kind='mergesort')[-sel_n:]
    v_cap = 100.0 * float(v_true[mask].sum()) / max(float(v_true[top_ora].sum()), 1e-12)

    return {
        'n_selected': sel_n,
        'traj_any_query_pct': round(100.0 * float((q_counts > 0).mean()), 2),
        'traj_q_min': int(q_counts.min()),
        'traj_q_p25': round(float(np.percentile(q_counts, 25)), 2),
        'traj_q_median': round(float(np.median(q_counts)), 2),
        'traj_q_p75': round(float(np.percentile(q_counts, 75)), 2),
        'traj_q_max': int(q_counts.max()),
        'traj_q_gini': round(_gini(q_counts), 4),
        'mean_temporal_gap': round(float(np.mean(gaps)), 3) if gaps else None,
        'mean_run_len': round(float(np.mean(runs)), 3) if runs else None,
        'max_run_len': int(max(runs)) if runs else 0,
        'stage_lift': lift_stage,
        'hidden_fl_cov_cos': round(fl_cov, 4),
        'hidden_sel_nn_cos': round(sel_nn_red, 4),
        'hidden_sel_pair_cos': round(sel_mean_pair, 4),
        'cluster16_hit_pct': round(100.0 * cl_hit_frac, 2),
        'cluster16_gini': round(cl_gini, 4),
        'value_capture_pct': round(v_cap, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--budget-frac', type=float, default=0.30)
    ap.add_argument('--alpha', type=float, default=5000.0)
    args = ap.parse_args()

    cdir = Path(args.cache_dir)
    results = {'protocol': 'Within-task Ridge trained on train [0..29] (960 states), evaluated on val [30..39] (40 trajs x 16 states = 640 states); test [40..49] strictly untouched', 'budget_frac': args.budget_frac, 'tasks': {}}

    for tid in (2, 3, 6, 9):
        tr = np.load(cdir / f'loto_train_T{tid}_inits0_29.npz', allow_pickle=False)
        va = np.load(cdir / f'loto_val_T{tid}_inits30_39.npz', allow_pickle=False)

        X_tr = np.concatenate([tr['hidden'].astype(np.float64), tr['stats14'].astype(np.float64)], axis=1)
        X_va = np.concatenate([va['hidden'].astype(np.float64), va['stats14'].astype(np.float64)], axis=1)

        m_h = _fit_ridge(X_tr, tr['ht'].astype(np.float64), alpha=args.alpha)
        m_d = _fit_ridge(X_tr, np.log1p(np.maximum(tr['rkl'].astype(np.float64), 0.0)), alpha=args.alpha)

        ht_hat = _pred_ridge(X_va, m_h)
        ld_hat = _pred_ridge(X_va, m_d)
        v_hat = np.maximum(0.0, np.expm1(np.clip(ld_hat, -5.0, 10.0))) * np.exp(-np.clip(ht_hat, 0.0, 20.0))

        H_va = va['hidden'].astype(np.float32)
        Hn = H_va / np.maximum(np.linalg.norm(H_va, axis=1, keepdims=True), 1e-8)
        cl = _kmeans_labels(Hn, k=16, seed=42 + tid)

        t_out = {}
        for method in ('random', 'temporal', 'vsrpo_explore15', 'vsrpo_pure', 'oracle'):
            # Average random & vsrpo_explore15 across 20 deterministic seeds for low-variance comparison
            n_reps = 20 if method in ('random', 'vsrpo_explore15') else 1
            reps = []
            for rep in range(n_reps):
                rng = np.random.default_rng(1000 + 31 * tid + rep)
                msk = _select_mask(method, va['v'], v_hat, va['traj_succs'], va['rel_pos'], args.budget_frac, rng)
                reps.append(_eval_mask(msk, Hn, cl, va['v'], va['traj_succs'], va['stage_ids']))
            if n_reps == 1:
                t_out[method] = reps[0]
            else:
                agg = {}
                for k in reps[0]:
                    if k == 'stage_lift':
                        agg[k] = {
                            st: {
                                sk: round(float(np.mean([r[k][st][sk] for r in reps])), 3) if reps[0][k][st][sk] is not None else None
                                for sk in reps[0][k][st]
                            }
                            for st in reps[0][k]
                        }
                    else:
                        vals = [r[k] for r in reps if r[k] is not None]
                        agg[k] = round(float(np.mean(vals)), 4) if vals else None
                t_out[method] = agg
        results['tasks'][f'T{tid}'] = t_out

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'SAVED -> {args.out_json}')
    for tk, td in results['tasks'].items():
        print(f'\n=== {tk} (val 40 trajs x 16 = 640 states, B=30%) ===')
        print(f"{'Method':16s} | {'Traj>=1Q':8s} | {'Gini':6s} | {'Gap':5s} | {'RunL':5s} | {'MaxR':4s} | {'FL_Cov':6s} | {'NN_Red':6s} | {'Cl16%':6s} | {'ClGini':6s} | {'Lift(E/M/L)':19s} | {'ValCap%'}")
        for m, d in td.items():
            sl = d['stage_lift']
            ls = f"{sl['early']['lift']:.2f}/{sl['mid']['lift']:.2f}/{sl['late']['lift']:.2f}"
            print(f"{m:16s} | {d['traj_any_query_pct']:6.1f}%  | {d['traj_q_gini']:.4f} | {d['mean_temporal_gap']:5.2f} | {d['mean_run_len']:5.2f} | {d['max_run_len']:4.1f} | {d['hidden_fl_cov_cos']:.4f} | {d['hidden_sel_nn_cos']:.4f} | {d['cluster16_hit_pct']:5.1f}% | {d['cluster16_gini']:.4f} | {ls:19s} | {d['value_capture_pct']:5.1f}%")


if __name__ == '__main__':
    main()
