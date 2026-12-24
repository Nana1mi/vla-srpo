"""Offline comparison of set-level submodular & coverage-aware selectors across {T2, T3, T6, T9}.

Compares pre-query selectors on the saved LOTO caches (within-task Ridge fitted on train [0..29],
evaluated on val [30..39] = 40 trajs x 16 = 640 states; test [40..49] strictly untouched):
  1. random             : Uniform random 30%
  2. topk_vsrpo         : Current V-SRPO (15% Explore-First + 85% Top-K predicted v_hat)
  3. topk_pure          : Pure Top-K predicted v_hat (0% explore)
  4. kcenter            : 15% Explore + 85% K-Center farthest-point greedy in hidden space
  5. fl_unweighted      : 15% Explore + 85% Unweighted Facility Location sum_i max_{j in S} s_ij
  6. fl_hybrid_a05      : 15% Explore + 85% alpha*v_tilde + (1-alpha)*F_tilde(S) (alpha=0.5)
  7. fl_val_weighted    : 15% Explore + 85% Value-Weighted FL sum_i v_hat_i * max_{j in S} s_ij
  8. fl_val_w_pure      : Pure Value-Weighted FL (0% explore)
  9. oracle_topk        : Ground-truth Top-30% true v

Reports Value Capture %, Mean Selected Teacher Entropy H_T, % fail_late selected,
Hidden FL Coverage, Value-Weighted FL Coverage, Selected NN Redundancy, 16-Cluster Hit%,
Temporal Gap, Contiguous Run Length, and Early/Mid/Late Selection Lift.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from analyze_loto_bank_coverage import _eval_mask, _fit_ridge, _kmeans_labels, _pred_ridge


def _greedy_kcenter(S: np.ndarray, k: int, init_mask: np.ndarray) -> np.ndarray:
    N = S.shape[0]
    mask = init_mask.copy()
    if mask.any():
        max_sim = S[:, mask].max(axis=1)
    else:
        # Start from medoid
        first = int(S.mean(axis=1).argmax())
        mask[first] = True
        max_sim = S[:, first].copy()
    while int(mask.sum()) < k:
        cand = np.where(mask, np.inf, max_sim)
        nxt = int(np.argmin(cand))
        mask[nxt] = True
        np.maximum(max_sim, S[:, nxt], out=max_sim)
    return mask


def _greedy_fl(S: np.ndarray, weights: np.ndarray, k: int, init_mask: np.ndarray, linear_bonus: np.ndarray = None) -> np.ndarray:
    """Exact vectorized greedy maximization of F(S) = sum_i w_i * max_{j in S} S_ij + sum_{j in S} linear_bonus_j."""
    N = S.shape[0]
    mask = init_mask.copy()
    cur_max = S[:, mask].max(axis=1) if mask.any() else np.zeros(N, dtype=np.float32)
    w = weights.astype(np.float32)
    lb = linear_bonus.astype(np.float32) if linear_bonus is not None else None
    while int(mask.sum()) < k:
        # Marginal gain for every candidate j: sum_i w_i * max(0, S_ij - cur_max_i)
        diff = np.maximum(0.0, S - cur_max[:, None])
        gains = w @ diff
        if lb is not None:
            gains = gains + lb
        gains[mask] = -1e30
        nxt = int(np.argmax(gains))
        mask[nxt] = True
        np.maximum(cur_max, S[:, nxt], out=cur_max)
    return mask


def _run_selector(name: str, S: np.ndarray, v_true: np.ndarray, v_hat: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    N = len(v_true)
    k_exp = min(k, max(1, int(round(0.15 * k))))
    if name == 'random':
        m = np.zeros(N, dtype=bool)
        m[rng.choice(N, size=k, replace=False)] = True
        return m
    if name == 'oracle_topk':
        m = np.zeros(N, dtype=bool)
        m[np.argsort(v_true, kind='mergesort')[-k:]] = True
        return m
    if name == 'topk_pure':
        m = np.zeros(N, dtype=bool)
        m[np.argsort(v_hat, kind='mergesort')[-k:]] = True
        return m

    init = np.zeros(N, dtype=bool)
    if name not in ('fl_val_w_pure',):
        init[rng.choice(N, size=k_exp, replace=False)] = True

    if name == 'topk_vsrpo':
        rem = np.flatnonzero(~init)
        init[rem[np.argsort(v_hat[rem], kind='mergesort')[-(k - k_exp):]]] = True
        return init
    if name == 'kcenter':
        return _greedy_kcenter(S, k, init)
    if name == 'fl_unweighted':
        return _greedy_fl(S, np.ones(N, dtype=np.float32), k, init)
    if name == 'fl_hybrid_a05':
        # Scale-normalize both terms so total value sum and total FL gain have matched scale
        v_norm = np.maximum(v_hat, 0.0)
        v_scale = max(float(np.sort(v_norm)[-k:].sum()), 1e-8)
        fl_scale = max(float(N), 1.0)
        return _greedy_fl(S, np.full(N, 0.5 / fl_scale, dtype=np.float32), k, init, linear_bonus=(0.5 / v_scale) * v_norm)
    if name in ('fl_val_weighted', 'fl_val_w_pure'):
        w = np.maximum(v_hat, 0.0).astype(np.float32)
        return _greedy_fl(S, w, k, init)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--budget-frac', type=float, default=0.30)
    args = ap.parse_args()

    cdir = Path(args.cache_dir)
    methods = ['random', 'topk_vsrpo', 'topk_pure', 'kcenter', 'fl_unweighted', 'fl_hybrid_a05', 'fl_val_weighted', 'fl_val_w_pure', 'oracle_topk']
    out = {'protocol': 'Offline selector comparison on val [30..39] 640-state caches (within-task Ridge trained on train [0..29]); test [40..49] untouched', 'budget_frac': args.budget_frac, 'tasks': {}}

    for tid in (2, 3, 6, 9):
        tr = np.load(cdir / f'loto_train_T{tid}_inits0_29.npz', allow_pickle=False)
        va = np.load(cdir / f'loto_val_T{tid}_inits30_39.npz', allow_pickle=False)
        X_tr = np.concatenate([tr['hidden'].astype(np.float64), tr['stats14'].astype(np.float64)], axis=1)
        X_va = np.concatenate([va['hidden'].astype(np.float64), va['stats14'].astype(np.float64)], axis=1)
        m_h = _fit_ridge(X_tr, tr['ht'].astype(np.float64), alpha=5000.0)
        m_d = _fit_ridge(X_tr, np.log1p(np.maximum(tr['rkl'].astype(np.float64), 0.0)), alpha=5000.0)
        ht_hat = _pred_ridge(X_va, m_h)
        ld_hat = _pred_ridge(X_va, m_d)
        v_hat = np.maximum(0.0, np.expm1(np.clip(ld_hat, -5.0, 10.0))) * np.exp(-np.clip(ht_hat, 0.0, 20.0))

        H_va = va['hidden'].astype(np.float32)
        Hn = H_va / np.maximum(np.linalg.norm(H_va, axis=1, keepdims=True), 1e-8)
        S = np.maximum(0.0, Hn @ Hn.T)
        cl = _kmeans_labels(Hn, k=16, seed=42 + tid)
        N = len(va['v'])
        k = max(1, int(round(args.budget_frac * N)))
        v_true = va['v'].astype(np.float64)
        ht_true = va['ht'].astype(np.float64)
        is_fail_late = (va['traj_succs'] < 0.5) & (va['stage_ids'] == 2)

        t_res = {}
        for m in methods:
            n_reps = 10 if m not in ('topk_pure', 'fl_val_w_pure', 'oracle_topk') else 1
            reps = []
            for rep in range(n_reps):
                rng = np.random.default_rng(2026 + 37 * tid + rep)
                msk = _run_selector(m, S, v_true, v_hat, k, rng)
                ev = _eval_mask(msk, Hn, cl, v_true, va['traj_succs'], va['stage_ids'])
                # Extra critical metrics: mean H_T of selected, % fail_late selected, and true value-weighted FL coverage
                ev['sel_mean_ht'] = round(float(ht_true[msk].mean()), 3)
                ev['sel_fail_late_pct'] = round(100.0 * float(is_fail_late[msk].mean()), 2)
                v_fl_cov = float((v_true * S[:, msk].max(axis=1)).sum() / max(v_true.sum(), 1e-12))
                ev['true_v_fl_cov'] = round(v_fl_cov, 4)
                reps.append(ev)
            if n_reps == 1:
                t_res[m] = reps[0]
            else:
                agg = {}
                for kk in reps[0]:
                    if kk == 'stage_lift':
                        agg[kk] = {st: {sk: round(float(np.mean([r[kk][st][sk] for r in reps])), 3) for sk in reps[0][kk][st]} for st in reps[0][kk]}
                    else:
                        vals = [r[kk] for r in reps if r[kk] is not None]
                        agg[kk] = round(float(np.mean(vals)), 4) if vals else None
                t_res[m] = agg
        out['tasks'][f'T{tid}'] = t_res

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'SAVED -> {args.out_json}')
    for tk, td in out['tasks'].items():
        print(f'\n=== {tk} OFFLINE SELECTOR COMPARISON (B=30%, val 640 states) ===')
        print(f"{'Selector':16s} | {'ValCap%':7s} | {'meanHT':6s} | {'FailL%':6s} | {'FL_Cov':6s} | {'vFLCov':6s} | {'NN_Red':6s} | {'Cl16%':6s} | {'Gap':5s} | {'RunL':5s} | {'Lift(E/M/L)'}")
        for m, d in td.items():
            sl = d['stage_lift']
            ls = f"{sl['early']['lift']:.2f}/{sl['mid']['lift']:.2f}/{sl['late']['lift']:.2f}"
            print(f"{m:16s} | {d['value_capture_pct']:6.1f}% | {d['sel_mean_ht']:6.3f} | {d['sel_fail_late_pct']:5.1f}% | {d['hidden_fl_cov_cos']:.4f} | {d['true_v_fl_cov']:.4f} | {d['hidden_sel_nn_cos']:.4f} | {d['cluster16_hit_pct']:5.1f}% | {d['mean_temporal_gap']:5.2f} | {d['mean_run_len']:5.2f} | {ls}")


if __name__ == '__main__':
    main()
