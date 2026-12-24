import json
import pathlib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

BASE = pathlib.Path(r'<LOCAL_PATH>

ALPHAS = np.logspace(-1, 6, 29)  # 0.1 .. 1e6, selected strictly inside each training fold


def fit_predict_log1p_ht(X_tr, ht_tr, inits_tr, X_te):
    """Select alpha strictly inside outer training fold via inner GroupKFold by init_id."""
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import Ridge

    y_tr = np.log1p(np.clip(ht_tr, 0.0, None))
    n_uniq = len(set(inits_tr.tolist()))
    n_inner = min(4, n_uniq)
    igkf = GroupKFold(n_splits=n_inner)
    inner_splits = list(igkf.split(X_tr, y_tr, groups=inits_tr))

    # Pre-standardize inside each inner split to avoid any scaling leakage
    best_alpha, best_mse = float(ALPHAS[0]), float('inf')
    pre = []
    for itr, iva in inner_splits:
        sc_i = StandardScaler()
        pre.append((sc_i.fit_transform(X_tr[itr]), y_tr[itr], sc_i.transform(X_tr[iva]), y_tr[iva]))

    for a in ALPHAS:
        mses = []
        for Xi_tr, yi_tr, Xi_va, yi_va in pre:
            m = Ridge(alpha=float(a))
            m.fit(Xi_tr, yi_tr)
            pred = m.predict(Xi_va)
            mses.append(float(np.mean((pred - yi_va) ** 2)))
        mean_mse = float(np.mean(mses))
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = float(a)

    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr)
    Xte = sc.transform(X_te)
    model = Ridge(alpha=best_alpha)
    model.fit(Xtr, y_tr)
    pred_log = model.predict(Xte)
    pred_ht = np.expm1(np.clip(pred_log, 0.0, 20.0))
    return pred_ht, pred_log, best_alpha


def collect_same_init_pairs(inits, t0_steps, labels, max_dt=40):
    pairs = []
    uniq = sorted(set(inits.tolist()))
    for ini in uniq:
        idx = np.where(inits == ini)[0]
        pos = [i for i in idx if labels[i] == 1]
        neg = [i for i in idx if labels[i] == 0]
        for p in pos:
            for n in neg:
                if abs(int(t0_steps[p]) - int(t0_steps[n])) <= max_dt:
                    pairs.append((int(ini), int(p), int(n)))
    return pairs


def pair_acc_from_scores(scores, pairs):
    if not pairs:
        return float('nan'), 0.0, 0
    wins = 0.0
    for _, p, n in pairs:
        if scores[p] > scores[n]:
            wins += 1.0
        elif scores[p] == scores[n]:
            wins += 0.5
    return wins / len(pairs), wins, len(pairs)


def cluster_bootstrap_ci(items_by_cluster, n_boot=10000, seed=20261225):
    """
    items_by_cluster: list of (cluster_key, list of pair_outcomes in {0.0, 0.5, 1.0})
    Returns point_est, ci_lo, ci_hi, n_pairs, n_clusters
    """
    rng = np.random.default_rng(seed)
    clusters = [np.asarray(v, dtype=np.float64) for _, v in items_by_cluster if len(v) > 0]
    n_c = len(clusters)
    all_vals = np.concatenate(clusters)
    pt = float(all_vals.mean())
    lens = np.array([len(c) for c in clusters], dtype=np.float64)
    sums = np.array([c.sum() for c in clusters], dtype=np.float64)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        boot[b] = sums[draw].sum() / lens[draw].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return pt, float(lo), float(hi), int(len(all_vals)), n_c


def cluster_bootstrap_diff_ci(diff_by_cluster, n_boot=10000, seed=20261225):
    """Paired bootstrap of (acc_A - acc_B) clustered by (task, init)."""
    rng = np.random.default_rng(seed)
    clusters = [np.asarray(v, dtype=np.float64) for _, v in diff_by_cluster if len(v) > 0]
    n_c = len(clusters)
    all_vals = np.concatenate(clusters)
    pt = float(all_vals.mean())
    lens = np.array([len(c) for c in clusters], dtype=np.float64)
    sums = np.array([c.sum() for c in clusters], dtype=np.float64)
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        boot[b] = sums[draw].sum() / lens[draw].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_gt0 = float((boot > 0).mean())
    return pt, float(lo), float(hi), p_gt0


def main():
    report = {
        "protocol": "Gate-1 Part A: Standardized [h, s14] -> log1p(H_T), 5-fold cross-init CV (RidgeCV inside train fold only), same-init |dt0|<=40 pairwise accuracy (V_T_300>0 and V_T_rem>0) with cluster-by-init bootstrap 95% CI, plus absolute t0_step baseline.",
        "max_dt": 40,
        "alphas_grid": [float(ALPHAS[0]), float(ALPHAS[-1]), len(ALPHAS)],
        "per_task": {},
        "pooled": {},
        "oof_predictions": {},
    }

    # For pooled cluster bootstrap, cluster key = (task_id, init_id)
    pooled_clusters_300 = {k: [] for k in ('pred_neg_ht', 'pred_neg_ht_h_only', 'oracle_neg_ht', 'neg_t0_step', 'neg_rel_pos')}
    pooled_clusters_rem = {k: [] for k in ('pred_neg_ht', 'pred_neg_ht_h_only', 'oracle_neg_ht', 'neg_t0_step', 'neg_rel_pos')}
    pooled_diff_300 = []  # pred_neg_ht - neg_t0_step
    pooled_diff_rem = []

    # Also check strictly inside 128..320 window!
    pooled_win_clusters_300 = {k: [] for k in ('pred_neg_ht', 'oracle_neg_ht', 'neg_t0_step')}
    pooled_win_diff_300 = []

    for tid in (2, 6, 9):
        j = json.load(open(BASE / f'takeover_recoverability_T{tid}.json', encoding='utf-8'))
        z = np.load(BASE / f'takeover_recoverability_T{tid}.npz')

        H = z['hidden'].astype(np.float64)
        S14 = z['stats14'].astype(np.float64)
        X_hs = np.hstack([H, S14])
        inits = z['inits'].astype(int)
        rel_pos = z['rel_pos'].astype(np.float64)
        ht_true = z['ht_true'].astype(np.float64)
        vt_rem = z['vt_rem'].astype(np.float64)
        vt_300 = z['vt_300'].astype(np.float64)
        t0_steps = np.array([int(ps['t0_step']) for ps in j['per_state']], dtype=int)
        y_300 = (vt_300 > 0).astype(int)
        y_rem = (vt_rem > 0).astype(int)

        # Exact same 5-fold GroupKFold split as probe_takeover_recoverability.py!
        # Let's verify exact fold split matches GroupKFold(n_splits=5) or sorted pairs.
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=5)
        oof_ht = np.zeros(len(inits), dtype=np.float64)
        oof_log_ht = np.zeros(len(inits), dtype=np.float64)
        oof_ht_h_only = np.zeros(len(inits), dtype=np.float64)
        fold_alphas = []
        fold_ids = np.zeros(len(inits), dtype=int)

        for fi, (tr, te) in enumerate(gkf.split(X_hs, y_300, groups=inits)):
            # Double-check zero init overlap!
            assert len(set(inits[tr].tolist()) & set(inits[te].tolist())) == 0
            p_ht, p_log, alpha = fit_predict_log1p_ht(X_hs[tr], ht_true[tr], inits[tr], X_hs[te])
            p_ht_h, _, _ = fit_predict_log1p_ht(H[tr], ht_true[tr], inits[tr], H[te])
            oof_ht[te] = p_ht
            oof_log_ht[te] = p_log
            oof_ht_h_only[te] = p_ht_h
            fold_alphas.append(alpha)
            fold_ids[te] = fi

        scores_map = {
            'pred_neg_ht': -oof_ht,
            'pred_neg_ht_h_only': -oof_ht_h_only,
            'oracle_neg_ht': -ht_true,
            'neg_t0_step': -t0_steps.astype(np.float64),
            'neg_rel_pos': -rel_pos,
        }

        # Overall AUC_rem & AUC_300
        overall = {}
        for k, sc in scores_map.items():
            overall[k] = {
                'auc_rem': round(float(roc_auc_score(y_rem, sc)), 4),
                'auc_300': round(float(roc_auc_score(y_300, sc)), 4),
            }

        # Windowed AUC (V_T_300 > 0) for <128, 128-320, >=320
        windows = {}
        for wname, mask in [
            ('lt128', t0_steps < 128),
            ('128_320', (t0_steps >= 128) & (t0_steps <= 320)),
            ('ge320', t0_steps > 320),
            ('ge320_incl', t0_steps >= 320),
        ]:
            ym = y_300[mask]
            w_d = {'n': int(mask.sum()), 'n_pos_300': int(ym.sum()), 'n_neg_300': int((ym == 0).sum())}
            if len(np.unique(ym)) == 2:
                for k in ('pred_neg_ht', 'oracle_neg_ht', 'neg_t0_step'):
                    w_d[f'auc300_{k}'] = round(float(roc_auc_score(ym, scores_map[k][mask])), 4)
            else:
                for k in ('pred_neg_ht', 'oracle_neg_ht', 'neg_t0_step'):
                    w_d[f'auc300_{k}'] = None
            # Trigger rates at H_T > 2.0 inside 128..320
            if wname == '128_320':
                for tag, hvals in [('pred_ht', oof_ht[mask]), ('true_ht', ht_true[mask])]:
                    trig = hvals > 2.0
                    n_dead = int((ym == 0).sum())
                    n_alive = int((ym == 1).sum())
                    w_d[f'{tag}_gt2_dead_recall'] = round(float((trig & (ym == 0)).sum() / n_dead), 4) if n_dead else None
                    w_d[f'{tag}_gt2_alive_false_kill'] = round(float((trig & (ym == 1)).sum() / n_alive), 4) if n_alive else None
            windows[wname] = w_d

        # Same-init |dt0|<=40 pairs
        pairs_300 = collect_same_init_pairs(inits, t0_steps, y_300, max_dt=40)
        pairs_rem = collect_same_init_pairs(inits, t0_steps, y_rem, max_dt=40)

        # Also check pairs where BOTH states are in [128, 320]
        pairs_300_win = [(ini, p, n) for (ini, p, n) in pairs_300
                         if (128 <= t0_steps[p] <= 320) and (128 <= t0_steps[n] <= 320)]

        # Cluster outcomes by init for task & pooled
        task_pair_300 = {}
        task_pair_rem = {}
        uniq_inits = sorted(set(inits.tolist()))

        for k, sc in scores_map.items():
            # 300
            acc3, w3, n3 = pair_acc_from_scores(sc, pairs_300)
            task_pair_300[k] = {'acc': round(acc3, 4) if n3 else None, 'wins': w3, 'n_pairs': n3}
            for ini in uniq_inits:
                sub = [(i0, p, n) for (i0, p, n) in pairs_300 if i0 == ini]
                if sub:
                    outs = [1.0 if sc[p] > sc[n] else (0.5 if sc[p] == sc[n] else 0.0) for (_, p, n) in sub]
                    pooled_clusters_300[k].append((f'T{tid}_i{ini}', outs))
            # rem
            accr, wr, nr = pair_acc_from_scores(sc, pairs_rem)
            task_pair_rem[k] = {'acc': round(accr, 4) if nr else None, 'wins': wr, 'n_pairs': nr}
            for ini in uniq_inits:
                sub = [(i0, p, n) for (i0, p, n) in pairs_rem if i0 == ini]
                if sub:
                    outs = [1.0 if sc[p] > sc[n] else (0.5 if sc[p] == sc[n] else 0.0) for (_, p, n) in sub]
                    pooled_clusters_rem[k].append((f'T{tid}_i{ini}', outs))

        # Paired differences (pred_neg_ht - neg_t0_step) per cluster
        for ini in uniq_inits:
            sub3 = [(i0, p, n) for (i0, p, n) in pairs_300 if i0 == ini]
            if sub3:
                sc_p = scores_map['pred_neg_ht']
                sc_t = scores_map['neg_t0_step']
                diffs = [
                    (1.0 if sc_p[p] > sc_p[n] else (0.5 if sc_p[p] == sc_p[n] else 0.0))
                    - (1.0 if sc_t[p] > sc_t[n] else (0.5 if sc_t[p] == sc_t[n] else 0.0))
                    for (_, p, n) in sub3
                ]
                pooled_diff_300.append((f'T{tid}_i{ini}', diffs))
            subr = [(i0, p, n) for (i0, p, n) in pairs_rem if i0 == ini]
            if subr:
                sc_p = scores_map['pred_neg_ht']
                sc_t = scores_map['neg_t0_step']
                diffs = [
                    (1.0 if sc_p[p] > sc_p[n] else (0.5 if sc_p[p] == sc_p[n] else 0.0))
                    - (1.0 if sc_t[p] > sc_t[n] else (0.5 if sc_t[p] == sc_t[n] else 0.0))
                    for (_, p, n) in subr
                ]
                pooled_diff_rem.append((f'T{tid}_i{ini}', diffs))
            subw = [(i0, p, n) for (i0, p, n) in pairs_300_win if i0 == ini]
            if subw:
                for k in ('pred_neg_ht', 'oracle_neg_ht', 'neg_t0_step'):
                    sc = scores_map[k]
                    outs = [1.0 if sc[p] > sc[n] else (0.5 if sc[p] == sc[n] else 0.0) for (_, p, n) in subw]
                    pooled_win_clusters_300[k].append((f'T{tid}_i{ini}', outs))
                sc_p = scores_map['pred_neg_ht']
                sc_t = scores_map['neg_t0_step']
                diffs = [
                    (1.0 if sc_p[p] > sc_p[n] else (0.5 if sc_p[p] == sc_p[n] else 0.0))
                    - (1.0 if sc_t[p] > sc_t[n] else (0.5 if sc_t[p] == sc_t[n] else 0.0))
                    for (_, p, n) in subw
                ]
                pooled_win_diff_300.append((f'T{tid}_i{ini}', diffs))

        from scipy.stats import spearmanr
        sp_ht = float(spearmanr(oof_ht, ht_true).statistic)
        mae_ht = float(np.abs(oof_ht - ht_true).mean())

        report['per_task'][f'T{tid}'] = {
            'fold_alphas': fold_alphas,
            'oof_ht_spearman': round(sp_ht, 4),
            'oof_ht_mae': round(mae_ht, 4),
            'overall_auc': overall,
            'windows_300': windows,
            'same_init_dt40_V300': task_pair_300,
            'same_init_dt40_Vrem': task_pair_rem,
            'same_init_dt40_win128_320_V300': {
                k: {'acc': round(pair_acc_from_scores(scores_map[k], pairs_300_win)[0], 4) if pairs_300_win else None,
                    'n_pairs': len(pairs_300_win)}
                for k in ('pred_neg_ht', 'oracle_neg_ht', 'neg_t0_step')
            },
        }

        report['oof_predictions'][f'T{tid}'] = [
            {
                'idx': int(ps['idx']),
                'init_id': int(ps['init_id']),
                'fold': int(fold_ids[i]),
                'stratum': ps['stratum'],
                't0_step': int(ps['t0_step']),
                'rel_pos': float(ps['rel_pos']),
                'H_tea': float(ht_true[i]),
                'oof_pred_H_tea_hs': round(float(oof_ht[i]), 5),
                'oof_pred_log1p_H_tea_hs': round(float(oof_log_ht[i]), 5),
                'oof_pred_H_tea_h_only': round(float(oof_ht_h_only[i]), 5),
                'V_T_rem': float(vt_rem[i]),
                'V_T_300': float(vt_300[i]),
            }
            for i, ps in enumerate(j['per_state'])
        ]

    # Pooled summaries with cluster-by-init bootstrap 95% CI
    for label_name, cl_dict, diff_list in [
        ('V_T_300_gt0', pooled_clusters_300, pooled_diff_300),
        ('V_T_rem_gt0', pooled_clusters_rem, pooled_diff_rem),
    ]:
        res = {}
        for k, cl in cl_dict.items():
            pt, lo, hi, n_p, n_c = cluster_bootstrap_ci(cl)
            res[k] = {'acc': round(pt, 4), 'ci95': [round(lo, 4), round(hi, 4)], 'n_pairs': n_p, 'n_init_clusters': n_c}
        dpt, dlo, dhi, pgt0 = cluster_bootstrap_diff_ci(diff_list)
        res['diff_pred_minus_t0_step'] = {
            'delta': round(dpt, 4),
            'ci95': [round(dlo, 4), round(dhi, 4)],
            'p_boot_gt0': round(pgt0, 4),
        }
        report['pooled'][label_name] = res

    # Also pooled within 128..320 window!
    win_res = {}
    for k, cl in pooled_win_clusters_300.items():
        pt, lo, hi, n_p, n_c = cluster_bootstrap_ci(cl)
        win_res[k] = {'acc': round(pt, 4), 'ci95': [round(lo, 4), round(hi, 4)], 'n_pairs': n_p, 'n_init_clusters': n_c}
    dpt, dlo, dhi, pgt0 = cluster_bootstrap_diff_ci(pooled_win_diff_300)
    win_res['diff_pred_minus_t0_step'] = {
        'delta': round(dpt, 4),
        'ci95': [round(dlo, 4), round(dhi, 4)],
        'p_boot_gt0': round(pgt0, 4),
    }
    report['pooled']['win128_320_V_T_300_gt0'] = win_res

    out_path = BASE / 'repop_gate1_partA_oof.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(f'SAVED -> {out_path}\n')

    # Print crisp console summary
    print('=== OVERALL 5-FOLD CROSS-INIT AUC (AUC_rem / AUC_300) ===')
    for tid in (2, 6, 9):
        pt = report['per_task'][f'T{tid}']
        o = pt['overall_auc']
        print(f"T{tid} (alphas={pt['fold_alphas']}, sp={pt['oof_ht_spearman']}, mae={pt['oof_ht_mae']}):")
        for k in ('pred_neg_ht', 'pred_neg_ht_h_only', 'oracle_neg_ht', 'neg_t0_step', 'neg_rel_pos'):
            print(f"  {k:20s}: AUC_rem={o[k]['auc_rem']:.4f} | AUC_300={o[k]['auc_300']:.4f}")

    print('\n=== WINDOWED AUC_300 (128-320 trigger check) ===')
    for tid in (2, 6, 9):
        w = report['per_task'][f'T{tid}']['windows_300']
        print(f"T{tid}:")
        for wn in ('lt128', '128_320', 'ge320'):
            d = w[wn]
            extra = ''
            if wn == '128_320':
                extra = f" | pred>2 deadRec={d['pred_ht_gt2_dead_recall']} falseKill={d['pred_ht_gt2_alive_false_kill']} | true>2 deadRec={d['true_ht_gt2_dead_recall']} falseKill={d['true_ht_gt2_alive_false_kill']}"
            print(f"  {wn:8s} (n={d['n']:2d}, pos={d['n_pos_300']:2d}, neg={d['n_neg_300']:2d}): pred={d['auc300_pred_neg_ht']} true={d['auc300_oracle_neg_ht']} t0={d['auc300_neg_t0_step']}{extra}")

    print('\n=== SAME-INIT |dt0|<=40 PAIRWISE ACCURACY (PRIMARY: V_T_300 > 0) ===')
    for tid in (2, 6, 9):
        p3 = report['per_task'][f'T{tid}']['same_init_dt40_V300']
        print(f"T{tid} (n_pairs={p3['pred_neg_ht']['n_pairs']}): pred_hs={p3['pred_neg_ht']['acc']} | pred_h={p3['pred_neg_ht_h_only']['acc']} | oracle={p3['oracle_neg_ht']['acc']} | abs_t0={p3['neg_t0_step']['acc']} | rel_pos={p3['neg_rel_pos']['acc']}")

    print('\n--- POOLED 3-TASK (Clustered-by-Init Bootstrap 95% CI) ---')
    for lbl in ('V_T_300_gt0', 'V_T_rem_gt0', 'win128_320_V_T_300_gt0'):
        print(f'\n[{lbl}]')
        for k, v in report['pooled'][lbl].items():
            if 'delta' in v:
                print(f"  {k:26s}: delta={v['delta']:+.4f}  95% CI={v['ci95']}  P(delta>0)={v['p_boot_gt0']:.4f}")
            else:
                print(f"  {k:26s}: acc={v['acc']:.4f}  95% CI={v['ci95']}  (n_pairs={v['n_pairs']}, clusters={v['n_init_clusters']})")


if __name__ == '__main__':
    main()
