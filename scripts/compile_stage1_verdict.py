"""Reproducible Stage-1 & Baseline Verdict Compiler for VLA-SRPO / V-SRPO.

Reads strictly from repository-relative raw logs and JSON files under `results/`:
  - Identifies every model ONLY by its internal JSON model key and checkpoint path (never by filename or GPU index).
  - Computes R21-30 rollout SR and 30-round efficiency metrics directly from raw `metrics.jsonl`.
  - Computes exact paired McNemar tests (matched by `(init_id, rep)`) and 10-init clustered paired
    bootstrap 95% CIs (10,000 resamples across val inits `[30..39]`), reporting `T=0.0`, `T=1.6`, and pooled `n=40` separately.
  - Summarizes the offline 5-fold unseen-init within-stratum router probe ablations.

Usage (CPU-only, from repository root):
    python scripts/compile_stage1_verdict.py
"""
import csv
import json
import pathlib
import numpy as np
from scipy.stats import binomtest

REPO = pathlib.Path(__file__).resolve().parents[1]
RESULTS = REPO / 'results'
D640 = RESULTS / 'diag_640'
S1_ROOT = RESULTS / 'stage1_vsrpo_b30'
EV_S17 = S1_ROOT / 'eval_s17'
STRATA = ('succ_early', 'succ_mid', 'succ_late', 'fail_early', 'fail_mid', 'fail_late')


def summarize_metrics_jsonl(run_dir: pathlib.Path) -> dict:
    mpath = run_dir / 'metrics.jsonl'
    if not mpath.exists():
        return {'status': 'missing'}
    recs = [json.loads(ln) for ln in mpath.read_text(encoding='utf-8').splitlines() if ln.strip()]
    if not recs:
        return {'status': 'empty'}
    last = recs[-1]
    n_rounds = len(recs)

    def _roll_sr(slice_recs):
        if not slice_recs:
            return None, 0, 0
        ok = sum(int(r['n_succ']) for r in slice_recs)
        tot = sum(int(r['n_trajs']) for r in slice_recs)
        return (ok / tot if tot > 0 else None), ok, tot

    r_all, ok_all, n_all = _roll_sr(recs)
    r_1_10, _, _ = _roll_sr(recs[:10])
    r_11_20, _, _ = _roll_sr(recs[10:20])
    r_21_30, ok_21_30, n_21_30 = _roll_sr(recs[20:30])

    st0s = [r['step0_ratio_max_err'] for r in recs if r.get('step0_ratio_max_err') is not None]
    max_st0 = float(max(st0s)) if st0s else None

    active_rd = [
        r.get('router_diag') or {}
        for r in recs
        if r['round'] >= 3 and (r.get('router_diag') or {}).get('probe_spearman_v') is not None
    ]

    def _mean_key(dlist, k):
        vals = [d[k] for d in dlist if d.get(k) is not None]
        return float(np.mean(vals)) if vals else None

    q_tot, t_tot = {}, {}
    for r in recs:
        for k, v in (r.get('q_strata') or {}).items():
            q_tot[k] = q_tot.get(k, 0) + int(v)
        for k, v in (r.get('train_strata') or r.get('q_strata') or {}).items():
            t_tot[k] = t_tot.get(k, 0) + int(v)
    t_sum = max(sum(t_tot.values()), 1)
    t_pct = {k: round(100.0 * v / t_sum, 1) for k, v in sorted(t_tot.items())}

    return {
        'rounds': n_rounds,
        'mode': last['mode'],
        'max_st0': max_st0,
        'roll_all': r_all,
        'roll_r1_10': r_1_10,
        'roll_r11_20': r_11_20,
        'roll_r21_30': r_21_30,
        'roll_r21_30_ok': ok_21_30,
        'roll_r21_30_n': n_21_30,
        'cum_teacher_chunks': last['cum_teacher_chunks'],
        'cum_train_opd_chunks': last.get('cum_train_opd_chunks', last['cum_teacher_chunks']),
        'cum_total_chunks': last['cum_total_chunks'],
        'cum_teacher_saving_pct': last['cum_teacher_saving_pct'],
        'cum_train_opd_frac': last.get('cum_train_opd_frac', last['cum_teacher_chunks'] / max(last['cum_total_chunks'], 1)),
        'cum_teacher_gpu_sec': last['cum_teacher_gpu_sec'],
        'cum_router_sec': last.get('cum_router_sec', 0.0),
        'cum_e2e_wall_sec': last.get('cum_e2e_wall_sec', sum(r.get('round_wall_sec', 0.0) for r in recs)),
        'router_active_rounds': len(active_rd),
        'probe_spearman_v': _mean_key(active_rd, 'probe_spearman_v'),
        'probe_spearman_ht': _mean_key(active_rd, 'probe_spearman_ht'),
        'probe_r2_ht': _mean_key(active_rd, 'probe_r2_ht'),
        'probe_spearman_log_rkl': _mean_key(active_rd, 'probe_spearman_log_rkl'),
        'probe_topB_capture_pct': _mean_key(active_rd, 'probe_topB_capture_pct'),
        'probe_topB_lift_vs_rand': _mean_key(active_rd, 'probe_topB_lift_vs_rand'),
        'exploit_vs_explore_v_ratio': _mean_key(active_rd, 'exploit_vs_explore_v_ratio'),
        'train_strata_pct': t_pct,
    }


def index_s17_models(dirs):
    """Discover all same-hardware S17 RTX 4090 evaluated models strictly by internal JSON key."""
    idx = {}
    for d in dirs:
        if not d.exists():
            continue
        for jp in sorted(d.glob('diag_report*.json')):
            if '_s17_' not in jp.name:
                continue
            data = json.loads(jp.read_text(encoding='utf-8'))
            for mk, m in data.get('models', {}).items():
                if not isinstance(m, dict) or 'bank_7dim' not in m:
                    continue
                idx[mk] = (jp, m)
    return idx


def parse_s17_model(mk: str, jp: pathlib.Path, m: dict, expected_path_sub: str = ''):
    path_str = m.get('path', '')
    if expected_path_sub:
        assert expected_path_sub in path_str, (
            f'Checkpoint path mismatch for {mk} in {jp.name}: {path_str!r} missing {expected_path_sub!r}'
        )
    b16 = m['bank_7dim']['T1.6']
    ba = b16['all']
    s0 = m['subtask_T0.0']
    s16 = m['subtask_T1.6']
    n0 = len(s0['episodes'])
    ok0 = sum(1 for e in s0['episodes'] if e['full_success'])
    n16 = len(s16['episodes'])
    ok16 = sum(1 for e in s16['episodes'] if e['full_success'])
    pool_ok = ok0 + ok16
    pool_n = n0 + n16
    strata = {st: round(b16[st]['overall_rkl'], 4) for st in STRATA if st in b16}
    ep_t0 = {(int(e['init_id']), int(e['rep'])): int(bool(e['full_success'])) for e in s0['episodes']}
    ep_t16 = {(int(e['init_id']), int(e['rep'])): int(bool(e['full_success'])) for e in s16['episodes']}
    return {
        'key': mk,
        'json': jp.name,
        'path': path_str,
        't0_ok': ok0, 't0_n': n0, 't0_sr': 100.0 * ok0 / n0,
        't16_ok': ok16, 't16_n': n16, 't16_sr': 100.0 * ok16 / n16,
        'pool_ok': pool_ok, 'pool_n': pool_n, 'pool_sr': 100.0 * pool_ok / pool_n,
        't16_grasp': 100.0 * s16['rates']['moka_grasped'],
        't16_lift': 100.0 * s16['rates']['moka_lifted'],
        'rkl_640': ba['overall_rkl'],
        'fkl_640': ba['overall_fkl'],
        'am_640': 100.0 * ba['overall_argmax_match'],
        'grip_bin': 100.0 * ba['per_dim']['Gripper']['grip_bin_match'],
        'strata_rkl': strata,
        'ep_t0': ep_t0,
        'ep_t16': ep_t16,
    }


def paired_stats(a: dict, b: dict, mode: str = 'pool', n_boot: int = 10000, seed: int = 2026):
    """Exact paired McNemar (matched `(init_id, rep)`) + init-clustered paired bootstrap 95% CI."""
    if mode == 't0':
        keys = sorted(set(a['ep_t0']) & set(b['ep_t0']))
        pairs = [(k[0], a['ep_t0'][k], b['ep_t0'][k]) for k in keys]
    elif mode == 't16':
        keys = sorted(set(a['ep_t16']) & set(b['ep_t16']))
        pairs = [(k[0], a['ep_t16'][k], b['ep_t16'][k]) for k in keys]
    else:
        k0 = sorted(set(a['ep_t0']) & set(b['ep_t0']))
        k16 = sorted(set(a['ep_t16']) & set(b['ep_t16']))
        pairs = [(k[0], a['ep_t0'][k], b['ep_t0'][k]) for k in k0] + [(k[0], a['ep_t16'][k], b['ep_t16'][k]) for k in k16]

    n10 = sum(1 for _, xa, xb in pairs if xa == 1 and xb == 0)
    n01 = sum(1 for _, xa, xb in pairs if xa == 0 and xb == 1)
    p_mcnemar_2s = float(binomtest(n10, n10 + n01, 0.5, alternative='two-sided').pvalue) if (n10 + n01) > 0 else 1.0
    p_mcnemar_1s = float(binomtest(n10, n10 + n01, 0.5, alternative='greater').pvalue) if (n10 + n01) > 0 else 1.0

    inits = sorted({i for i, _, _ in pairs})
    by_init_diff = np.array([
        np.mean([xa - xb for ii, xa, xb in pairs if ii == init_id])
        for init_id in inits
    ], dtype=np.float64)
    obs_diff = float(np.mean(by_init_diff)) * 100.0
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(inits), size=(n_boot, len(inits)))
    boot_diffs = by_init_diff[boot_idx].mean(axis=1) * 100.0
    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    p_boot_1s = float(np.mean(boot_diffs <= 0.0))
    return {
        'delta_pp': obs_diff,
        'n10': n10, 'n01': n01,
        'mcnemar_p_1s': p_mcnemar_1s,
        'mcnemar_p_2s': p_mcnemar_2s,
        'cluster_boot_ci95': (ci_lo, ci_hi),
        'cluster_boot_p_1s': p_boot_1s,
    }


def main():
    idx = index_s17_models([D640, EV_S17])

    hist_specs = [
        ('student_r0', '', 'Student R0 (Init)', '0%', None),
        ('teacher', '', 'Frozen Teacher', '—', None),
        ('diag3_s42_full_r30', 'full_exact_rkl', 'Full Exact OPD (s42)', '100%', RESULTS / 'phase2_diag3_exact_rkl/seed42_4090_full_exact_rkl'),
        ('diag3_s42_srpo_r30', 'srpo_exact_rkl', 'Outcome-SRPO (s42)', '~62.2%', RESULTS / 'phase2_diag3_exact_rkl/seed42_4090_srpo_exact_rkl'),
        ('diag4_s42_random65_r30', 'state_random65', 'Random-65% (s42)', '65%', RESULTS / 'phase2_diag4_state_routing/seed42_4090_state_random65'),
        ('diag4_s42_temporal65_r30', 'state_temporal65', 'Temporal-65% (s42)', '65%', RESULTS / 'phase2_diag4_state_routing/seed42_4090_state_temporal65'),
    ]
    s1_specs = [
        ('stage1_oracle_b30_r30', 'oracle_b30', 'Oracle-30% (100%Q)', S1_ROOT / 'T2_s42_oracle_b30'),
        ('stage1_vsrpo_b30_r30', 'vsrpo_b30', 'V-SRPO-30% (Ours)', S1_ROOT / 'T2_s42_vsrpo_b30'),
        ('stage1_temporal_b30_r30', 'temporal_b30', 'Temporal-30%', S1_ROOT / 'T2_s42_temporal_b30'),
        ('stage1_random_b30_r30', 'random_b30', 'Random-30%', S1_ROOT / 'T2_s42_random_b30'),
        ('stage1_antioracle_b30_r30', 'antioracle_b30', 'Anti-Oracle-30% (100%Q)', S1_ROOT / 'T2_s42_antioracle_b30'),
    ]

    print('=== SAME-HARDWARE S17 RTX 4090 UNIFIED n=40 EVALUATION (KEYED BY INTERNAL JSON ID & PATH) ===')
    hdr = f"{'Method':24s} | {'TeaQ':6s} | {'T0(10)':7s} | {'T1.6(30)':10s} | {'Pool(40)':10s} | {'Grasp':6s} | {'Lift':6s} | {'640-RKL':7s} | {'AM%':6s} | {'R21-30 Roll':13s}"
    print(hdr)
    print('-' * len(hdr))
    hist = {}
    for mk, psub, label, budget, rdir in hist_specs:
        jp, m = idx[mk]
        r = parse_s17_model(mk, jp, m, psub)
        hist[label] = r
        if rdir is not None:
            rr = summarize_metrics_jsonl(rdir)
            r21_s = f"{100*rr['roll_r21_30']:5.2f}%({rr['roll_r21_30_ok']:3d})"
            qpct = f"{100.0 - rr['cum_teacher_saving_pct']:5.1f}%"
        else:
            r21_s = '—'
            qpct = budget
        print(f"{label:24s} | {qpct:6s} | {r['t0_sr']:5.1f}%  | {r['t16_sr']:5.1f}%({r['t16_ok']:2d}) | {r['pool_sr']:5.1f}%({r['pool_ok']:2d}) | {r['t16_grasp']:5.1f}% | {r['t16_lift']:5.1f}% | {r['rkl_640']:7.4f} | {r['am_640']:5.2f}% | {r21_s}")
    print('-' * len(hdr))

    s1_eval, s1_run = {}, {}
    for mk, psub, label, rdir in s1_specs:
        r_run = summarize_metrics_jsonl(rdir)
        s1_run[label] = r_run
        jp, m = idx[mk]
        r_ev = parse_s17_model(mk, jp, m, psub)
        s1_eval[label] = r_ev
        qpct = f"{100.0 - r_run['cum_teacher_saving_pct']:5.1f}%"
        r21_s = f"{100*r_run['roll_r21_30']:5.2f}%({r_run['roll_r21_30_ok']:3d})"
        print(f"{label:24s} | {qpct:6s} | {r_ev['t0_sr']:5.1f}%  | {r_ev['t16_sr']:5.1f}%({r_ev['t16_ok']:2d}) | {r_ev['pool_sr']:5.1f}%({r_ev['pool_ok']:2d}) | {r_ev['t16_grasp']:5.1f}% | {r_ev['t16_lift']:5.1f}% | {r_ev['rkl_640']:7.4f} | {r_ev['am_640']:5.2f}% | {r21_s}")

    print('\n=== 30-ROUND TRAINING TELEMETRY & 6-STRATUM BUDGET ALLOCATION ===')
    for _, _, label, _ in s1_specs:
        r = s1_run[label]
        print(f"{label:24s} | st0={r['max_st0']:.5f} | teaQ={r['cum_teacher_chunks']}/{r['cum_total_chunks']} (save={r['cum_teacher_saving_pct']:.2f}%) | tea_s={r['cum_teacher_gpu_sec']:.1f} rtr_s={r['cum_router_sec']:.1f} e2e_s={r['cum_e2e_wall_sec']:.1f}")
        print(f"   train_strata_pct: {r['train_strata_pct']}")

    vr = s1_run['V-SRPO-30% (Ours)']
    print(
        f"\n=== H2 ONLINE UNBIASED 15% EXPLORE PROBE (R3-R30, {vr['router_active_rounds']} active rounds) ===\n"
        f"  spV={vr['probe_spearman_v']:.4f}  spH={vr['probe_spearman_ht']:.4f} (R2={vr['probe_r2_ht']:.4f})  "
        f"spLogRKL={vr['probe_spearman_log_rkl']:.4f}  probe_top30_cap={vr['probe_topB_capture_pct']:.2f}% "
        f"(lift={vr['probe_topB_lift_vs_rand']:.2f}x)  exploit/explore_v={vr['exploit_vs_explore_v_ratio']:.2f}x"
    )

    print('\n=== PAIRED McNEMAR & 10-INIT CLUSTERED PAIRED BOOTSTRAP (10,000 RESAMPLES, seed=2026) ===')
    comparisons = [
        ('H1: Oracle-30% vs Anti-Oracle-30%', s1_eval['Oracle-30% (100%Q)'], s1_eval['Anti-Oracle-30% (100%Q)']),
        ('H3a: V-SRPO-30% vs Random-30%', s1_eval['V-SRPO-30% (Ours)'], s1_eval['Random-30%']),
        ('H3b: V-SRPO-30% vs Outcome-SRPO', s1_eval['V-SRPO-30% (Ours)'], hist['Outcome-SRPO (s42)']),
        ('Gap: Temporal-30% vs Oracle-30%', s1_eval['Temporal-30%'], s1_eval['Oracle-30% (100%Q)']),
        ('Gap: Temporal-30% vs V-SRPO-30%', s1_eval['Temporal-30%'], s1_eval['V-SRPO-30% (Ours)']),
        ('Neg: Anti-Oracle-30% vs Student R0', s1_eval['Anti-Oracle-30% (100%Q)'], hist['Student R0 (Init)']),
    ]
    for cname, ma, mb in comparisons:
        print(f'  {cname}:')
        for mode in ('t0', 't16', 'pool'):
            st = paired_stats(ma, mb, mode=mode)
            lo, hi = st['cluster_boot_ci95']
            print(
                f"    [{mode:4s}] delta={st['delta_pp']:+6.1f} pp | disc(A>B/B>A)={st['n10']:2d}/{st['n01']:2d} | "
                f"McNemar p(1s/2s)={st['mcnemar_p_1s']:.4f}/{st['mcnemar_p_2s']:.4f} | "
                f"cluster-boot 95% CI=[{lo:+5.1f}, {hi:+5.1f}] pp (p_1s={st['cluster_boot_p_1s']:.4f})"
            )

    print('\n=== OFFLINE 5-FOLD UNSEEN-INIT WITHIN-STRATUM ROUTER PROBE ===')
    for fn in ('probe_within_stratum_R0.json', 'probe_within_stratum_vsrpo_R30.json'):
        p = EV_S17 / fn
        if p.exists():
            pd = json.loads(p.read_text(encoding='utf-8'))
            print(f'--- {fn} ---')
            for fk, fv in pd['models'].items():
                ws = {k: round(v['spearman_v'], 3) if v.get('spearman_v') is not None else None for k, v in fv['within_stratum'].items()}
                g = fv['global']
                print(f"  {fk:20s}: spV={g['spearman_v']:.3f} R2_v={g['r2_v']:.3f} spH={g['spearman_ht']:.3f} top30_cap={g['top30_capture_pct']:.1f}% | within={ws}")


if __name__ == '__main__':
    main()
