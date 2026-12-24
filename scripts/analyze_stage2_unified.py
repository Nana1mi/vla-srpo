"""Reproduce Stage-2 cross-task unified n=40 evals (T6 & T9), paired McNemar + 10-init clustered bootstrap,
T6 dual-object physical subtask decomposition, and P0 LOTO cross-task transfer summary directly from repo results/.
"""
import json
import pathlib
import numpy as np
from scipy.stats import binomtest

REPO = pathlib.Path(__file__).resolve().parent.parent
S2 = REPO / 'results' / 'stage2_cross_task'


def _r21_30_rollout(run_dir: pathlib.Path):
    mf = run_dir / 'metrics.jsonl'
    if not mf.exists():
        return None, None
    rows = [json.loads(l) for l in mf.open(encoding='utf-8') if l.strip()]
    r21 = float(np.mean([r['rollout_sr'] for r in rows[20:30]])) if len(rows) >= 30 else None
    q_pct = 100.0 - float(rows[-1]['cum_teacher_saving_pct'])
    return q_pct, r21


def parse_model(m: dict):
    s0, s16 = m['subtask_T0.0'], m['subtask_T1.6']
    ok0 = sum(1 for e in s0['episodes'] if e['full_success'])
    ok16 = sum(1 for e in s16['episodes'] if e['full_success'])
    b16 = m['bank_7dim']['T1.6']
    b = b16['all']
    ep0 = {(int(e['init_id']), int(e['rep'])): int(bool(e['full_success'])) for e in s0['episodes']}
    ep16 = {(int(e['init_id']), int(e['rep'])): int(bool(e['full_success'])) for e in s16['episodes']}
    return {
        't0_ok': ok0, 't0_sr': 100.0 * ok0 / len(s0['episodes']),
        't16_ok': ok16, 't16_sr': 100.0 * ok16 / len(s16['episodes']),
        'pool_ok': ok0 + ok16, 'pool_sr': 100.0 * (ok0 + ok16) / (len(s0['episodes']) + len(s16['episodes'])),
        'rkl': b['overall_rkl'], 'am': 100.0 * b['overall_argmax_match'],
        'strata_rkl': {k: round(b16[k]['overall_rkl'], 3) for k in ('succ_early', 'succ_mid', 'succ_late', 'fail_early', 'fail_mid', 'fail_late') if k in b16},
        'ep0': ep0, 'ep16': ep16, 'raw': m,
    }


def paired(a, b, mode='pool', n_boot=10000, seed=2026):
    if mode == 't0':
        pairs = [(k[0], a['ep0'][k], b['ep0'][k]) for k in sorted(set(a['ep0']) & set(b['ep0']))]
    elif mode == 't16':
        pairs = [(k[0], a['ep16'][k], b['ep16'][k]) for k in sorted(set(a['ep16']) & set(b['ep16']))]
    else:
        pairs = [(k[0], a['ep0'][k], b['ep0'][k]) for k in sorted(set(a['ep0']) & set(b['ep0']))] + \
                [(k[0], a['ep16'][k], b['ep16'][k]) for k in sorted(set(a['ep16']) & set(b['ep16']))]
    n10 = sum(1 for _, x, y in pairs if x == 1 and y == 0)
    n01 = sum(1 for _, x, y in pairs if x == 0 and y == 1)
    p2 = float(binomtest(n10, n10 + n01, 0.5, alternative='two-sided').pvalue) if (n10 + n01) > 0 else 1.0
    inits = sorted({i for i, _, _ in pairs})
    by_i = np.array([np.mean([x - y for ii, x, y in pairs if ii == iid]) for iid in inits])
    rng = np.random.default_rng(seed)
    bd = by_i[rng.integers(0, len(inits), size=(n_boot, len(inits)))].mean(axis=1) * 100.0
    return float(by_i.mean() * 100.0), n10, n01, p2, float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))


def report_task(tid: int, base_json: pathlib.Path, eval_jsons: list[pathlib.Path], specs: list[tuple[str, str, str]]):
    models = {}
    for jp in [base_json, *eval_jsons]:
        if jp.exists():
            d = json.loads(jp.read_text(encoding='utf-8'))
            for k, v in d.get('models', {}).items():
                models[k] = parse_model(v)
    print(f'\n=== UNIFIED SAME-HARDWARE n=40 EVALUATION: TASK {tid} (val [30..39]) ===')
    print(f"{'Method':16s} | {'TeaQ':6s} | {'T0(10)':7s} | {'T1.6(30)':10s} | {'Pool(40)':10s} | {'640-RKL':7s} | {'AM%':6s} | {'R21-30 Roll':11s}")
    print('-' * 95)
    parsed = {}
    for mk, label, run_name in specs:
        if mk not in models:
            print(f"{label:16s} | PENDING ({mk})")
            continue
        r = models[mk]
        parsed[label] = r
        q_pct, r21 = _r21_30_rollout(S2 / run_name) if run_name else (None, None)
        q = f"{q_pct:5.1f}%" if q_pct is not None else ('0.0%' if 'Student' in label else '—')
        r21s = f"{100*r21:5.2f}%" if r21 is not None else '—'
        print(f"{label:16s} | {q:6s} | {r['t0_sr']:5.1f}%  | {r['t16_sr']:5.1f}%({r['t16_ok']:2d}) | {r['pool_sr']:5.1f}%({r['pool_ok']:2d}) | {r['rkl']:7.4f} | {r['am']:5.2f}% | {r21s:11s}")
    if 'V-SRPO-30%' in parsed:
        print('  Paired stats (V-SRPO-30% vs baselines, pooled n=40):')
        for other in ('Random-30%', 'Temporal-30%', 'Full-100%', 'Student R0'):
            if other in parsed:
                dpp, n10, n01, p2, lo, hi = paired(parsed['V-SRPO-30%'], parsed[other], mode='pool')
                print(f"    vs {other:12s}: {dpp:+6.1f} pp (disc {n10:2d}/{n01:2d}, McNemar p2={p2:.4f}, 10-init CI=[{lo:+5.1f}, {hi:+5.1f}] pp)")


def main():
    report_task(
        6,
        S2 / 'baselines/diag_report_stage2_s17_T6_base.json',
        [S2 / 'eval_s17/diag_report_stage2_s17_T6_all4.json'],
        [
            ('student_r0', 'Student R0', ''),
            ('teacher', 'Frozen Teacher', ''),
            ('stage2_T6_full_exact_r30', 'Full-100%', 'T6_s42_full_exact'),
            ('stage2_T6_vsrpo_b30_r30', 'V-SRPO-30%', 'T6_s42_vsrpo_b30'),
            ('stage2_T6_random_b30_r30', 'Random-30%', 'T6_s42_random_b30'),
            ('stage2_T6_temporal_b30_r30', 'Temporal-30%', 'T6_s42_temporal_b30'),
        ],
    )
    report_task(
        9,
        S2 / 'baselines/diag_report_stage2_5090_T9_base.json',
        [S2 / 'eval_5090/diag_report_stage2_5090_T9_vsrpo_temporal.json', S2 / 'eval_5090/diag_report_stage2_5090_T9_random_full.json'],
        [
            ('student_r0', 'Student R0', ''),
            ('teacher', 'Frozen Teacher', ''),
            ('stage2_T9_full_exact_r30', 'Full-100%', 'T9_s42_full_exact'),
            ('stage2_T9_vsrpo_b30_r30', 'V-SRPO-30%', 'T9_s42_vsrpo_b30'),
            ('stage2_T9_random_b30_r30', 'Random-30%', 'T9_s42_random_b30'),
            ('stage2_T9_temporal_b30_r30', 'Temporal-30%', 'T9_s42_temporal_b30'),
        ],
    )
    loto_p = S2 / 'loto_probe/probe_loto_cross_task_results.json'
    if loto_p.exists():
        loto = json.loads(loto_p.read_text(encoding='utf-8'))
        print('\n=== P0 LEAVE-ONE-TASK-OUT CROSS-TASK TRANSFER (4-TASK MACRO) ===')
        for f, m in loto['macro_summary'].items():
            ws_v, ws_h = [], []
            for t in ('T2', 'T3', 'T6', 'T9'):
                ws = loto['folds'][t]['features'][f]['within_stratum']
                tn = sum(v['n'] for v in ws.values() if v['n'] >= 20)
                ws_v.append(sum(v['n'] * v['spearman_v'] for v in ws.values() if v['n'] >= 20) / tn)
                ws_h.append(sum(v['n'] * v['spearman_ht'] for v in ws.values() if v['n'] >= 20) / tn)
            print(f"  {f:20s} | spH={m['spearman_ht']:.3f} spD={m['spearman_log_rkl']:.3f} spV={m['spearman_v']:.3f} cap30={m['top30_capture_pct']:5.1f}% | within-stratum spV={np.mean(ws_v):+.3f} spH={np.mean(ws_h):+.3f}")


if __name__ == '__main__':
    main()
