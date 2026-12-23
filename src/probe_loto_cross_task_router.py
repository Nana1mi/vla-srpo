"""Leave-One-Task-Out (LOTO) Cross-Task Representation Transfer Probe for V-SRPO.

Tests the core scientific representation question WITHOUT retraining the 7B VLA:
  Can a linear Ridge router trained ONLY on frozen Student R0 states from 3 tasks
  (train inits [0..29]) predict teacher uncertainty H_T, knowledge gap log(1+D_RKL),
  and proxy distillation value v(s) = D_RKL * exp(-H_T) on a completely UNSEEN 4th task
  (val inits [30..39])?

Strictly preserves the sealed test split [40..49] (ZERO evaluations on [40..49]).

Feature ablations compared on every held-out task in {T2, T3, T6, T9}:
  1. stats14_only        (14-d per-dim student entropy & max-prob)
  2. time_outcome_only   (u_t, u_t^2, R, R*u_t — upper-bound oracle-outcome time baseline)
  3. time_only           (u_t, u_t^2 — causal pre-outcome time baseline)
  4. hidden4096_only     (4096-d detached pre-lm_head mean action hidden state)
  5. hidden_plus_stats14 (4110-d full V-SRPO feature vector)

Modes:
  - --collect-train: rolls out frozen Student R0 on train inits (default 0-29, 2 rollouts/init,
    16 states/traj = 960 states/task) for each task in --tasks, scores with Frozen Teacher at T=1.6,
    and caches compact per-task .npz (hidden fp16 + stats14 + u_t + R + rkl + ht + v) for fast LOTO CV.
  - --extract-val: extracts frozen Student R0 hidden4096 + stats14 + exact (rkl, ht, v) on each task's
    existing shared 640-state val [30..39] bank (`--val-banks task=path ...`).
  - --run-loto: runs all 4 Leave-One-Task-Out folds (train on 3 tasks' [0..29] cache, test on held-out
    task's [30..39] cache) across all 5 feature sets, reporting global & within-stratum Spearman(v, H_T, log1p_RKL),
    R^2, and Top-30% value capture % to a strict RFC-8259 JSON (zero NaN).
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

STRATA = ('succ_early', 'succ_mid', 'succ_late', 'fail_early', 'fail_mid', 'fail_late')


def _safe_float(x):
    if x is None:
        return None
    xf = float(x)
    return None if (math.isnan(xf) or math.isinf(xf)) else xf


def _spearman(a: np.ndarray, b: np.ndarray):
    if len(a) < 4 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    ra = np.argsort(np.argsort(a, kind='mergesort')).astype(np.float64)
    rb = np.argsort(np.argsort(b, kind='mergesort')).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return _safe_float((ra * rb).sum() / denom) if denom > 1e-12 else None


def _r2(y_true: np.ndarray, y_pred: np.ndarray):
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if len(y_true) < 4 or ss_tot < 1e-12:
        return None
    ss_res = float(((y_true - y_pred) ** 2).sum())
    return _safe_float(1.0 - ss_res / ss_tot)


def _top_k_capture(v_hat: np.ndarray, v_true: np.ndarray, frac: float = 0.30):
    n = len(v_true)
    k = max(1, int(round(frac * n)))
    top_pred = np.argsort(v_hat, kind='mergesort')[-k:]
    top_true = np.argsort(v_true, kind='mergesort')[-k:]
    s_pred = float(v_true[top_pred].sum())
    s_true = float(v_true[top_true].sum())
    s_rand = float(v_true.mean()) * k
    cap_pct = 100.0 * s_pred / s_true if s_true > 1e-12 else None
    lift = s_pred / s_rand if s_rand > 1e-12 else None
    return _safe_float(cap_pct), _safe_float(lift)


def extract_student_features_from_imgs(
    student: eng.OpenVLAOFTModelWrapper,
    imgs: list[np.ndarray],
    instruction: str,
    temp: float = 1.6,
    batch_size: int = 4,
):
    """Returns (hidden [N, 4096] fp16, stats14 [N, 14] fp32, stu_lp_all [N, 8, 7, 256] fp16)."""
    torch = student.torch
    p_cpu = student.encode_prompt_cpu(instruction)
    N = len(imgs)
    h_all = np.empty((N, 4096), dtype=np.float16)
    z_all = np.empty((N, 14), dtype=np.float32)
    lp_all = np.empty((N, eng.NUM_CHUNKS, eng.ACTION_DIM, 256), dtype=np.float16)
    student.model.eval()
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            logits, h_mean = student.forward_chunk_logits(
                imgs[s:e], p_cpu, fixed_batch_size=batch_size, return_action_hidden=True
            )
            lp = (logits.float() / float(temp)).log_softmax(dim=-1)
            p = lp.exp()
            ent_dim = (-(p * lp).sum(dim=-1)).mean(dim=1)        # [B, 7]
            maxp_dim = p.max(dim=-1).values.mean(dim=1)          # [B, 7]
            z = torch.cat([ent_dim, maxp_dim], dim=-1)           # [B, 14]
            h_all[s:e] = h_mean.float().cpu().numpy().astype(np.float16)
            z_all[s:e] = z.float().cpu().numpy().astype(np.float32)
            lp_all[s:e] = lp.cpu().numpy().astype(np.float16)
    return h_all, z_all, lp_all


def compute_targets(stu_lp_all: np.ndarray, tea_lp_all: np.ndarray):
    N = len(stu_lp_all)
    rkl = np.empty(N, dtype=np.float32)
    ht = np.empty(N, dtype=np.float32)
    v = np.empty(N, dtype=np.float32)
    vm = np.ones((eng.NUM_CHUNKS, eng.ACTION_DIM), dtype=bool)
    for i in range(N):
        rkl[i], ht[i], v[i] = eng.compute_exact_chunk_rkl_ht(stu_lp_all[i], tea_lp_all[i], vm)
    return rkl, ht, v


def collect_train_cache(
    student_dir: str,
    teacher_dir: str,
    task_id: int,
    out_npz: Path,
    train_inits: list[int],
    trajs_per_init: int = 2,
    states_per_traj: int = 16,
    temp: float = 1.6,
    seed: int = 20260,
):
    assert all(i < 30 for i in train_inits), f'Refusing non-train init in collect_train_cache: {train_inits}'
    t0 = time.monotonic()
    student = eng.OpenVLAOFTModelWrapper(student_dir, is_student=False, allow_offload=False)
    student.to_gpu()
    rng = np.random.default_rng(seed + task_id)

    imgs_all, h_list, z_list, lp_list = [], [], [], []
    init_ids, traj_succs, rel_pos, stage_ids = [], [], [], []
    instruction = None
    for iid in train_inits:
        trajs = eng.rollout_group(
            student, task_id, init_id=iid, group_id=iid, group_size=trajs_per_init,
            temp=temp, rng=rng, rollout_sub_batch=4, cache_router_data=True,
        )
        for tr in trajs:
            instruction = tr.instruction
            M = len(tr.imgs)
            is_s = int(tr.reward >= 0.5)
            idxs = np.linspace(0, M - 1, states_per_traj).round().astype(int)
            for k in idxs:
                rp = float(k) / float(max(M - 1, 1))
                st = 0 if rp < (1.0 / 3.0) else (1 if rp < (2.0 / 3.0) else 2)
                imgs_all.append(tr.imgs[k])
                h_list.append(tr.stu_hidden[k])
                z_list.append(tr.stu_stats14[k])
                lp_list.append(tr.stu_lp_all[k])
                init_ids.append(iid)
                traj_succs.append(is_s)
                rel_pos.append(rp)
                stage_ids.append(st)
    del student
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    teacher = eng.OpenVLAOFTModelWrapper(teacher_dir, is_student=False, allow_offload=False)
    teacher.to_gpu()
    p_cpu = teacher.encode_prompt_cpu(instruction)
    N = len(imgs_all)
    dummy_toks = np.full((N, eng.NUM_CHUNKS, eng.ACTION_DIM), eng.LO, dtype=np.int64)
    _, _, tea_lp = teacher.score_chunks_full(imgs_all, p_cpu, dummy_toks, temp=temp, batch_size=16, return_logprobs_all=True)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    stu_lp = np.stack(lp_list, axis=0)
    rkl, ht, v = compute_targets(stu_lp, tea_lp)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        task_id=np.asarray(task_id, dtype=np.int32),
        split=np.asarray('train_0_29'),
        hidden=np.stack(h_list, axis=0).astype(np.float16),
        stats14=np.stack(z_list, axis=0).astype(np.float32),
        init_ids=np.asarray(init_ids, dtype=np.int32),
        traj_succs=np.asarray(traj_succs, dtype=np.int8),
        rel_pos=np.asarray(rel_pos, dtype=np.float32),
        stage_ids=np.asarray(stage_ids, dtype=np.int8),
        rkl=rkl, ht=ht, v=v,
    )
    print(f'[LOTO Train Cache] T{task_id}: {N} states (succ={sum(traj_succs)}/{N}) saved -> {out_npz} ({time.monotonic()-t0:.1f}s)', flush=True)


def extract_val_cache(student_dir: str, bank_path: Path, out_npz: Path, temp: float = 1.6):
    t0 = time.monotonic()
    raw = np.load(bank_path, allow_pickle=False)
    tid = int(raw['task_id'])
    init_ids = raw['init_ids']
    assert all(30 <= int(i) <= 39 for i in init_ids), f'Unexpected val init range in {bank_path}'
    student = eng.OpenVLAOFTModelWrapper(student_dir, is_student=False, allow_offload=False)
    student.to_gpu()
    h_all, z_all, stu_lp = extract_student_features_from_imgs(
        student, list(raw['imgs']), str(raw['instruction']), temp=temp, batch_size=4
    )
    del student
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    rkl, ht, v = compute_targets(stu_lp, raw['tea_lp_1p6'])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        task_id=np.asarray(tid, dtype=np.int32),
        split=np.asarray('val_30_39'),
        hidden=h_all, stats14=z_all,
        init_ids=init_ids, traj_succs=raw['traj_succs'],
        rel_pos=raw['rel_pos'], stage_ids=raw['stage_ids'],
        rkl=rkl, ht=ht, v=v,
    )
    print(f'[LOTO Val Cache] T{tid}: {len(rkl)} states saved -> {out_npz} ({time.monotonic()-t0:.1f}s)', flush=True)


def build_feature_dict(d: dict) -> dict[str, np.ndarray]:
    u = d['rel_pos'].astype(np.float32)[:, None]
    r = d['traj_succs'].astype(np.float32)[:, None]
    h = d['hidden'].astype(np.float32)
    z = d['stats14'].astype(np.float32)
    return {
        'time_only': np.concatenate([u, u * u], axis=1),
        'time_outcome_only': np.concatenate([u, u * u, r, r * u], axis=1),
        'stats14_only': z,
        'hidden4096_only': h,
        'hidden_plus_stats14': np.concatenate([h, z], axis=1),
    }


def eval_loto(train_caches: dict[int, Path], val_caches: dict[int, Path], out_json: Path, ridge_alpha: float = 5000.0, device: str = 'auto'):
    tasks = sorted(set(train_caches) & set(val_caches))
    tr_data = {t: {k: v for k, v in np.load(train_caches[t], allow_pickle=False).items()} for t in tasks}
    va_data = {t: {k: v for k, v in np.load(val_caches[t], allow_pickle=False).items()} for t in tasks}
    tr_feats = {t: build_feature_dict(tr_data[t]) for t in tasks}
    va_feats = {t: build_feature_dict(va_data[t]) for t in tasks}

    feat_names = ['time_only', 'time_outcome_only', 'stats14_only', 'hidden4096_only', 'hidden_plus_stats14']
    alphas = {'time_only': 10.0, 'time_outcome_only': 10.0, 'stats14_only': 50.0, 'hidden4096_only': ridge_alpha, 'hidden_plus_stats14': ridge_alpha}

    report = {
        'protocol': 'Leave-One-Task-Out (train on 3 tasks inits 0-29, evaluate on unseen 4th task val inits 30-39; test 40-49 strictly untouched)',
        'tasks': tasks,
        'ridge_alpha_hidden': ridge_alpha,
        'folds': {},
        'macro_summary': {},
    }

    for held_t in tasks:
        src_ts = [t for t in tasks if t != held_t]
        y_ht_tr = np.concatenate([tr_data[t]['ht'] for t in src_ts], axis=0)
        y_ld_tr = np.log1p(np.maximum(np.concatenate([tr_data[t]['rkl'] for t in src_ts], axis=0), 0.0))
        wts_tr = np.ones(len(y_ht_tr), dtype=np.float64)

        vd = va_data[held_t]
        y_ht_te = vd['ht'].astype(np.float64)
        y_rkl_te = vd['rkl'].astype(np.float64)
        y_ld_te = np.log1p(np.maximum(y_rkl_te, 0.0))
        y_v_te = vd['v'].astype(np.float64)
        succ_m = vd['traj_succs'] == 1
        st_ids = vd['stage_ids']

        fold_res = {'train_tasks': src_ts, 'n_train': int(len(y_ht_tr)), 'n_val': int(len(y_v_te)), 'features': {}}
        for fn in feat_names:
            X_tr = np.concatenate([tr_feats[t][fn] for t in src_ts], axis=0)
            X_te = va_feats[held_t][fn]
            a_val = alphas[fn]
            hh = eng.DualHeadRidgeRouter._fit_weighted_ridge_head(X_tr, y_ht_tr, wts_tr, a_val, device=device)
            hd = eng.DualHeadRidgeRouter._fit_weighted_ridge_head(X_tr, y_ld_tr, wts_tr, a_val, device=device)
            ht_hat = eng.DualHeadRidgeRouter._predict_head(hh, X_te)
            ld_hat = eng.DualHeadRidgeRouter._predict_head(hd, X_te)
            v_hat = np.maximum(0.0, np.expm1(np.clip(ld_hat, -1.0, 5.0))) * np.exp(-np.clip(ht_hat, 0.0, eng.LN256))
            cap30, lift30 = _top_k_capture(v_hat, y_v_te, 0.30)

            within = {}
            for sname, smask in [
                ('succ_early', succ_m & (st_ids == 0)), ('succ_mid', succ_m & (st_ids == 1)), ('succ_late', succ_m & (st_ids == 2)),
                ('fail_early', (~succ_m) & (st_ids == 0)), ('fail_mid', (~succ_m) & (st_ids == 1)), ('fail_late', (~succ_m) & (st_ids == 2)),
            ]:
                n_s = int(smask.sum())
                if n_s == 0:
                    continue
                within[sname] = {
                    'n': n_s,
                    'spearman_v': _spearman(v_hat[smask], y_v_te[smask]),
                    'spearman_ht': _spearman(ht_hat[smask], y_ht_te[smask]),
                    'spearman_log_rkl': _spearman(ld_hat[smask], y_ld_te[smask]),
                }

            fold_res['features'][fn] = {
                'alpha': a_val,
                'spearman_ht': _spearman(ht_hat, y_ht_te),
                'r2_ht': _r2(y_ht_te, ht_hat),
                'spearman_log_rkl': _spearman(ld_hat, y_ld_te),
                'r2_log_rkl': _r2(y_ld_te, ld_hat),
                'spearman_v': _spearman(v_hat, y_v_te),
                'r2_v': _r2(y_v_te, v_hat),
                'top30_capture_pct': cap30,
                'top30_lift_vs_rand': lift30,
                'within_stratum': within,
            }
        report['folds'][f'T{held_t}'] = fold_res

    for fn in feat_names:
        def _avg(k):
            vals = [report['folds'][f'T{t}']['features'][fn][k] for t in tasks if report['folds'][f'T{t}']['features'][fn][k] is not None]
            return _safe_float(np.mean(vals)) if vals else None
        report['macro_summary'][fn] = {
            'spearman_ht': _avg('spearman_ht'),
            'spearman_log_rkl': _avg('spearman_log_rkl'),
            'spearman_v': _avg('spearman_v'),
            'top30_capture_pct': _avg('top30_capture_pct'),
            'top30_lift_vs_rand': _avg('top30_lift_vs_rand'),
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('\n=== LOTO CROSS-TASK TRANSFER SUMMARY (HELD-OUT UNSEEN TASK VAL [30..39]) ===')
    for fn in feat_names:
        ms = report['macro_summary'][fn]
        per_t = '  '.join(f"T{t}:spV={report['folds'][f'T{t}']['features'][fn]['spearman_v']:.3f}/cap={report['folds'][f'T{t}']['features'][fn]['top30_capture_pct']:.1f}%" for t in tasks)
        print(f"  {fn:20s} | MACRO spH={ms['spearman_ht']:.3f} spD={ms['spearman_log_rkl']:.3f} spV={ms['spearman_v']:.3f} cap30={ms['top30_capture_pct']:.1f}% | {per_t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--student-dir', default='')
    ap.add_argument('--teacher-dir', default='')
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--tasks', default='2,3,6,9')
    ap.add_argument('--train-inits', default='0-29')
    ap.add_argument('--trajs-per-init', type=int, default=2)
    ap.add_argument('--val-banks', nargs='*', default=[], help='task_id=path pairs for existing 640-state val banks')
    ap.add_argument('--collect-train', action='store_true')
    ap.add_argument('--extract-val', action='store_true')
    ap.add_argument('--run-loto', action='store_true')
    ap.add_argument('--out-json', default='')
    ap.add_argument('--ridge-alpha', type=float, default=5000.0)
    ap.add_argument('--router-device', default='auto', choices=['auto', 'cuda', 'cpu'])
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    tasks = eng.parse_int_list(args.tasks)
    train_inits = eng.parse_int_list(args.train_inits)

    if args.collect_train:
        for tid in tasks:
            out_p = cache_dir / f'loto_train_T{tid}_inits0_29.npz'
            if not out_p.exists():
                collect_train_cache(args.student_dir, args.teacher_dir, tid, out_p, train_inits, trajs_per_init=args.trajs_per_init)

    if args.extract_val:
        for spec in args.val_banks:
            t_s, p_s = spec.split('=', 1)
            tid = int(t_s)
            out_p = cache_dir / f'loto_val_T{tid}_inits30_39.npz'
            if not out_p.exists():
                extract_val_cache(args.student_dir, Path(p_s), out_p)

    if args.run_loto:
        tr_c = {t: cache_dir / f'loto_train_T{t}_inits0_29.npz' for t in tasks}
        va_c = {t: cache_dir / f'loto_val_T{t}_inits30_39.npz' for t in tasks}
        out_j = Path(args.out_json) if args.out_json else (cache_dir / 'probe_loto_cross_task_results.json')
        eval_loto(tr_c, va_c, out_j, ridge_alpha=args.ridge_alpha, device=args.router_device)


if __name__ == '__main__':
    main()
