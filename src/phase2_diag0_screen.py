"""Phase 2-Diag 0: Rigorous Task Re-Screening (T2, T3, T5) using v2 Engine with Fixed B=4 Everywhere.

Strictly uses ONLY train inits 0-29 and validation inits 30-39 (NEVER touches test inits 40-49!).
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

for candidate in (
    Path('v2'),
    Path('work'),
    Path('native'),
    Path('native/deps'),
    Path(__file__).resolve().parent,
):
    if candidate.exists():
        sp = str(candidate.resolve())
        if sp not in sys.path:
            sys.path.insert(0, sp)

from libero10_srpo_opd_v2 import (
    OpenVLAOFTModelWrapper,
    compute_routing_masks,
    eval_student,
    parse_int_list,
    rollout_group,
)


def screen_student_task(args):
    tid = int(args.tasks)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_inits = parse_int_list(args.train_inits)
    val_inits = parse_int_list(args.val_inits)
    group_inits = parse_int_list(args.group_inits)

    # Assert strict holdout: zero overlap with 40-49!
    assert all(i < 40 for i in train_inits + val_inits + group_inits), 'Forbidden overlap with test inits 40-49!'

    t0 = time.monotonic()
    # Load Student WITHOUT LoRA (pure base SFT weights) with exact fixed_batch_size=4 everywhere!
    stu = OpenVLAOFTModelWrapper(args.model_dir, is_student=False)
    stu.to_gpu()

    print(f'[Diag0 Student T{tid}] 1/3 Greedy T=0.0 on train inits {args.train_inits} (B={args.fixed_batch})...', flush=True)
    ev_tr = eval_student(stu, [tid], train_inits, temp=0.0, batch_size=10, seed=args.seed, fixed_sub_batch=args.fixed_batch)
    print(f'  ==> T{tid} Train Greedy (0-29): {ev_tr["ok"]}/{ev_tr["n"]} ({100*ev_tr["sr"]:.1f}%)', flush=True)

    print(f'[Diag0 Student T{tid}] 2/3 Greedy T=0.0 on val inits {args.val_inits} (B={args.fixed_batch})...', flush=True)
    ev_va = eval_student(stu, [tid], val_inits, temp=0.0, batch_size=10, seed=args.seed, fixed_sub_batch=args.fixed_batch)
    print(f'  ==> T{tid} Val Greedy (30-39): {ev_va["ok"]}/{ev_va["n"]} ({100*ev_va["sr"]:.1f}%)', flush=True)

    print(f'[Diag0 Student T{tid}] 3/3 Stochastic T={args.train_temp} across {len(group_inits)} groups x {args.group_size} rollouts (B={args.fixed_batch})...', flush=True)
    rng = np.random.default_rng(args.seed)
    all_trajs = []
    per_group = []
    for g_idx, iid in enumerate(group_inits):
        trajs = rollout_group(
            stu, task_id=tid, init_id=iid, group_id=g_idx, group_size=args.group_size,
            temp=args.train_temp, rng=rng, rollout_sub_batch=args.fixed_batch,
        )
        all_trajs.extend(trajs)
        g_ok = int(sum(tr.reward >= 0.5 for tr in trajs))
        per_group.append({
            'init_id': int(iid),
            'ok': g_ok,
            'n': len(trajs),
            'sr': g_ok / len(trajs),
            'steps': [int(tr.env_steps) for tr in trajs],
            'chunks': [len(tr.imgs) for tr in trajs],
        })
        print(f'  [T{tid} group {g_idx+1:2d}/{len(group_inits)} init={iid:2d}] ok={g_ok}/{len(trajs)} ({100*g_ok/len(trajs):5.1f}%) mean_ent={np.mean([tr.student_ent.mean() for tr in trajs]):.3f}', flush=True)

    n_all_fail = sum(1 for g in per_group if g['ok'] == 0)
    n_all_succ = sum(1 for g in per_group if g['ok'] == g['n'])
    n_mixed = len(per_group) - n_all_fail - n_all_succ

    succ_trajs = [tr for tr in all_trajs if tr.reward >= 0.5]
    fail_trajs = [tr for tr in all_trajs if tr.reward < 0.5]
    total_chunks = sum(len(tr.imgs) for tr in all_trajs)
    succ_chunks = sum(len(tr.imgs) for tr in succ_trajs)
    fail_chunks = sum(len(tr.imgs) for tr in fail_trajs)

    # Zero-teacher theoretical routing savings using exact v2 routing logic!
    qm_hr = compute_routing_masks(all_trajs, 'hard_routing', 0.4, 1.5, 4, 'stall_entropy', np.random.default_rng(42))
    qm_tr = compute_routing_masks(all_trajs, 'temporal_frame_routing', 0.4, 1.5, 4, 'stall_entropy', np.random.default_rng(42))
    hr_q = int(sum(int(m.sum()) for m in qm_hr))
    tr_q = int(sum(int(m.sum()) for m in qm_tr))

    summary = {
        'role': 'student',
        'task_id': tid,
        'model_dir': args.model_dir,
        'fixed_batch': args.fixed_batch,
        'train_temp': args.train_temp,
        'train_greedy_ok': ev_tr['ok'],
        'train_greedy_n': ev_tr['n'],
        'train_greedy_sr': ev_tr['sr'],
        'train_greedy_per_init': ev_tr['per_task'][tid]['per_init'],
        'val_greedy_ok': ev_va['ok'],
        'val_greedy_n': ev_va['n'],
        'val_greedy_sr': ev_va['sr'],
        'val_greedy_per_init': ev_va['per_task'][tid]['per_init'],
        'n_groups': len(per_group),
        'group_size': args.group_size,
        'rollout_ok': len(succ_trajs),
        'rollout_n': len(all_trajs),
        'rollout_sr': len(succ_trajs) / max(len(all_trajs), 1),
        'n_all_fail_groups': n_all_fail,
        'n_mixed_groups': n_mixed,
        'n_all_succ_groups': n_all_succ,
        'all_fail_group_ratio': n_all_fail / len(per_group),
        'mixed_group_ratio': n_mixed / len(per_group),
        'all_succ_group_ratio': n_all_succ / len(per_group),
        'student_ent_mean': float(np.mean([tr.student_ent.mean() for tr in all_trajs])),
        'succ_mean_steps': float(np.mean([tr.env_steps for tr in succ_trajs])) if succ_trajs else None,
        'fail_mean_steps': float(np.mean([tr.env_steps for tr in fail_trajs])) if fail_trajs else None,
        'succ_mean_chunks': float(np.mean([len(tr.imgs) for tr in succ_trajs])) if succ_trajs else None,
        'fail_mean_chunks': float(np.mean([len(tr.imgs) for tr in fail_trajs])) if fail_trajs else None,
        'total_chunks': total_chunks,
        'succ_chunks': succ_chunks,
        'fail_chunks': fail_chunks,
        'succ_chunk_ratio': succ_chunks / max(total_chunks, 1),
        'hard_routing_query_chunks': hr_q,
        'hard_routing_saving_pct': 100.0 * (1.0 - hr_q / max(total_chunks, 1)),
        'temporal_routing_query_chunks': tr_q,
        'temporal_routing_saving_pct': 100.0 * (1.0 - tr_q / max(total_chunks, 1)),
        'per_group': per_group,
        'wall_sec': time.monotonic() - t0,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(
        f'==> DONE [Diag0 Student T{tid}] TrainGreedy={100*summary["train_greedy_sr"]:.1f}% '
        f'ValGreedy={100*summary["val_greedy_sr"]:.1f}% RollSR(T={args.train_temp})={100*summary["rollout_sr"]:.1f}% '
        f'Groups(F/M/S)={n_all_fail}/{n_mixed}/{n_all_succ} SuccChunks={100*summary["succ_chunk_ratio"]:.1f}% '
        f'HR_save={summary["hard_routing_saving_pct"]:.1f}% TR_save={summary["temporal_routing_saving_pct"]:.1f}% '
        f'ent={summary["student_ent_mean"]:.3f} ({summary["wall_sec"]:.1f}s)',
        flush=True,
    )


def screen_teacher_tasks(args):
    tids = parse_int_list(args.tasks)
    train_inits = parse_int_list(args.train_inits)
    val_inits = parse_int_list(args.val_inits)
    assert all(i < 40 for i in train_inits + val_inits), 'Forbidden overlap with test inits 40-49!'

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tea = OpenVLAOFTModelWrapper(args.model_dir, is_student=False)
    tea.to_gpu()

    res = {'role': 'teacher', 'model_dir': args.model_dir, 'fixed_batch': args.fixed_batch, 'tasks': {}}
    for tid in tids:
        res['tasks'][str(tid)] = {}
        for temp_s in args.teacher_temps.split(','):
            t_val = float(temp_s)
            ev_tr = eval_student(tea, [tid], train_inits, temp=t_val, batch_size=10, seed=args.seed, fixed_sub_batch=args.fixed_batch)
            ev_va = eval_student(tea, [tid], val_inits, temp=t_val, batch_size=10, seed=args.seed, fixed_sub_batch=args.fixed_batch)
            res['tasks'][str(tid)][f'T={t_val}'] = {
                'train_ok': ev_tr['ok'], 'train_n': ev_tr['n'], 'train_sr': ev_tr['sr'],
                'val_ok': ev_va['ok'], 'val_n': ev_va['n'], 'val_sr': ev_va['sr'],
                'all_0_39_sr': (ev_tr['ok'] + ev_va['ok']) / (ev_tr['n'] + ev_va['n']),
            }
            print(
                f'==> [Diag0 Teacher T{tid} T={t_val}] Train(0-29)={ev_tr["ok"]}/{ev_tr["n"]} ({100*ev_tr["sr"]:.1f}%) '
                f'Val(30-39)={ev_va["ok"]}/{ev_va["n"]} ({100*ev_va["sr"]:.1f}%) '
                f'All(0-39)={100*(ev_tr["ok"]+ev_va["ok"])/(ev_tr["n"]+ev_va["n"]):.1f}%',
                flush=True,
            )
    res['wall_sec'] = time.monotonic() - t0
    out_path.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(f'==> DONE [Diag0 Teacher] in {res["wall_sec"]:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', required=True, choices=['student', 'teacher'])
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--train-inits', default='0-29')
    ap.add_argument('--val-inits', default='30-39')
    ap.add_argument('--group-inits', default='0,3,6,9,12,15,18,21,24,27')
    ap.add_argument('--group-size', type=int, default=8)
    ap.add_argument('--train-temp', type=float, default=0.7)
    ap.add_argument('--teacher-temps', default='0.0,1.0,1.6')
    ap.add_argument('--fixed-batch', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.role == 'student':
        screen_student_task(args)
    else:
        screen_teacher_tasks(args)


if __name__ == '__main__':
    main()
