"""Unified n=200 (10 val inits [30..39] x 20 shared seeds) evaluation for RePop-OPD (T6, T9, or any LIBERO-10 task).

Strictly enforces val [30..39] ONLY — test [40..49] is NEVER touched!
Also logs per-init breakdown for clustered-by-init statistical tests and optional T=0.0 greedy (n=10).
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import libero10_srpo_opd_v2 as eng  # noqa: E402
from diag_640_dim_subtask import load_wrapper  # noqa: E402


def eval_task_n200(
    model: eng.OpenVLAOFTModelWrapper,
    task_id: int,
    val_inits: list[int],
    reps: int = 20,
    temp: float = 1.6,
    base_seed: int = 77777,
    sub_batch: int = 4,
    include_greedy: bool = True,
) -> dict:
    assert all(30 <= i <= 39 for i in val_inits), f"Refusing non-val inits: {val_inits}"
    t0 = time.monotonic()

    greedy_res = None
    if include_greedy:
        ev_g = eng.eval_student(
            model, [task_id], val_inits, temp=0.0, batch_size=len(val_inits),
            seed=base_seed, fixed_sub_batch=sub_batch,
        )
        greedy_res = {
            "ok": int(ev_g["ok"]),
            "n": int(ev_g["n"]),
            "sr_pct": round(100.0 * ev_g["sr"], 2),
            "per_init": ev_g["per_task"][task_id]["per_init"],
            "per_init_steps": ev_g["per_task"][task_id]["per_init_steps"],
            "wall_sec": round(ev_g["wall_sec"], 1),
        }
        print(f"  [T{task_id} Greedy T=0.0] {greedy_res['ok']}/{greedy_res['n']} ({greedy_res['sr_pct']:.1f}%)", flush=True)

    episodes = []
    per_init_ok = {int(i): 0 for i in val_inits}
    per_init_n = {int(i): 0 for i in val_inits}
    for rep in range(reps):
        rng = np.random.default_rng(base_seed + rep * 1009)
        instruction, envs, obs_list = eng.make_libero10_envs(task_id, val_inits)
        p_cpu = model.encode_prompt_cpu(instruction)
        B = len(envs)
        done = [False] * B
        steps = [0] * B
        succ_step = [None] * B
        try:
            while any(not d for d in done):
                active = [i for i, d in enumerate(done) if not d]
                batch_imgs = [eng.obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                env_acts, _, _, _ = model.sample_chunk_batch(batch_imgs, p_cpu, temp=temp, rng=rng, sub_batch=sub_batch)
                for bi, i in enumerate(active):
                    act_seq = env_acts[bi]
                    for k in range(eng.NUM_CHUNKS):
                        if done[i] or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
                        obs_list[i], _, env_done, _ = envs[i].step(act_seq[k].tolist())
                        steps[i] += 1
                        if envs[i].check_success():
                            succ_step[i] = steps[i]
                            done[i] = True
                            break
                        elif env_done or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
        finally:
            for env in envs:
                env.close()

        for i, iid in enumerate(val_inits):
            ok = succ_step[i] is not None
            per_init_ok[int(iid)] += int(ok)
            per_init_n[int(iid)] += 1
            episodes.append({
                "rep": rep, "init_id": int(iid), "steps": int(steps[i]),
                "full_success": bool(ok), "succ_step": succ_step[i],
            })
        if (rep + 1) % 5 == 0:
            ok_so_far = sum(e["full_success"] for e in episodes)
            print(f"  [T{task_id} T={temp}] rep {rep+1}/{reps}: {ok_so_far}/{len(episodes)} ({100*ok_so_far/len(episodes):.1f}%) [{time.monotonic()-t0:.0f}s]", flush=True)

    n = len(episodes)
    n_ok = int(sum(e["full_success"] for e in episodes))
    per_init_sr = {str(k): round(100.0 * per_init_ok[k] / max(per_init_n[k], 1), 2) for k in val_inits}
    summary = {
        "task_id": int(task_id),
        "n_episodes": n,
        "n_success": n_ok,
        "full_success_pct": round(100.0 * n_ok / max(n, 1), 2),
        "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 1),
        "per_init_sr_pct": per_init_sr,
        "greedy": greedy_res,
        "wall_sec": round(time.monotonic() - t0, 1),
    }
    return {"summary": summary, "episodes": episodes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--temp", type=float, default=1.6)
    ap.add_argument("--base-seed", type=int, default=77777)
    ap.add_argument("--no-greedy", action="store_true")
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()

    val_inits = list(range(30, 40))
    out = {
        "protocol": f"RePop-OPD unified val [30..39] x {args.reps} shared seeds = {10*args.reps} episodes at T={args.temp} on Task {args.task_id}; test [40..49] strictly untouched",
        "task_id": int(args.task_id), "temp": args.temp, "reps": args.reps, "base_seed": args.base_seed, "models": {},
    }
    for spec in args.models:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        print(f"\n=== UNIFIED T{args.task_id} n={10*args.reps} EVAL: {name} ({kind}:{path}) ===", flush=True)
        w = load_wrapper(kind, path, args.student_dir, args.teacher_dir)
        out["models"][name] = {
            "kind": kind, "path": path,
            **eval_task_n200(w, args.task_id, val_inits, reps=args.reps, temp=args.temp, base_seed=args.base_seed, include_greedy=(not args.no_greedy)),
        }
        print("  SUMMARY:", out["models"][name]["summary"], flush=True)
        del w
        gc.collect()
        import torch
        torch.cuda.empty_cache()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"SAVED -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
