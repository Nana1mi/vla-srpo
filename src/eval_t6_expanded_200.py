"""Expanded T6 R30 stochastic evaluation (10 val layouts [30..39] x 20 seeds = 200 episodes)
with per-step dual-object predicate transition tracking (ever_A/B, final_A/B, broke_A/B, order).

Strictly preserves the original pre-registered n=40 evaluation report (writes to a separate JSON)
and NEVER touches sealed test layouts [40..49].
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

KEY_A = "on_chocolate_pudding_1_living_room_table_plate_right_region"
KEY_B = "on_porcelain_mug_1_plate_1"


def eval_t6_200(model: eng.OpenVLAOFTModelWrapper, val_inits: list[int], reps: int = 20, temp: float = 1.6, base_seed: int = 77777, sub_batch: int = 4) -> dict:
    assert all(30 <= i <= 39 for i in val_inits), f"Refusing non-val inits: {val_inits}"
    t0 = time.monotonic()
    episodes = []
    for rep in range(reps):
        rng = np.random.default_rng(base_seed + rep * 1009)
        instruction, envs, obs_list = eng.make_libero10_envs(6, val_inits)
        p_cpu = model.encode_prompt_cpu(instruction)
        B = len(envs)
        done = [False] * B
        steps = [0] * B
        succ_step = [None] * B
        first_step = [{} for _ in range(B)]
        order = [[] for _ in range(B)]
        final_preds = [{} for _ in range(B)]
        e0 = envs[0].env
        goal_specs = [(pred, "_".join(str(x) for x in pred)) for pred in e0.parsed_problem["goal_state"]]
        try:
            while any(not d for d in done):
                active = [i for i, d in enumerate(done) if not d]
                batch_imgs = [eng.obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                env_acts, _, _, _ = model.sample_chunk_batch(batch_imgs, p_cpu, temp=temp, rng=rng, sub_batch=sub_batch)
                for bi, i in enumerate(active):
                    act_seq = env_acts[bi]
                    ei = envs[i].env
                    for k in range(eng.NUM_CHUNKS):
                        if done[i] or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
                        obs_list[i], _, env_done, _ = envs[i].step(act_seq[k].tolist())
                        steps[i] += 1
                        s_now = steps[i]
                        for pred, pname in goal_specs:
                            if pname not in first_step[i] and bool(ei._eval_predicate(pred)):
                                first_step[i][pname] = s_now
                                order[i].append(pname)
                        if envs[i].check_success():
                            succ_step[i] = s_now
                            done[i] = True
                            break
                        elif env_done or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
            for i in range(B):
                ei = envs[i].env
                for pred, pname in goal_specs:
                    final_preds[i][pname] = bool(ei._eval_predicate(pred))
        finally:
            for env in envs:
                env.close()

        for i, iid in enumerate(val_inits):
            ok = succ_step[i] is not None
            ever_a = KEY_A in first_step[i]
            ever_b = KEY_B in first_step[i]
            fin_a = bool(final_preds[i].get(KEY_A, False))
            fin_b = bool(final_preds[i].get(KEY_B, False))
            episodes.append({
                "rep": rep, "init_id": int(iid), "steps": int(steps[i]),
                "full_success": bool(ok), "succ_step": succ_step[i],
                "ever_A": ever_a, "ever_B": ever_b,
                "final_A": fin_a, "final_B": fin_b,
                "broke_A": bool(ever_a and not fin_a),
                "broke_B": bool(ever_b and not fin_b),
                "first_A_step": first_step[i].get(KEY_A),
                "first_B_step": first_step[i].get(KEY_B),
                "first_completed": ("A" if order[i][0] == KEY_A else "B") if order[i] else None,
            })
        if (rep + 1) % 5 == 0:
            ok_so_far = sum(e["full_success"] for e in episodes)
            print(f"  rep {rep+1}/{reps}: {ok_so_far}/{len(episodes)} ({100*ok_so_far/len(episodes):.1f}%) [{time.monotonic()-t0:.0f}s]", flush=True)

    n = len(episodes)
    summary = {
        "n_episodes": n,
        "full_success_pct": round(100.0 * sum(e["full_success"] for e in episodes) / n, 2),
        "final_A_pct": round(100.0 * sum(e["final_A"] for e in episodes) / n, 2),
        "final_B_pct": round(100.0 * sum(e["final_B"] for e in episodes) / n, 2),
        "only_A_pct": round(100.0 * sum(e["final_A"] and not e["final_B"] for e in episodes) / n, 2),
        "only_B_pct": round(100.0 * sum(e["final_B"] and not e["final_A"] for e in episodes) / n, 2),
        "both_AB_pct": round(100.0 * sum(e["final_A"] and e["final_B"] for e in episodes) / n, 2),
        "neither_pct": round(100.0 * sum((not e["final_A"]) and (not e["final_B"]) for e in episodes) / n, 2),
        "ever_A_pct": round(100.0 * sum(e["ever_A"] for e in episodes) / n, 2),
        "ever_B_pct": round(100.0 * sum(e["ever_B"] for e in episodes) / n, 2),
        "broke_A_count": int(sum(e["broke_A"] for e in episodes)),
        "broke_B_count": int(sum(e["broke_B"] for e in episodes)),
        "first_A_count": int(sum(e["first_completed"] == "A" for e in episodes)),
        "first_B_count": int(sum(e["first_completed"] == "B" for e in episodes)),
        "wall_sec": round(time.monotonic() - t0, 1),
    }
    return {"summary": summary, "episodes": episodes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--temp", type=float, default=1.6)
    ap.add_argument("--base-seed", type=int, default=77777)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()

    val_inits = list(range(30, 40))
    out = {
        "protocol": f"T6 expanded val [30..39] x {args.reps} shared seeds = {10*args.reps} episodes at T={args.temp}; test [40..49] strictly untouched; original n=40 retained separately",
        "temp": args.temp, "reps": args.reps, "base_seed": args.base_seed, "models": {},
    }
    for spec in args.models:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        print(f"\n=== EXPANDED T6 n={10*args.reps} EVAL: {name} ({kind}:{path}) ===", flush=True)
        w = load_wrapper(kind, path, args.student_dir, args.teacher_dir)
        out["models"][name] = {"kind": kind, "path": path, **eval_t6_200(w, val_inits, reps=args.reps, temp=args.temp, base_seed=args.base_seed)}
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
