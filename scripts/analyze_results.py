"""Offline reproducible result summarizer for VLA-SRPO (Phase 0, Phase 2A, Diag 0, Diag 1)."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def show_phase0():
    print("=" * 80)
    print("PHASE 0: LIBERO-10 (20 INITS/TASK) BASELINE BENCHMARKS")
    print("=" * 80)
    p0 = RES / "phase0"
    for fn in [
        "oft_student_1traj_T0p0_all10.csv",
        "teacher8_T1p6_all10.csv",
        "student_T0p0_gpu0.csv",
        "student_T0p0_gpu1.csv",
        "oft_stu_T5_T1p0.csv",
        "oft_stu_T5_T1p6.csv",
    ]:
        p = p0 / fn
        if not p.exists():
            continue
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        by_t = {}
        for r in rows:
            by_t.setdefault(int(r["task_id"]), []).append(int(r.get("success", r.get("ok", 0))))
        ok = sum(sum(v) for v in by_t.values())
        n = sum(len(v) for v in by_t.values())
        per = " ".join(f"T{t}:{sum(v)}/{len(v)}" for t, v in sorted(by_t.items()))
        print(f"  {fn:34s} | {ok:3d}/{n:<3d} ({100*ok/max(n,1):5.1f}%) | {per}")


def show_phase2a():
    print("\n" + "=" * 80)
    print("PHASE 2A: T5 12-ROUND COMPARISON (v1 ENGINE, B=8/B=4 DRIFT EXPOSED)")
    print("=" * 80)
    p2a = RES / "phase2a_t5_v1"
    for mode in ("full_opd", "hard_routing", "grpo", "grpo_fail_opd"):
        ev = list(csv.DictReader((p2a / mode / "eval.csv").open("r", encoding="utf-8")))
        ms = [json.loads(l) for l in (p2a / mode / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        srs = " -> ".join(f"{100*float(r['sr']):.0f}%" for r in ev)
        tot_q = sum(m["teacher_query_chunks"] for m in ms)
        tot_c = sum(m["total_chunks"] for m in ms)
        save = 100.0 * (1.0 - tot_q / max(tot_c, 1))
        st0_max = max(m.get("step0_ratio_max_err", 0.0) or 0.0 for m in ms)
        af_pct = 100.0 * sum(m["n_all_fail_groups"] for m in ms) / max(sum(m["n_all_fail_groups"] + m["n_mixed_groups"] + m["n_all_succ_groups"] for m in ms), 1)
        print(f"  {mode:15s} | Val(R0..R12): {srs:42s} | tea={tot_q:5d}/{tot_c:<5d} (save={save:5.1f}%) | all_fail={af_pct:4.1f}% | max_st0={st0_max:.2f}")


def show_diag0():
    print("\n" + "=" * 80)
    print("PHASE 2-DIAG 0: TASK RE-SCREENING (FIXED B=4, TRAIN 0-29, VAL 30-39)")
    print("=" * 80)
    d0 = RES / "phase2_diag0"
    for tid in (2, 3, 5):
        d = json.loads((d0 / f"student_T{tid}.json").read_text(encoding="utf-8"))
        print(
            f"  Student T{tid} | TrGr={d['train_greedy_ok']:2d}/30 ({100*d['train_greedy_sr']:4.1f}%) "
            f"| VaGr={d['val_greedy_ok']:2d}/10 ({100*d['val_greedy_sr']:4.1f}%) "
            f"| Roll(T=0.7)={d['rollout_ok']:2d}/80 ({100*d['rollout_sr']:4.1f}%) "
            f"| F/M/S={d['n_all_fail_groups']}/{d['n_mixed_groups']}/{d['n_all_succ_groups']} "
            f"| HR_save={d['hard_routing_saving_pct']:4.1f}% | TR_save={d['temporal_routing_saving_pct']:4.1f}% | ent={d['student_ent_mean']:.3f}"
        )
    td = json.loads((d0 / "teacher_T235.json").read_text(encoding="utf-8"))
    for tid in ("2", "3", "5"):
        parts = [f"{k}: All40={100*v['all_0_39_sr']:.1f}% (Va={v['val_ok']}/10)" for k, v in td["tasks"][tid].items()]
        print(f"  Teacher T{tid} | " + " | ".join(parts))


def show_diag1():
    print("\n" + "=" * 80)
    print("PHASE 2-DIAG 1: FULL_OPD VERIFICATION (v2 ENGINE, FIXED B=4, 8 ROUNDS)")
    print("=" * 80)
    d1 = RES / "phase2_diag1"
    for name in ("T2_full_opd_sampled_ppo", "T2_full_opd_exact_fkl", "T5_full_opd_sampled_ppo", "T5_full_opd_exact_fkl"):
        ev = list(csv.DictReader((d1 / name / "eval.csv").open("r", encoding="utf-8")))
        ms = [json.loads(l) for l in (d1 / name / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        srs = " -> ".join(f"{int(r['ok'])}/{int(r['n'])}" for r in ev)
        tot_st = sum(m["opt_steps"] for m in ms)
        stops = sum(int(m["kl_stopped"]) for m in ms)
        st0_max = max((m["step0_ratio_max_err"] or 0.0) for m in ms)
        print(
            f"  {name:24s} | Val(R0..R8): {srs:30s} | RKL {float(ev[0]['val_stu_tea_rkl']):.3f}->{float(ev[-1]['val_stu_tea_rkl']):.3f} "
            f"| FKL {float(ev[0]['val_stu_tea_fkl']):.2f}->{float(ev[-1]['val_stu_tea_fkl']):.2f} "
            f"| am {100*float(ev[0]['val_argmax_match']):4.1f}%->{100*float(ev[-1]['val_argmax_match']):4.1f}% "
            f"| st={tot_st:2d}/32 stop={stops}/8 st0={st0_max:.6f}"
        )


if __name__ == "__main__":
    show_phase0()
    show_phase2a()
    show_diag0()
    show_diag1()
