"""Offline Within-Stratum & Feature-Ablation Router Diagnostic (Zero VLA Retraining).

Evaluates 5-Fold Cross-Init CV (val inits 30..39 -> 5 folds of 2 unseen inits each) on the shared
640-state validation bank for the exact pre-registered V-SRPO target:
    v_t = D_RKL(P_t || Q_t) * exp(-H(Q_t))
comparing 5 feature sets:
  1. stats14_only       : 14-d student self-stats (7 per-dim entropy + 7 per-dim max-prob)
  2. time_outcome_only  : (rel_pos u, outcome R, u*R) — coarse stage shortcut control!
  3. hidden4096_only    : 4096-d detached student mean action hidden state h_t
  4. hidden_plus_stats14: exact V-SRPO features [h_t (4096), z_t (14)] (NO u, NO R)
  5. stats14_plus_uR    : 14-d stats + (u, R, u*R)

Uses the EXACT Dual-Head Ridge Router formulation (Head 1: H_T, Head 2: log1p(RKL), expm1 * exp(-H_T))
and reports BOTH global metrics AND strictly WITHIN-STRATUM Spearman/Pearson/R^2 across all 6 strata
(succ_early, succ_mid, succ_late, fail_early, fail_mid, fail_late) plus Top-30% & Top-65% Oracle capture!
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import libero10_srpo_opd_v2 as eng

LN256 = math.log(256.0)
STRATA_ORDER = ["succ_early", "succ_mid", "succ_late", "fail_early", "fail_mid", "fail_late"]


def eval_dual_head_cv(X: np.ndarray, rkl: np.ndarray, ht: np.ndarray, inits: np.ndarray, alpha: float):
    folds = [[30, 31], [32, 33], [34, 35], [36, 37], [38, 39]]
    v_hat = np.zeros(len(rkl), dtype=np.float64)
    ht_hat = np.zeros(len(rkl), dtype=np.float64)
    ld_hat = np.zeros(len(rkl), dtype=np.float64)
    for test_inits in folds:
        te = np.isin(inits, test_inits)
        tr = ~te
        rtr = eng.DualHeadRidgeRouter(ridge_alpha=alpha, eta_h=1.0, eta_d=1.0, buffer_max=10000)
        rtr.add_and_fit(X[tr], rkl[tr], ht[tr], round_idx=1)
        vh, hh, lh, _ = rtr.predict(X[te])
        v_hat[te] = vh
        ht_hat[te] = hh
        ld_hat[te] = lh
    return v_hat, ht_hat, ld_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--bank-path", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--lora-path", default="", help="Optional LoRA checkpoint (empty = Student R0)")
    args = ap.parse_args()

    t0 = time.monotonic()
    raw = np.load(args.bank_path, allow_pickle=False)
    imgs = list(raw["imgs"])
    inst = str(raw["instruction"])
    tea_lp = raw["tea_lp_1p6"].astype(np.float32)  # [640, 8, 7, 256]
    inits = raw["init_ids"]
    succs = raw["traj_succs"]
    stages = raw["stage_ids"]
    rel_pos = raw["rel_pos"].astype(np.float32)
    st_names = ["early", "mid", "late"]
    tags = np.array([f"{'succ' if int(sc)==1 else 'fail'}_{st_names[int(sg)]}" for sc, sg in zip(succs, stages)])

    student = eng.OpenVLAOFTModelWrapper(
        args.student_dir, is_student=bool(args.lora_path),
        lora_init_path=(args.lora_path or None), grad_ckpt=False, allow_offload=False,
    )
    student.to_gpu()
    student.model.eval()
    p_cpu = student.encode_prompt_cpu(inst)
    torch = student.torch

    h_list, s14_list, rkl_list, ht_list, v_list = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(imgs), 4):
            e = min(s + 4, len(imgs))
            logits, h_mean = student.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=4, return_hidden=True)
            lp_all = (logits / 1.6).log_softmax(dim=-1)
            probs = lp_all.exp()
            per_dim_ent = (-(probs * lp_all).sum(dim=-1)).mean(dim=1)
            per_dim_maxp = probs.max(dim=-1).values.mean(dim=1)
            s14 = torch.cat([per_dim_ent, per_dim_maxp], dim=-1).cpu().numpy().astype(np.float32)
            h_list.append(h_mean.cpu().numpy().astype(np.float32))
            s14_list.append(s14)
            s_lp_np = lp_all.cpu().numpy()
            for loc_i in range(e - s):
                rkl_i, ht_i, v_i = eng.compute_exact_chunk_rkl_ht(
                    s_lp_np[loc_i], tea_lp[s + loc_i], np.ones((8, 7), dtype=bool),
                )
                rkl_list.append(rkl_i)
                ht_list.append(ht_i)
                v_list.append(v_i)

    H = np.concatenate(h_list, axis=0)      # [640, 4096]
    Z14 = np.concatenate(s14_list, axis=0)  # [640, 14]
    UR = np.stack([rel_pos, succs.astype(np.float32), rel_pos * succs.astype(np.float32)], axis=1)
    rkl = np.asarray(rkl_list, dtype=np.float64)
    ht = np.asarray(ht_list, dtype=np.float64)
    v_true = np.asarray(v_list, dtype=np.float64)
    log_rkl = np.log1p(np.maximum(rkl, 0.0))

    configs = {
        "stats14_only": (Z14, 10.0),
        "time_outcome_only": (UR, 1.0),
        "stats14_plus_uR": (np.concatenate([Z14, UR], axis=1), 10.0),
        "hidden4096_only": (H, 5000.0),
        "hidden_plus_stats14": (np.concatenate([H, Z14], axis=1), 5000.0),
    }

    out = {"lora_path": args.lora_path, "n_states": int(len(rkl)), "per_stratum_gt": {}, "models": {}}
    for st in STRATA_ORDER:
        m = (tags == st)
        out["per_stratum_gt"][st] = {
            "n": int(m.sum()), "mean_v": float(v_true[m].mean()), "std_v": float(v_true[m].std()),
            "mean_ht": float(ht[m].mean()), "mean_rkl": float(rkl[m].mean()),
        }

    k30 = int(round(0.30 * len(v_true)))
    k65 = int(round(0.65 * len(v_true)))
    ora30 = float(np.sort(v_true)[-k30:].sum())
    ora65 = float(np.sort(v_true)[-k65:].sum())

    for cname, (X, alpha) in configs.items():
        vh, hh, lh = eval_dual_head_cv(X, rkl, ht, inits, alpha)
        p30 = np.argsort(vh, kind="mergesort")[-k30:]
        p65 = np.argsort(vh, kind="mergesort")[-k65:]
        entry = {
            "alpha": alpha,
            "global": {
                "spearman_v": eng._spearman_np(vh, v_true),
                "pearson_v": eng._pearson_np(vh, v_true),
                "r2_v": eng._r2_np(v_true, vh),
                "spearman_ht": eng._spearman_np(hh, ht),
                "r2_ht": eng._r2_np(ht, hh),
                "spearman_log_rkl": eng._spearman_np(lh, log_rkl),
                "r2_log_rkl": eng._r2_np(log_rkl, lh),
                "top30_capture_pct": 100.0 * float(v_true[p30].sum() / ora30),
                "top30_lift_vs_rand": float(v_true[p30].mean() / v_true.mean()),
                "top65_capture_pct": 100.0 * float(v_true[p65].sum() / ora65),
            },
            "within_stratum": {},
        }
        print(
            f"\n[{cname:20s}] GLOBAL: spV={entry['global']['spearman_v']:.3f} R2_v={entry['global']['r2_v']:.3f} "
            f"spH={entry['global']['spearman_ht']:.3f} R2_H={entry['global']['r2_ht']:.3f} "
            f"spD={entry['global']['spearman_log_rkl']:.3f} R2_D={entry['global']['r2_log_rkl']:.3f} | "
            f"Top30_cap={entry['global']['top30_capture_pct']:.1f}% ({entry['global']['top30_lift_vs_rand']:.2f}x)",
            flush=True,
        )
        for st in STRATA_ORDER:
            m = (tags == st)
            ws = {
                "n": int(m.sum()),
                "spearman_v": eng._spearman_np(vh[m], v_true[m]),
                "spearman_ht": eng._spearman_np(hh[m], ht[m]),
                "spearman_log_rkl": eng._spearman_np(lh[m], log_rkl[m]),
                "r2_v": eng._r2_np(v_true[m], vh[m]),
            }
            entry["within_stratum"][st] = ws
            spv = "null" if ws["spearman_v"] is None else f"{ws['spearman_v']:.3f}"
            sph = "null" if ws["spearman_ht"] is None else f"{ws['spearman_ht']:.3f}"
            spd = "null" if ws["spearman_log_rkl"] is None else f"{ws['spearman_log_rkl']:.3f}"
            print(f"    {st:10s} (n={ws['n']:3d}): spV={spv:>6s}  spH={sph:>6s}  spD={spd:>6s}", flush=True)
        out["models"][cname] = entry

    out["wall_sec"] = round(time.monotonic() - t0, 1)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSAVED {args.out_json} in {out['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
