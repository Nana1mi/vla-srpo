"""Mechanism Probe: Does Student Hidden-State Cosine Similarity Predict Real 439-LoRA OPD Gradient Similarity?

Runs in ~90 seconds on a single GPU (zero training, frozen Student R0 with LoRA r=32/a=16 initialized
identically to training). On N=64 real states (4 trajectories x 16 chunks) from val [30..39] banks
(T6 and T2; test [40..49] strictly untouched), computes for every state s_i:
  1. Student 4096-d pre-lm_head hidden vector h_i
  2. Exact analytical logit-space Exact-RKL gradient dL/dz_i in R^{56 x 256}
  3. Exact lm_head LoRA gradient g_lmhead_i (lora_A + lora_B)
  4. Full 438-module Transformer Backbone LoRA gradient g_backbone_i (projected via deterministic
     Rademacher JL matrix D=4096 on GPU -> std error ~0.015, PLUS exact unprojected last-2-layer
     LoRA gradient for ground-truth sanity check!)

Tests:
  - Correlation (Spearman & Pearson) between cos(h_i, h_j) and real OPD gradient cosine similarities
    overall, within-trajectory, cross-trajectory, AND controlling for temporal distance |t_i - t_j|!
  - Direct selector redundancy & effective gradient rank comparison (Random vs Top-K V-SRPO vs
    Unweighted FL vs Value-Weighted FL at B=30%) on the REAL 439-LoRA OPD gradients!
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
from analyze_loto_bank_coverage import _fit_ridge, _pred_ridge  # noqa: E402
from probe_submodular_selectors_offline import _run_selector  # noqa: E402


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a, kind='mergesort')).astype(np.float64)
    rb = np.argsort(np.argsort(b, kind='mergesort')).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 1e-12 else 0.0


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a.astype(np.float64) - float(np.mean(a))
    bc = b.astype(np.float64) - float(np.mean(b))
    den = float(np.sqrt((ac * ac).sum() * (bc * bc).sum()))
    return float((ac * bc).sum() / den) if den > 1e-12 else 0.0


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank-based partial correlation between x and y controlling for z (e.g., temporal gap |t_i - t_j|)."""
    rx = np.argsort(np.argsort(x, kind='mergesort')).astype(np.float64)
    ry = np.argsort(np.argsort(y, kind='mergesort')).astype(np.float64)
    rz = np.argsort(np.argsort(z, kind='mergesort')).astype(np.float64)
    rz_c = rz - rz.mean()
    denom_z = float((rz_c * rz_c).sum())
    if denom_z < 1e-12:
        return _spearman(x, y)
    ex = (rx - rx.mean()) - (float(((rx - rx.mean()) * rz_c).sum()) / denom_z) * rz_c
    ey = (ry - ry.mean()) - (float(((ry - ry.mean()) * rz_c).sum()) / denom_z) * rz_c
    return _pearson(ex, ey)


def _cos_mat(M: np.ndarray) -> np.ndarray:
    M = M.astype(np.float64)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    Mn = M / np.maximum(norms, 1e-12)
    return Mn @ Mn.T


def _eff_rank(G_cos: np.ndarray) -> float:
    """Effective rank exp(H(eigenvalues)) of a PSD cosine-similarity matrix (max = k if orthogonal, 1 if collinear)."""
    evals = np.linalg.eigvalsh(G_cos)
    evals = np.maximum(evals, 0.0)
    s = float(evals.sum())
    if s <= 1e-12:
        return 0.0
    p = evals / s
    p = p[p > 1e-12]
    return float(math.exp(-float((p * np.log(p)).sum())))


def probe_task(
    student: eng.OpenVLAOFTModelWrapper,
    bank_path: Path,
    loto_train_path: Path,
    loto_val_path: Path,
    n_trajs: int = 4,
    temp: float = 1.6,
    jl_dim: int = 4096,
):
    torch = student.torch
    t0 = time.monotonic()
    bank = np.load(bank_path, allow_pickle=False)
    va = np.load(loto_val_path, allow_pickle=False)
    tr = np.load(loto_train_path, allow_pickle=False)
    tid = int(bank['task_id'])
    instruction = str(bank['instruction'])
    p_cpu = student.encode_prompt_cpu(instruction)

    # Pick n_trajs diverse trajectories (16 states each -> 64 states); if task has both succ & fail, pick 2 succ + 2 fail
    succ_per_traj = va['traj_succs'].reshape(40, 16)[:, 0]
    s_idx = np.flatnonzero(succ_per_traj > 0.5)
    f_idx = np.flatnonzero(succ_per_traj < 0.5)
    if len(s_idx) >= 2 and len(f_idx) >= 2:
        chosen_trajs = np.concatenate([s_idx[:2], f_idx[:2]])
    else:
        chosen_trajs = np.arange(n_trajs)
    state_idxs = np.concatenate([np.arange(ti * 16, (ti + 1) * 16) for ti in chosen_trajs])
    N = len(state_idxs)
    traj_ids = np.repeat(np.arange(len(chosen_trajs)), 16)
    pos_ids = np.tile(np.arange(16), len(chosen_trajs))

    # Fit within-task Ridge on train [0..29] so we also compare real V-SRPO vs Value-Weighted FL selectors
    X_tr = np.concatenate([tr['hidden'].astype(np.float64), tr['stats14'].astype(np.float64)], axis=1)
    X_va = np.concatenate([va['hidden'][state_idxs].astype(np.float64), va['stats14'][state_idxs].astype(np.float64)], axis=1)
    m_h = _fit_ridge(X_tr, tr['ht'].astype(np.float64), alpha=5000.0)
    m_d = _fit_ridge(X_tr, np.log1p(np.maximum(tr['rkl'].astype(np.float64), 0.0)), alpha=5000.0)
    ht_hat = _pred_ridge(X_va, m_h)
    ld_hat = _pred_ridge(X_va, m_d)
    v_hat = np.maximum(0.0, np.expm1(np.clip(ld_hat, -5.0, 10.0))) * np.exp(-np.clip(ht_hat, 0.0, 20.0))
    v_true = va['v'][state_idxs].astype(np.float64)
    ht_true = va['ht'][state_idxs].astype(np.float64)

    # Identify LoRA parameter slices: lm_head vs full 438-module backbone vs exact last-2-layers
    named_lora = [(n, p) for n, p in student.model.named_parameters() if p.requires_grad]
    lm_params = [(n, p) for n, p in named_lora if 'lm_head' in n]
    bb_params = [(n, p) for n, p in named_lora if 'lm_head' not in n]
    last2_params = [(n, p) for n, p in bb_params if ('.30.' in n or '.31.' in n)]

    n_lm = sum(p.numel() for _, p in lm_params)
    n_bb = sum(p.numel() for _, p in bb_params)
    n_l2 = sum(p.numel() for _, p in last2_params)
    print(f"[GradProbe T{tid}] N={N} states | LoRA params: total={n_lm+n_bb:,}, lm_head={n_lm:,}, backbone={n_bb:,}, last2={n_l2:,}", flush=True)

    # Deterministic GPU Rademacher/Gaussian sketch indices per backbone tensor (CountSketch: exact unbiased inner product, O(nnz) time!)
    rng_cs = np.random.default_rng(12345)
    cs_hash = []
    cs_sign = []
    dev = next(student.model.parameters()).device
    for _, p in bb_params:
        sz = p.numel()
        h_idx = torch.from_numpy(rng_cs.integers(0, jl_dim, size=sz, dtype=np.int64)).to(dev)
        sgn = torch.from_numpy(rng_cs.choice([-1.0, 1.0], size=sz).astype(np.float32)).to(dev)
        cs_hash.append(h_idx)
        cs_sign.append(sgn)

    H_mat = np.zeros((N, 4096), dtype=np.float32)
    G_logit = np.zeros((N, 56 * 256), dtype=np.float32)
    G_lm = np.zeros((N, n_lm), dtype=np.float16)
    G_last2 = np.zeros((N, n_l2), dtype=np.float16)
    G_bb_cs = np.zeros((N, jl_dim), dtype=np.float32)
    grad_norms = np.zeros(N, dtype=np.float64)

    student.model.eval()
    imgs = bank['imgs']
    tea_lps = bank['tea_lp_1p6']

    for idx_loc, si in enumerate(state_idxs):
        student.model.zero_grad(set_to_none=True)
        img_i = imgs[int(si)]
        t_lp = torch.from_numpy(tea_lps[int(si)].astype(np.float32)).to(dev)  # [8, 7, 256]

        logits, h_mean = student.forward_chunk_logits([img_i], p_cpu, fixed_batch_size=1, return_hidden=True)
        lp = (logits[0].float() / float(temp)).log_softmax(dim=-1)  # [8, 7, 256]
        p_prob = lp.exp()
        rkl_per_tok = (p_prob * (lp - t_lp)).sum(dim=-1)  # [8, 7]
        loss = rkl_per_tok.mean()
        loss.backward()

        # 1. Hidden state
        H_mat[idx_loc] = h_mean[0].detach().float().cpu().numpy()

        # 2. Exact analytical logit-space gradient dL/dz = (1/56T) * p * ((lp - t_lp) - RKL)
        with torch.no_grad():
            dL_dz = p_prob * ((lp - t_lp) - rkl_per_tok.unsqueeze(-1))
            G_logit[idx_loc] = dL_dz.reshape(-1).cpu().numpy()

            # 3. Exact lm_head LoRA grad
            lm_flat = torch.cat([
                (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=dev, dtype=p.dtype))
                for _, p in lm_params
            ]).to(torch.float16).cpu().numpy()
            G_lm[idx_loc] = lm_flat

            # 4. Exact last-2-layer LoRA grad
            l2_flat = torch.cat([
                (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=dev, dtype=p.dtype))
                for _, p in last2_params
            ]).to(torch.float16).cpu().numpy()
            G_last2[idx_loc] = l2_flat

            # 5. Full Backbone LoRA grad via exact CountSketch (D=4096)
            sketch = torch.zeros(jl_dim, device=dev, dtype=torch.float32)
            sq_norm = 0.0
            n_nonnull = 0
            for (_, p), h_idx, sgn in zip(bb_params, cs_hash, cs_sign):
                if p.grad is None:
                    continue
                n_nonnull += 1
                g = p.grad.detach().float().reshape(-1)
                sq_norm += float((g * g).sum().item())
                sketch.scatter_add_(0, h_idx, g * sgn)
            if idx_loc == 0:
                print(f"  [GradProbe T{tid}] non-null backbone LoRA tensors: {n_nonnull}/{len(bb_params)}", flush=True)
            G_bb_cs[idx_loc] = sketch.cpu().numpy()
            grad_norms[idx_loc] = math.sqrt(sq_norm + float((lm_flat.astype(np.float32) ** 2).sum()))

        if (idx_loc + 1) % 16 == 0:
            print(f"  T{tid}: {idx_loc+1}/{N} grads computed ({time.monotonic()-t0:.1f}s)", flush=True)

    student.model.zero_grad(set_to_none=True)

    # Cosine similarity matrices
    C_h = _cos_mat(H_mat)
    C_logit = _cos_mat(G_logit)
    C_lm = _cos_mat(G_lm.astype(np.float32))
    C_l2 = _cos_mat(G_last2.astype(np.float32))
    C_bb = _cos_mat(G_bb_cs)

    # Upper triangle masks: all pairs, within-traj pairs, cross-traj pairs
    iu, ju = np.triu_indices(N, k=1)
    same_traj = (traj_ids[iu] == traj_ids[ju])
    diff_traj = ~same_traj
    tdist = np.abs(pos_ids[iu] - pos_ids[ju]).astype(np.float64)

    # Sanity check: CountSketch backbone vs exact last-2-layers
    cs_vs_l2 = _spearman(C_bb[iu, ju], C_l2[iu, ju])

    corr = {'backbone_cs_vs_exact_last2_spearman': round(cs_vs_l2, 4)}
    for gname, Cg in [('logit_rkl_grad', C_logit), ('lm_head_lora_grad', C_lm), ('last2_exact_lora_grad', C_l2), ('backbone_438_lora_grad', C_bb)]:
        xh = C_h[iu, ju]
        yg = Cg[iu, ju]
        corr[gname] = {
            'all_spearman': round(_spearman(xh, yg), 4),
            'all_pearson': round(_pearson(xh, yg), 4),
            'within_traj_spearman': round(_spearman(xh[same_traj], yg[same_traj]), 4),
            'within_traj_partial_ctrl_tdist': round(_partial_spearman(xh[same_traj], yg[same_traj], tdist[same_traj]), 4),
            'cross_traj_spearman': round(_spearman(xh[diff_traj], yg[diff_traj]), 4),
            'adj_dt1_mean_grad_cos': round(float(yg[same_traj & (tdist == 1)].mean()), 4),
            'far_dt8plus_mean_grad_cos': round(float(yg[same_traj & (tdist >= 8)].mean()), 4),
        }

    # Direct selector comparison on REAL 439-LoRA OPD gradients (B=30% -> k=19/64)
    S_pos = np.maximum(0.0, C_h)
    k = max(2, int(round(0.30 * N)))
    sel_eval = {}
    for m in ('random', 'topk_vsrpo', 'topk_pure', 'fl_unweighted', 'fl_val_weighted', 'fl_val_w_pure'):
        n_reps = 10 if m not in ('topk_pure', 'fl_val_w_pure') else 1
        rows = []
        for rep in range(n_reps):
            rng = np.random.default_rng(777 + 19 * tid + rep)
            msk = _run_selector(m, S_pos, v_true, v_hat, k, rng)
            idx = np.flatnonzero(msk)
            sub_bb = C_bb[np.ix_(idx, idx)]
            sub_l2 = C_l2[np.ix_(idx, idx)]
            sub_lm = C_lm[np.ix_(idx, idx)]
            # Off-diagonal mean & max (nearest-neighbor) real OPD gradient cosine similarity
            off = ~np.eye(len(idx), dtype=bool)
            bb_nn = float(np.where(off, sub_bb, -2.0).max(axis=1).mean())
            bb_pair = float(sub_bb[off].mean())
            l2_nn = float(np.where(off, sub_l2, -2.0).max(axis=1).mean())
            l2_pair = float(sub_l2[off].mean())
            lm_nn = float(np.where(off, sub_lm, -2.0).max(axis=1).mean())
            eff_r_bb = _eff_rank(sub_bb)
            eff_r_l2 = _eff_rank(sub_l2)
            # True gradient coverage: how well selected gradients cover ALL N gradients in cosine similarity
            grad_fl_cov_bb = float(np.maximum(0.0, C_bb[:, idx]).max(axis=1).mean())
            grad_fl_cov_l2 = float(np.maximum(0.0, C_l2[:, idx]).max(axis=1).mean())
            top_ora = np.argsort(v_true)[-k:]
            v_cap = 100.0 * float(v_true[idx].sum()) / max(float(v_true[top_ora].sum()), 1e-12)
            rows.append({
                'val_cap_pct': v_cap,
                'sel_mean_ht': float(ht_true[idx].mean()),
                'bb_grad_nn_cos': bb_nn,
                'bb_grad_pair_cos': bb_pair,
                'l2_grad_nn_cos': l2_nn,
                'l2_grad_pair_cos': l2_pair,
                'lm_grad_nn_cos': lm_nn,
                'bb_eff_rank': eff_r_bb,
                'l2_eff_rank': eff_r_l2,
                'bb_grad_fl_cov': grad_fl_cov_bb,
                'l2_grad_fl_cov': grad_fl_cov_l2,
            })
        sel_eval[m] = {kk: round(float(np.mean([r[kk] for r in rows])), 4) for kk in rows[0]}

    return {
        'task_id': tid,
        'n_states': N,
        'chosen_trajs': chosen_trajs.tolist(),
        'wall_sec': round(time.monotonic() - t0, 1),
        'correlations_hidden_vs_opd_grad': corr,
        'selector_real_grad_redundancy': sel_eval,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--student-dir', required=True)
    ap.add_argument('--diag-dir', required=True)
    ap.add_argument('--loto-dir', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--tasks', default='6,2')
    args = ap.parse_args()

    student = eng.OpenVLAOFTModelWrapper(
        args.student_dir, is_student=True, lora_rank=32, lora_alpha=16,
        grad_ckpt=True, allow_offload=False,
    )
    student.to_gpu()

    res = {'protocol': 'Exact 439-LoRA OPD gradient similarity vs Student 4096-d hidden similarity on val [30..39] banks (64 states/task); test [40..49] untouched', 'tasks': {}}
    for ts in args.tasks.split(','):
        tid = int(ts.strip())
        res['tasks'][f'T{tid}'] = probe_task(
            student,
            Path(args.diag_dir) / f'diag_bank_T{tid}_val640.npz',
            Path(args.loto_dir) / f'loto_train_T{tid}_inits0_29.npz',
            Path(args.loto_dir) / f'loto_val_T{tid}_inits30_39.npz',
        )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'\nSAVED -> {args.out_json}', flush=True)
    for tk, td in res['tasks'].items():
        print(f'\n=== {tk} HIDDEN COSINE vs REAL OPD GRADIENT COSINE ===')
        for gname, cd in td['correlations_hidden_vs_opd_grad'].items():
            if isinstance(cd, dict):
                print(f"  {gname:24s}: all_sp={cd['all_spearman']:.3f} (r={cd['all_pearson']:.3f}) | within_sp={cd['within_traj_spearman']:.3f} (ctrl_dt={cd['within_traj_partial_ctrl_tdist']:.3f}) | cross_sp={cd['cross_traj_spearman']:.3f} | dt=1:{cd['adj_dt1_mean_grad_cos']:.3f} vs dt>=8:{cd['far_dt8plus_mean_grad_cos']:.3f}")
            else:
                print(f"  {gname}: {cd}")
        print(f'=== {tk} SELECTOR REAL 439-LoRA GRADIENT REDUNDANCY & EFF-RANK (B=30%, k=19/64) ===')
        print(f"  {'Selector':16s} | {'ValCap%':7s} | {'meanHT':6s} | {'BB_NN↓':6s} | {'BB_Pr↓':6s} | {'L2_NN↓':6s} | {'BB_Rk↑':6s} | {'L2_Rk↑':6s} | {'BB_Cov↑':7s}")
        for m, sd in td['selector_real_grad_redundancy'].items():
            print(f"  {m:16s} | {sd['val_cap_pct']:6.1f}% | {sd['sel_mean_ht']:6.3f} | {sd['bb_grad_nn_cos']:.4f} | {sd['bb_grad_pair_cos']:.4f} | {sd['l2_grad_nn_cos']:.4f} | {sd['bb_eff_rank']:6.2f} | {sd['l2_eff_rank']:6.2f} | {sd['bb_grad_fl_cov']:.4f}")


if __name__ == '__main__':
    main()
