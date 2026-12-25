"""Unified On-Policy RL + Routed Distillation Engine v2 for LIBERO-Long (OpenVLA-OFT Discrete 8-Chunk).

Preserves Phase 2A (`libero10_srpo_opd.py`) untouched; introduces all Phase 2A audit fixes:
  1. Strict Equal-Budget Temporal Routing (`stall_entropy`, `stall_random` w/o replacement, `stall_uniform`):
     All three share identical success/failure routing, dead-tail trimming, per-trajectory K_i,
     `fail_grpo_weight`, and trajectory-length normalization — varying ONLY which K_i chunks are queried.
  2. Valid Action Mask (`valid_action_mask [M, 8, 7]`): Masks unexecuted tail steps of final chunk
     from loss, KL, clip_frac, and OPD advantage statistics.
  3. Pre-Step KL Early Stop (zero 1-step lag): Checks `mb_kl > kl_stop` BEFORE `optimizer.step()`,
     discarding the overshooting update and recording `skipped_mb_kl`.
  4. Every-Round Step-0 Ratio Audit: Computes `step0_ratio_max_err` on EVERY round before step 0,
     recording `None` (JSON `null`) whenever `opt_steps == 0` (never silently `0.0`).
  5. Fixed-Size Rollout Sub-Batching (`--rollout-micro-batch`): Eliminates `B=8 vs B=4` BF16 kernel
     drift between rollout and Phase 3 training, plus optional `--recompute-old-lp` diagnostic.
  6. True Student-Teacher 256-bin Categorical Reverse-KL / Forward-KL Diagnostic on fixed validation
     states (with `diag_teacher_chunks` tracked strictly separately from training `cum_teacher_chunks`).
  7. Pluggable OPD Loss (`sampled_ppo`, `exact_rkl`, `exact_fkl`) & Independent Val/Test Split
     (`--eval-inits 30-39 --test-inits 40-49`, reporting final checkpoint & last-3-eval mean).
  8. Built-in CPU `--unit-test-routing` verifying exact budget parity across all temporal selectors.
"""
import argparse
import csv
import gc
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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

import numpy as np

LO, HI = 31744, 32000
ACTION_DIM = 7
NUM_CHUNKS = 8
N_ACT_TOKENS = ACTION_DIM * NUM_CHUNKS  # 56
DUMMY = [0.0] * 6 + [-1.0]
WAIT_STEPS = 10
MAX_STEPS = 520


@dataclass
class Trajectory:
    task_id: int
    init_id: int
    group_id: int
    instruction: str
    imgs: list[np.ndarray]          # M x [224, 224, 3] uint8
    token_ids: np.ndarray           # [M, 8, 7] int64
    old_log_probs: np.ndarray       # [M, 8, 7] float32
    valid_mask: np.ndarray          # [M, 8, 7] bool (True for actually executed env steps!)
    student_ent: np.ndarray         # [M] float32
    vis_diff: np.ndarray            # [M] float32
    act_disp: np.ndarray            # [M] float32
    reward: float                   # 0.0 or 1.0
    env_steps: int
    stu_hidden: Optional[np.ndarray] = None    # [M, 4096] float16 detached rollout mean action hidden
    stu_stats14: Optional[np.ndarray] = None   # [M, 14] float32 (7 per-dim ent + 7 per-dim max_p)
    stu_lp_all: Optional[np.ndarray] = None    # [M, 8, 7, 256] float16 rollout student 256-bin logprobs


LN256 = math.log(256.0)


def _spearman_np(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    ra = np.argsort(np.argsort(a, kind='mergesort'), kind='mergesort').astype(np.float64)
    rb = np.argsort(np.argsort(b, kind='mergesort'), kind='mergesort').astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 1e-12 else None


def _pearson_np(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    ac = a - a.mean()
    bc = b - b.mean()
    denom = float(np.sqrt((ac * ac).sum() * (bc * bc).sum()))
    return float((ac * bc).sum() / denom) if denom > 1e-12 else None


def _r2_np(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if len(y_true) < 3 or ss_tot < 1e-12:
        return None
    ss_res = float(((y_true - y_pred) ** 2).sum())
    return float(1.0 - ss_res / ss_tot)


def compute_exact_chunk_rkl_ht(
    stu_lp_all: np.ndarray,
    tea_lp_all: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Computes masked chunk-mean exact 256-bin RKL, teacher entropy H_T, and proxy value v = RKL * exp(-H_T)."""
    s_lp = np.asarray(stu_lp_all, dtype=np.float32)
    t_lp = np.asarray(tea_lp_all, dtype=np.float32)
    s_p = np.exp(s_lp)
    t_p = np.exp(t_lp)
    rkl_tok = np.maximum((s_p * (s_lp - t_lp)).sum(axis=-1), 0.0)
    ht_tok = np.clip(-(t_p * t_lp).sum(axis=-1), 0.0, LN256)
    vm = np.asarray(valid_mask, dtype=bool)
    if vm.any():
        rkl = float(rkl_tok[vm].mean())
        ht = float(ht_tok[vm].mean())
    else:
        rkl = float(rkl_tok.mean())
        ht = float(ht_tok.mean())
    v = float(rkl * math.exp(-ht))
    return rkl, ht, v


class DualHeadRidgeRouter:
    """Dual-head online closed-form exponentially-weighted Ridge router for V-SRPO.

    Strictly zero-lookahead pre-query features:
      x_t = [h_t (4096-d detached student mean action hidden), z_t (14-d student self entropy/max-prob)]
    NO trajectory outcome R, NO time index u_t, NO validation 640-state bank!

    Two heads with asymmetric round-recency decay:
      - Head 1 (H_T):       predicts teacher entropy H(Q_t) with slow decay eta_H (default 0.92)
      - Head 2 (log1p_RKL): predicts log(1 + D_RKL(P_t || Q_t)) with fast decay eta_D (default 0.75)

    Pre-query predicted value:
      v_hat = max(0, expm1(clip(y_hat_D, -1.0, 5.0))) * exp(-clip(y_hat_H, 0.0, ln 256))
    """

    def __init__(
        self,
        ridge_alpha: float = 5000.0,
        eta_h: float = 0.92,
        eta_d: float = 0.75,
        buffer_max: int = 4096,
        device: str = 'auto',
    ):
        self.ridge_alpha = float(ridge_alpha)
        self.eta_h = float(eta_h)
        self.eta_d = float(eta_d)
        self.buffer_max = int(buffer_max)
        self.device = str(device)
        self.last_backend: str = 'cpu'
        self.buf_x: list[np.ndarray] = []       # list of [N_r, D] float16
        self.buf_ht: list[np.ndarray] = []      # list of [N_r] float32
        self.buf_log_rkl: list[np.ndarray] = [] # list of [N_r] float32
        self.buf_round: list[np.ndarray] = []   # list of [N_r] int32
        self.fitted: bool = False
        # Fitted parameters for each head: (mu_x, sd_x, w_vec, y_mu)
        self._head_h = None
        self._head_d = None

    @property
    def buffer_size(self) -> int:
        return int(sum(len(a) for a in self.buf_ht))

    @staticmethod
    def build_features(stu_hidden: np.ndarray, stu_stats14: np.ndarray) -> np.ndarray:
        """Builds [N, 4110] float32 raw feature matrix (strictly detached numpy arrays)."""
        h = np.asarray(stu_hidden, dtype=np.float32)
        z = np.asarray(stu_stats14, dtype=np.float32)
        return np.concatenate([h, z], axis=1)

    @staticmethod
    def _fit_weighted_ridge_head(
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        alpha: float,
        device: str = 'auto',
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Exact closed-form weighted Ridge with unpenalized intercept (dual Woodbury when N <= D, primal otherwise).
        Uses GPU float64 torch.linalg.solve when device in ('auto','cuda') and CUDA is available, with exact CPU fallback.
        """
        if device in ('auto', 'cuda'):
            try:
                import torch
                if torch.cuda.is_available():
                    with torch.no_grad():
                        X64_t = torch.as_tensor(np.asarray(X, dtype=np.float64), dtype=torch.float64, device='cuda')
                        y64_t = torch.as_tensor(np.asarray(y, dtype=np.float64), dtype=torch.float64, device='cuda')
                        w_t = torch.as_tensor(np.asarray(weights, dtype=np.float64), dtype=torch.float64, device='cuda')
                        w_sum = torch.clamp(w_t.sum(), min=1e-12)
                        wn_t = w_t / w_sum
                        mu_x_t = (wn_t[:, None] * X64_t).sum(dim=0)
                        xc_t = X64_t - mu_x_t[None, :]
                        var_x_t = (wn_t[:, None] * (xc_t * xc_t)).sum(dim=0)
                        sd_x_t = torch.clamp(torch.sqrt(torch.clamp(var_x_t, min=0.0)), min=1e-5)
                        Z_t = xc_t / sd_x_t[None, :]

                        y_mu = float((wn_t * y64_t).sum().item())
                        yc_t = y64_t - y_mu
                        sw_t = torch.sqrt(torch.clamp(w_t, min=1e-12))
                        Zw_t = Z_t * sw_t[:, None]
                        yw_t = yc_t * sw_t

                        N, D = Z_t.shape
                        if N <= D:
                            K_t = Zw_t @ Zw_t.T
                            K_t.diagonal().add_(float(alpha))
                            dual_t = torch.linalg.solve(K_t, yw_t)
                            w_vec_t = Zw_t.T @ dual_t
                            del K_t, dual_t
                        else:
                            A_t = Zw_t.T @ Zw_t
                            A_t.diagonal().add_(float(alpha))
                            w_vec_t = torch.linalg.solve(A_t, Zw_t.T @ yw_t)
                            del A_t

                        mu_out = mu_x_t.float().cpu().numpy()
                        sd_out = sd_x_t.float().cpu().numpy()
                        w_out = w_vec_t.float().cpu().numpy()
                        del X64_t, y64_t, w_t, wn_t, mu_x_t, xc_t, var_x_t, sd_x_t, Z_t, yc_t, sw_t, Zw_t, yw_t, w_vec_t
                        torch.cuda.synchronize()
                        return mu_out, sd_out, w_out, float(y_mu)
            except Exception as exc:
                if device == 'cuda':
                    raise
                print(f'[RidgeRouter] CUDA fp64 solve failed ({exc}); falling back to CPU.', flush=True)

        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(w.sum())
        wn = w / max(w_sum, 1e-12)  # sums to 1 for weighted mean/var
        mu_x = (wn[:, None] * X64).sum(axis=0)
        xc = X64 - mu_x[None, :]
        var_x = (wn[:, None] * (xc * xc)).sum(axis=0)
        sd_x = np.maximum(np.sqrt(np.maximum(var_x, 0.0)), 1e-5)
        Z = xc / sd_x[None, :]

        y_mu = float((wn * y64).sum())
        yc = y64 - y_mu

        sw = np.sqrt(np.maximum(w, 1e-12))
        Zw = Z * sw[:, None]
        yw = yc * sw

        N, D = Z.shape
        if N <= D:
            # Exact dual Woodbury solve: (Zw Zw^T + alpha I_N) a = yw => w_vec = Zw^T a
            K = Zw @ Zw.T
            K[np.diag_indices(N)] += alpha
            dual = np.linalg.solve(K, yw)
            w_vec = Zw.T @ dual
        else:
            A = Zw.T @ Zw
            A[np.diag_indices(D)] += alpha
            w_vec = np.linalg.solve(A, Zw.T @ yw)
        return mu_x.astype(np.float32), sd_x.astype(np.float32), w_vec.astype(np.float32), float(y_mu)

    @staticmethod
    def _predict_head(head, X: np.ndarray) -> np.ndarray:
        mu_x, sd_x, w_vec, y_mu = head
        Z = (np.asarray(X, dtype=np.float32) - mu_x[None, :]) / sd_x[None, :]
        return (Z @ w_vec).astype(np.float64) + float(y_mu)

    def add_and_fit(
        self,
        X_new: np.ndarray,
        rkl_new: np.ndarray,
        ht_new: np.ndarray,
        round_idx: int,
    ) -> float:
        """Appends queried round labels (FIFO capped at buffer_max) and refits both heads; returns fit_sec."""
        t0 = time.monotonic()
        if len(rkl_new) > 0:
            self.buf_x.append(np.asarray(X_new, dtype=np.float16))
            self.buf_ht.append(np.asarray(ht_new, dtype=np.float32))
            self.buf_log_rkl.append(np.log1p(np.maximum(np.asarray(rkl_new, dtype=np.float32), 0.0)))
            self.buf_round.append(np.full(len(rkl_new), int(round_idx), dtype=np.int32))

        # Concatenate and enforce FIFO cap at buffer_max (retaining newest entries)
        X_all = np.concatenate(self.buf_x, axis=0)
        ht_all = np.concatenate(self.buf_ht, axis=0)
        ld_all = np.concatenate(self.buf_log_rkl, axis=0)
        rd_all = np.concatenate(self.buf_round, axis=0)
        if len(ht_all) > self.buffer_max:
            X_all = X_all[-self.buffer_max:]
            ht_all = ht_all[-self.buffer_max:]
            ld_all = ld_all[-self.buffer_max:]
            rd_all = rd_all[-self.buffer_max:]
        self.buf_x = [X_all]
        self.buf_ht = [ht_all]
        self.buf_log_rkl = [ld_all]
        self.buf_round = [rd_all]

        if len(ht_all) >= 16:
            age = np.maximum(int(round_idx) - rd_all, 0).astype(np.float64)
            w_h = np.power(self.eta_h, age)
            w_d = np.power(self.eta_d, age)
            X_f32 = X_all.astype(np.float32)
            self._head_h = self._fit_weighted_ridge_head(X_f32, ht_all, w_h, self.ridge_alpha, device=self.device)
            self._head_d = self._fit_weighted_ridge_head(X_f32, ld_all, w_d, self.ridge_alpha, device=self.device)
            self.fitted = True
        return time.monotonic() - t0

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Returns (v_hat, ht_hat, log_rkl_hat, predict_sec)."""
        t0 = time.monotonic()
        assert self.fitted and self._head_h is not None and self._head_d is not None
        ht_hat = self._predict_head(self._head_h, X)
        ld_hat = self._predict_head(self._head_d, X)
        rkl_hat = np.maximum(0.0, np.expm1(np.clip(ld_hat, -1.0, 5.0)))
        v_hat = rkl_hat * np.exp(-np.clip(ht_hat, 0.0, LN256))
        return v_hat, ht_hat, ld_hat, (time.monotonic() - t0)

    def save(self, path: Path) -> None:
        """Persists fitted Ridge heads (~64 KB) for post-training 439-LoRA exact gradient probing."""
        if not self.fitted or self._head_h is None or self._head_d is None:
            return
        np.savez(
            path,
            h_mu=self._head_h[0], h_sd=self._head_h[1], h_w=self._head_h[2], h_ymu=np.array(self._head_h[3], dtype=np.float64),
            d_mu=self._head_d[0], d_sd=self._head_d[1], d_w=self._head_d[2], d_ymu=np.array(self._head_d[3], dtype=np.float64),
            buffer_size=np.array(self.buffer_size, dtype=np.int64),
        )


def select_value_weighted_fl(
    H_raw: np.ndarray,
    v_hat: np.ndarray,
    k_exploit: int,
    seed_idxs: np.ndarray,
    device: str = 'auto',
) -> tuple[np.ndarray, float, dict]:
    """Exact greedy submodular Value-Weighted Facility Location initialized with Explore-First seed set S_0 covered:

        max_{|S'| <= k_exploit}  sum_{i in D} v_hat_i * max_{j in S_0 U S'} s_ij,
        where s_ij = max(0, cos(h_i, h_j)).

    Strictly deterministic, zero RNG side effects; runs vectorized on CUDA float32 when available
    with exact NumPy CPU fallback.
    """
    t0 = time.monotonic()
    M = int(H_raw.shape[0])
    seed_arr = np.asarray(seed_idxs, dtype=np.int64).reshape(-1)
    if k_exploit <= 0 or M == 0:
        return np.array([], dtype=np.int64), time.monotonic() - t0, {
            'fl_backend': 'none', 'fl_v_cov_seed': None, 'fl_v_cov_final': None,
            'fl_first_gain': None, 'fl_last_gain': None,
        }

    w_np = np.maximum(np.asarray(v_hat, dtype=np.float32).reshape(-1), 0.0)
    w_sum = float(w_np.sum())
    if w_sum <= 1e-12:
        w_np = np.ones(M, dtype=np.float32)
        w_sum = float(M)

    if device in ('auto', 'cuda'):
        try:
            import torch
            if torch.cuda.is_available():
                with torch.no_grad():
                    H_t = torch.as_tensor(np.asarray(H_raw, dtype=np.float32), dtype=torch.float32, device='cuda')
                    H_t = H_t / torch.clamp(torch.linalg.norm(H_t, dim=1, keepdim=True), min=1e-8)
                    S_mat = torch.clamp(H_t @ H_t.T, min=0.0)
                    w_t = torch.as_tensor(w_np, dtype=torch.float32, device='cuda')
                    sel_mask = torch.zeros(M, dtype=torch.bool, device='cuda')
                    if seed_arr.size > 0:
                        seed_t = torch.as_tensor(seed_arr, dtype=torch.long, device='cuda')
                        sel_mask[seed_t] = True
                        cur_max = S_mat[:, seed_t].max(dim=1).values
                    else:
                        cur_max = torch.zeros(M, dtype=torch.float32, device='cuda')
                    v_cov_seed = float((w_t * cur_max).sum().item() / w_sum)

                    chosen = []
                    first_gain = last_gain = None
                    for step_i in range(k_exploit):
                        gains = torch.matmul(w_t, torch.relu(S_mat - cur_max.unsqueeze(1)))
                        gains.masked_fill_(sel_mask, -1.0)
                        best_val, best_idx = torch.max(gains, dim=0)
                        b_i = int(best_idx.item())
                        g_v = float(best_val.item()) / w_sum
                        if step_i == 0:
                            first_gain = g_v
                        last_gain = g_v
                        chosen.append(b_i)
                        sel_mask[b_i] = True
                        cur_max = torch.maximum(cur_max, S_mat[:, b_i])

                    v_cov_final = float((w_t * cur_max).sum().item() / w_sum)
                    del H_t, S_mat, w_t, sel_mask, cur_max
                    torch.cuda.synchronize()
                    return np.asarray(chosen, dtype=np.int64), time.monotonic() - t0, {
                        'fl_backend': 'cuda',
                        'fl_v_cov_seed': v_cov_seed,
                        'fl_v_cov_final': v_cov_final,
                        'fl_first_gain': first_gain,
                        'fl_last_gain': last_gain,
                    }
        except Exception as exc:
            if device == 'cuda':
                raise
            print(f'[ValueWeightedFL] CUDA greedy failed ({exc}); falling back to CPU.', flush=True)

    # Exact NumPy CPU implementation
    H_f = np.asarray(H_raw, dtype=np.float32)
    norms = np.linalg.norm(H_f, axis=1, keepdims=True)
    Hn = H_f / np.maximum(norms, 1e-8)
    S_mat = np.maximum(Hn @ Hn.T, 0.0)
    sel_mask = np.zeros(M, dtype=bool)
    if seed_arr.size > 0:
        sel_mask[seed_arr] = True
        cur_max = S_mat[:, seed_arr].max(axis=1)
    else:
        cur_max = np.zeros(M, dtype=np.float32)
    v_cov_seed = float((w_np * cur_max).sum() / w_sum)

    chosen = []
    first_gain = last_gain = None
    for step_i in range(k_exploit):
        gains = w_np @ np.maximum(S_mat - cur_max[:, None], 0.0)
        gains[sel_mask] = -1.0
        b_i = int(np.argmax(gains))
        g_v = float(gains[b_i]) / w_sum
        if step_i == 0:
            first_gain = g_v
        last_gain = g_v
        chosen.append(b_i)
        sel_mask[b_i] = True
        cur_max = np.maximum(cur_max, S_mat[:, b_i])

    v_cov_final = float((w_np * cur_max).sum() / w_sum)
    return np.asarray(chosen, dtype=np.int64), time.monotonic() - t0, {
        'fl_backend': 'cpu',
        'fl_v_cov_seed': v_cov_seed,
        'fl_v_cov_final': v_cov_final,
        'fl_first_gain': first_gain,
        'fl_last_gain': last_gain,
    }


def _eff_rank_from_cos(G_cos: np.ndarray) -> float:
    """Effective rank exp(H(eigenvalues)) of a PSD cosine-similarity matrix (max = K, min = 1)."""
    evals = np.linalg.eigvalsh(np.asarray(G_cos, dtype=np.float64))
    evals = np.maximum(evals, 0.0)
    s = float(evals.sum())
    if s <= 1e-12:
        return 0.0
    p = evals / s
    p = p[p > 1e-12]
    return float(math.exp(-float((p * np.log(p)).sum())))


def compute_selected_eff_rank_stats(
    H_sel: Optional[np.ndarray],
    stu_lp_sel: np.ndarray,
    tea_lp_sel: np.ndarray,
    valid_mask_sel: np.ndarray,
    device: str = 'auto',
) -> dict:
    """Read-only online effective gradient rank & hidden effective rank on the round's selected OPD set S.

    Uses the exact analytical logit-space Exact-RKL gradient:
      d/dz_a [sum_b p_b (log p_b - log q_b)] = p_a * ((log p_a - log q_a) - D_KL(p || q)),
    masked by valid_mask_sel. Zero backprop, zero RNG side effects, <5 ms on GPU.
    """
    t0 = time.monotonic()
    K = int(stu_lp_sel.shape[0])
    if K < 2:
        return {'n_sel': K, 'eff_rank_sec': time.monotonic() - t0}

    def _summarize_gram(G_np: np.ndarray) -> tuple[float, float, float, float]:
        er = _eff_rank_from_cos(G_np)
        er_frac = er / float(K)
        G_off = G_np.copy()
        np.fill_diagonal(G_off, -2.0)
        nn_cos = float(G_off.max(axis=1).mean())
        pair_cos = float((G_np.sum() - np.trace(G_np)) / max(K * (K - 1), 1))
        return er, er_frac, nn_cos, pair_cos

    G_grad = None
    G_hid = None
    if device in ('auto', 'cuda'):
        try:
            import torch
            if torch.cuda.is_available():
                with torch.no_grad():
                    s_lp = torch.as_tensor(stu_lp_sel, dtype=torch.float32, device='cuda')
                    t_lp = torch.as_tensor(tea_lp_sel, dtype=torch.float32, device='cuda')
                    vm = torch.as_tensor(valid_mask_sel, dtype=torch.float32, device='cuda').unsqueeze(-1)
                    s_p = s_lp.exp()
                    diff = s_lp - t_lp
                    rkl = (s_p * diff).sum(dim=-1, keepdim=True)
                    g = (s_p * (diff - rkl) * vm).reshape(K, -1)
                    g = g / torch.clamp(torch.linalg.norm(g, dim=1, keepdim=True), min=1e-12)
                    G_grad = (g @ g.T).cpu().numpy()
                    del s_lp, t_lp, vm, s_p, diff, rkl, g
                    if H_sel is not None:
                        H_t = torch.as_tensor(np.asarray(H_sel, dtype=np.float32), dtype=torch.float32, device='cuda')
                        H_t = H_t / torch.clamp(torch.linalg.norm(H_t, dim=1, keepdim=True), min=1e-12)
                        G_hid = (H_t @ H_t.T).cpu().numpy()
                        del H_t
        except Exception:
            G_grad = None
            G_hid = None

    if G_grad is None:
        s_lp = np.asarray(stu_lp_sel, dtype=np.float32)
        t_lp = np.asarray(tea_lp_sel, dtype=np.float32)
        vm = np.asarray(valid_mask_sel, dtype=np.float32)[..., None]
        s_p = np.exp(s_lp)
        diff = s_lp - t_lp
        rkl = (s_p * diff).sum(axis=-1, keepdims=True)
        g = (s_p * (diff - rkl) * vm).reshape(K, -1)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        G_grad = g @ g.T
        if H_sel is not None:
            H_f = np.asarray(H_sel, dtype=np.float32)
            H_f = H_f / np.maximum(np.linalg.norm(H_f, axis=1, keepdims=True), 1e-12)
            G_hid = H_f @ H_f.T

    g_er, g_erf, g_nn, g_pair = _summarize_gram(G_grad)
    out = {
        'n_sel': K,
        'logit_grad_eff_rank': g_er,
        'logit_grad_eff_rank_frac': g_erf,
        'logit_grad_nn_cos': g_nn,
        'logit_grad_pair_cos': g_pair,
        'eff_rank_sec': time.monotonic() - t0,
    }
    if G_hid is not None:
        h_er, h_erf, h_nn, h_pair = _summarize_gram(G_hid)
        out['hidden_eff_rank'] = h_er
        out['hidden_eff_rank_frac'] = h_erf
        out['hidden_grad_nn_cos_check'] = h_nn
        out['hidden_pair_cos'] = h_pair
    return out


def parse_int_list(spec: str) -> list[int]:
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def select_temporal_chunks(
    traj: Trajectory,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    strategy: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Level-2 Pre-Query Temporal Frame Selection on a failed trajectory (ZERO teacher queries used).

    All three equal-budget strategies (`stall_entropy`, `stall_random`, `stall_uniform`) select
    EXACTLY `k_keep = min(active_end, max(min_chunks_per_fail, ceil(active_end * frame_keep_frac)))`
    chunks from the exact same non-stalled active prefix `[0, active_end)`.
    """
    M = len(traj.imgs)
    mask = np.zeros(M, dtype=bool)
    if M == 0:
        return mask

    # Step 1: Trim stagnant dead-tail chunks from the end of a timed-out failure trajectory
    active_end = M
    while active_end > max(min_chunks_per_fail, 4) and traj.vis_diff[active_end - 1] < stall_vis_thresh:
        active_end -= 1

    active_idx = np.arange(active_end)
    k_keep = max(min_chunks_per_fail, int(math.ceil(len(active_idx) * frame_keep_frac)))
    k_keep = min(k_keep, len(active_idx))

    if strategy == 'stall_only':
        mask[:active_end] = True
    elif strategy == 'stall_entropy':
        scores = traj.student_ent[active_idx]
        top = active_idx[np.argsort(scores, kind='mergesort')[-k_keep:]]
        mask[top] = True
    elif strategy == 'stall_random':
        chosen = rng.choice(active_idx, size=k_keep, replace=False)
        mask[chosen] = True
    elif strategy == 'stall_uniform':
        if k_keep == 1:
            chosen = np.array([0], dtype=int)
        else:
            chosen = np.linspace(0, active_end - 1, k_keep).round().astype(int)
        assert len(np.unique(chosen)) == k_keep, f'Uniform collision: active_end={active_end}, k_keep={k_keep}'
        mask[chosen] = True
    else:
        raise ValueError(f'Unknown temporal strategy: {strategy}')
    return mask


def compute_routing_masks(
    trajs: list[Trajectory],
    mode: str,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    temporal_strategy: str,
    rng: np.random.Generator,
    state_budget_frac: float = 0.65,
) -> list[np.ndarray]:
    """Determines exact boolean teacher query masks strictly BEFORE loading Teacher."""
    if mode in ('state_random', 'state_random_nogrpo', 'state_temporal'):
        total_chunks = sum(len(tr.imgs) for tr in trajs)
        k_budget = min(total_chunks, max(0, int(round(float(state_budget_frac) * total_chunks))))
        query_masks = [np.zeros(len(tr.imgs), dtype=bool) for tr in trajs]
        if k_budget <= 0 or total_chunks == 0:
            return query_masks
        if mode in ('state_random', 'state_random_nogrpo'):
            flat = [(ti, m) for ti, tr in enumerate(trajs) for m in range(len(tr.imgs))]
            chosen = rng.choice(total_chunks, size=k_budget, replace=False)
            for idx in chosen:
                ti, m = flat[int(idx)]
                query_masks[ti][m] = True
            return query_masks
        # mode == 'state_temporal': strictly pre-query stage priority using ONLY (outcome, rel_pos u)
        # Tier 0: fail_early (R=0, u < 1/3), ascending u
        # Tier 1: succ_mid+late (R=1, u >= 1/3), descending u (late prioritized over mid)
        # Tier 2: fail_mid+late quota fill (R=0, u >= 1/3), ascending u (drops dead-tail fail_late)
        # Tier 3: succ_early fallback only if SR > ~95% (R=1, u < 1/3), descending u
        ranked = []
        for ti, tr in enumerate(trajs):
            M = len(tr.imgs)
            is_succ = tr.reward >= 0.5
            for m in range(M):
                u = float(m) / float(max(M - 1, 1))
                if (not is_succ) and (u < 1.0 / 3.0):
                    key = (0, u, ti, m)
                elif is_succ and (u >= 1.0 / 3.0):
                    key = (1, -u, ti, m)
                elif not is_succ:
                    key = (2, u, ti, m)
                else:
                    key = (3, -u, ti, m)
                ranked.append((key, ti, m))
        ranked.sort(key=lambda x: x[0])
        for _, ti, m in ranked[:k_budget]:
            query_masks[ti][m] = True
        return query_masks

    query_masks = []
    for tr in trajs:
        M = len(tr.imgs)
        if mode == 'grpo':
            qm = np.zeros(M, dtype=bool)
        elif mode in ('full_opd', 'grpo_full_opd', 'repop', 'random_matched', 'clock_rollback'):
            qm = np.ones(M, dtype=bool)
        elif mode in ('hard_routing', 'grpo_fail_opd'):
            qm = np.ones(M, dtype=bool) if tr.reward < 0.5 else np.zeros(M, dtype=bool)
        elif mode == 'temporal_frame_routing':
            if tr.reward >= 0.5:
                qm = np.zeros(M, dtype=bool)
            else:
                qm = select_temporal_chunks(
                    tr,
                    frame_keep_frac=frame_keep_frac,
                    stall_vis_thresh=stall_vis_thresh,
                    min_chunks_per_fail=min_chunks_per_fail,
                    strategy=temporal_strategy,
                    rng=rng,
                )
        else:
            raise ValueError(f'Unknown mode: {mode}')
        query_masks.append(qm)
    return query_masks


def unit_test_routing():
    """CPU-only verification of strict equal-budget routing across stall_entropy, stall_random, stall_uniform."""
    print('=== UNIT TEST: STRICT EQUAL-BUDGET ROUTING & VALID MASK VERIFICATION ===')
    rng_data = np.random.default_rng(123)
    trajs = []
    # Group 0: 2 successes (30 chunks, last chunk only 3/8 executed!) + 6 failures (65 chunks, 10 stalled tail chunks)
    for i in range(8):
        is_succ = i < 2
        M = 30 if is_succ else 65
        imgs = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(M)]
        toks = rng_data.integers(LO, HI, size=(M, 8, 7), dtype=np.int64)
        lps = -rng_data.random((M, 8, 7), dtype=np.float32)
        vm = np.ones((M, 8, 7), dtype=bool)
        if is_succ:
            vm[-1, 3:, :] = False  # Only 3 of 8 actions executed in final chunk!
        ent = rng_data.random(M).astype(np.float32)
        vd = np.full(M, 5.0, dtype=np.float32)
        if not is_succ:
            vd[-10:] = 0.5  # 10 dead-tail stalled chunks (< 1.5 threshold)
        trajs.append(Trajectory(
            task_id=5, init_id=12, group_id=0, instruction='test',
            imgs=imgs, token_ids=toks, old_log_probs=lps, valid_mask=vm,
            student_ent=ent, vis_diff=vd, act_disp=np.ones(M, dtype=np.float32),
            reward=1.0 if is_succ else 0.0, env_steps=(29 * 8 + 3) if is_succ else 520,
        ))

    # Compare all 3 equal-budget temporal strategies
    results = {}
    for strat in ('stall_entropy', 'stall_random', 'stall_uniform'):
        qms = compute_routing_masks(
            trajs, mode='temporal_frame_routing', frame_keep_frac=0.4,
            stall_vis_thresh=1.5, min_chunks_per_fail=4, temporal_strategy=strat,
            rng=np.random.default_rng(42),
        )
        per_traj_k = [int(m.sum()) for m in qms]
        succ_q = sum(int(qms[i].sum()) for i in range(8) if trajs[i].reward >= 0.5)
        fail_q = sum(int(qms[i].sum()) for i in range(8) if trajs[i].reward < 0.5)
        tail_q = sum(int(qms[i][-10:].sum()) for i in range(8) if trajs[i].reward < 0.5)
        results[strat] = (per_traj_k, succ_q, fail_q, tail_q, qms)
        print(f'  [{strat:14s}] total_q={succ_q+fail_q:3d}/450  succ_q={succ_q}  fail_q={fail_q:3d}  stalled_tail_q={tail_q}  per_traj_K={per_traj_k}')

    # Strict assertions
    k_ent, sq_ent, fq_ent, tq_ent, qm_ent = results['stall_entropy']
    k_rnd, sq_rnd, fq_rnd, tq_rnd, qm_rnd = results['stall_random']
    k_uni, sq_uni, fq_uni, tq_uni, qm_uni = results['stall_uniform']
    assert k_ent == k_rnd == k_uni, f'Per-traj K mismatch: {k_ent} vs {k_rnd} vs {k_uni}'
    assert sq_ent == sq_rnd == sq_uni == 0, 'Success trajectories queried!'
    assert tq_ent == tq_rnd == tq_uni == 0, 'Stalled dead-tail chunks queried!'
    assert fq_ent == fq_rnd == fq_uni == 6 * int(math.ceil(55 * 0.4)), 'Unexpected K_i formula!'
    # Ensure they actually pick DIFFERENT subsets of chunks
    assert not all(np.array_equal(a, b) for a, b in zip(qm_ent, qm_rnd)), 'Entropy == Random!'
    assert not all(np.array_equal(a, b) for a, b in zip(qm_ent, qm_uni)), 'Entropy == Uniform!'
    # Check valid_mask counts on final chunk of success traj
    assert int(trajs[0].valid_mask[-1].sum()) == 3 * 7 and int(trajs[0].valid_mask.sum()) == (29 * 8 + 3) * 7
    print('ALL ROUTING BUDGET PARITY & VALID MASK ASSERTIONS PASSED!')

    # Verify decoupled SRPO (GRPO PPO + Native OPD PG) gradient equivalence and branch norm math
    try:
        import torch
        torch.manual_seed(0)
        w = torch.randn(4, 16, requires_grad=True)
        x_g = torch.randn(2, 4)
        x_o = torch.randn(3, 4)
        tok_g = torch.tensor([1, 5])
        tok_o = torch.tensor([2, 7, 3])
        old_lp_g = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1).detach() - 0.05
        adv_g = torch.tensor([1.2, 0.8])
        adv_o = torch.tensor([-2.5, 0.4, -7.3])  # unclipped raw teacher_lp - old_lp
        lam = 1.0
        n_tot = float(len(tok_g) + len(tok_o))

        # Joint reference loss
        lp_g = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_g = (lp_g - old_lp_g).exp()
        loss_g_ref = -torch.minimum(ratio_g * adv_g, ratio_g.clamp(0.8, 1.28) * adv_g).sum() / n_tot
        lp_o = (x_o @ w).log_softmax(-1).gather(-1, tok_o[:, None]).squeeze(-1)
        loss_o_ref = -lam * (lp_o * adv_o).sum() / n_tot
        (loss_g_ref + loss_o_ref).backward()
        g_joint = w.grad.detach().clone()

        # Disjoint branch accumulation with CPU stash (exact method used in ppo_update_round)
        w.grad = None
        lp_o2 = (x_o @ w).log_softmax(-1).gather(-1, tok_o[:, None]).squeeze(-1)
        (-lam * (lp_o2 * adv_o).sum() / n_tot).backward()
        gn_o = float(w.grad.detach().float().norm().item())
        stash_o = w.grad.detach().cpu().clone()

        w.grad = None
        lp_g2 = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_g2 = (lp_g2 - old_lp_g).exp()
        (-torch.minimum(ratio_g2 * adv_g, ratio_g2.clamp(0.8, 1.28) * adv_g).sum() / n_tot).backward()
        gn_g = float(w.grad.detach().float().norm().item())
        dot = float((w.grad.detach().float() * stash_o.float()).sum().item())
        cos = dot / (gn_g * gn_o + 1e-12)
        w.grad.add_(stash_o)

        max_diff = float((w.grad - g_joint).abs().max().item())
        assert max_diff < 1e-6, f'Decoupled grad mismatch: {max_diff}'
        assert gn_g > 0 and gn_o > 0 and -1.0001 <= cos <= 1.0001

        # Verify EMA dynamic gradient balancing rules (first init, 0.9 decay, [0.05, 1.0] clamp, skip on empty/near-zero)
        st = {'ema': None}
        lam_eff_1, ema_upd_1, lam_raw_1 = _update_ema_grad_balance(st, 0.30, 3.00, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert ema_upd_1 and abs(lam_raw_1 - 0.10) < 1e-6 and abs(st['ema'] - 0.10) < 1e-6 and abs(lam_eff_1 - 0.10) < 1e-6
        lam_eff_2, ema_upd_2, lam_raw_2 = _update_ema_grad_balance(st, 0.60, 3.00, 0.9, 0.05, 1.0, 1e-8, 1.0)
        expected_ema2 = 0.9 * lam_raw_1 + 0.1 * lam_raw_2
        assert ema_upd_2 and abs(st['ema'] - expected_ema2) < 1e-6 and abs(lam_eff_2 - expected_ema2) < 1e-6
        # Skip on empty/near-zero branch
        lam_eff_3, ema_upd_3, lam_raw_3 = _update_ema_grad_balance(st, 0.0, 3.00, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert (not ema_upd_3) and lam_raw_3 is None and abs(st['ema'] - expected_ema2) < 1e-6 and abs(lam_eff_3 - expected_ema2) < 1e-6
        # Clamp checks (< 0.05 and > 1.0)
        st_lo = {'ema': None}
        lam_lo, _, _ = _update_ema_grad_balance(st_lo, 0.01, 10.0, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert abs(lam_lo - 0.05) < 1e-9
        st_hi = {'ema': None}
        lam_hi, _, _ = _update_ema_grad_balance(st_hi, 5.0, 1.0, 0.9, 0.05, 1.0, 1e-8, 1.0)
        assert abs(lam_hi - 1.0) < 1e-9
        # Verify merged weighted gradient equals exact analytical g_GRPO + lam_eff * g_OPD
        w.grad = None
        lp_gb = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_gb = (lp_gb - old_lp_g).exp()
        loss_gb = -torch.minimum(ratio_gb * adv_g, ratio_gb.clamp(0.8, 1.28) * adv_g).sum() / n_tot
        lp_ob = (x_o @ w).log_softmax(-1).gather(-1, tok_o[:, None]).squeeze(-1)
        loss_ob = -(lp_ob * adv_o).sum() / n_tot
        (loss_gb + lam_eff_2 * loss_ob).backward()
        g_bal_ref = w.grad.detach().clone()
        w.grad = None
        lp_g3 = (x_g @ w).log_softmax(-1).gather(-1, tok_g[:, None]).squeeze(-1)
        ratio_g3 = (lp_g3 - old_lp_g).exp()
        (-torch.minimum(ratio_g3 * adv_g, ratio_g3.clamp(0.8, 1.28) * adv_g).sum() / n_tot).backward()
        w.grad.add_(stash_o * lam_eff_2)
        bal_diff = float((w.grad - g_bal_ref).abs().max().item())
        assert bal_diff < 1e-6, f'EMA balanced grad mismatch: {bal_diff}'

        # Verify Exact 256-bin Reverse-KL equals Rao-Blackwellized expectation of Sampled RKL & Exact JS analytical grad
        z = torch.randn(256, requires_grad=True)
        q_lp = torch.randn(256).log_softmax(-1)
        s_lp = z.log_softmax(-1)
        s_p = s_lp.exp()
        rkl_exact = (s_p * (s_lp - q_lp)).sum()
        g_exact_rkl = torch.autograd.grad(rkl_exact, z, retain_graph=True)[0]
        # Analytical Rao-Blackwellized expectation of Sampled RKL gradient: p_j * (log(p_j/q_j) - D_KL(p||q))
        g_rb_expected = s_p.detach() * ((s_lp.detach() - q_lp) - rkl_exact.detach())
        rkl_grad_diff = float((g_exact_rkl - g_rb_expected).abs().max().item())
        assert rkl_grad_diff < 1e-6, f'Exact RKL Rao-Blackwell grad mismatch: {rkl_grad_diff}'

        q_p = q_lp.exp()
        log_m = torch.log((0.5 * (s_p + q_p)).clamp_min(1e-12))
        js_exact = 0.5 * (s_p * (s_lp - log_m)).sum() + 0.5 * (q_p * (q_lp - log_m)).sum()
        g_exact_js = torch.autograd.grad(js_exact, z)[0]
        dkl_pm = (s_p.detach() * (s_lp.detach() - log_m.detach())).sum()
        g_js_expected = 0.5 * s_p.detach() * ((s_lp.detach() - log_m.detach()) - dkl_pm)
        js_grad_diff = float((g_exact_js - g_js_expected).abs().max().item())
        assert js_grad_diff < 1e-6, f'Exact JS analytical grad mismatch: {js_grad_diff}'

        # Verify state_random vs state_temporal exact equal budget (65%) & priority ordering
        qm_sr = compute_routing_masks(trajs, mode='state_random', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4, temporal_strategy='stall_entropy', rng=np.random.default_rng(7), state_budget_frac=0.65)
        qm_st = compute_routing_masks(trajs, mode='state_temporal', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4, temporal_strategy='stall_entropy', rng=np.random.default_rng(7), state_budget_frac=0.65)
        tot_c = sum(len(t.imgs) for t in trajs)
        exp_k = int(round(0.65 * tot_c))
        assert sum(int(m.sum()) for m in qm_sr) == exp_k, 'state_random budget mismatch!'
        assert sum(int(m.sum()) for m in qm_st) == exp_k, 'state_temporal budget mismatch!'
        # Verify state_temporal selects 100% of succ_mid+late and 0% of succ_early, 100% of fail_early and 0% of fail_late tail
        for tr, m in zip(trajs, qm_st):
            u = np.arange(len(tr.imgs)) / max(len(tr.imgs) - 1, 1)
            if tr.reward >= 0.5:
                assert m[u >= 1.0 / 3.0].all(), 'state_temporal missed succ_mid+late!'
                assert not m[u < 1.0 / 3.0].any(), 'state_temporal queried succ_early!'
            else:
                assert m[u < 1.0 / 3.0].all(), 'state_temporal missed fail_early!'
                assert not m[-10:].any(), 'state_temporal queried fail_late dead tail!'

        # Verify overlapping GRPO + Exact RKL separate-branch accumulation == exact joint backward
        x_ov = torch.randn(4, 4)
        tok_ov = torch.tensor([1, 5, 2, 7])
        old_lp_ov = (x_ov @ w).log_softmax(-1).gather(-1, tok_ov[:, None]).squeeze(-1).detach() - 0.03
        adv_g_ov = torch.tensor([1.1, 0.9, 0.0, 0.0])  # chunks 0,1 are success (GRPO)
        q_lp_ov = torch.randn(4, 16).log_softmax(-1)    # chunks 1,2,3 are OPD -> chunk 1 OVERLAPS!
        g_idx_ov = [0, 1]
        o_idx_ov = [1, 2, 3]
        denom_ov = 4.0
        w.grad = None
        lp_all_ov = (x_ov @ w).log_softmax(-1)
        lp_g_ov = lp_all_ov[g_idx_ov].gather(-1, tok_ov[g_idx_ov, None]).squeeze(-1)
        r_ov = (lp_g_ov - old_lp_ov[g_idx_ov]).exp()
        loss_g_ov = -torch.minimum(r_ov * adv_g_ov[g_idx_ov], r_ov.clamp(0.8, 1.28) * adv_g_ov[g_idx_ov]).sum() / denom_ov
        s_p_ov = lp_all_ov[o_idx_ov].exp()
        loss_o_ov = (s_p_ov * (lp_all_ov[o_idx_ov] - q_lp_ov[o_idx_ov])).sum() / denom_ov
        (loss_g_ov + 1.0 * loss_o_ov).backward()
        g_ov_ref = w.grad.detach().clone()
        # Separate-branch stash path
        w.grad = None
        lp_all_o2 = (x_ov[o_idx_ov] @ w).log_softmax(-1)
        (lp_all_o2.exp() * (lp_all_o2 - q_lp_ov[o_idx_ov])).sum().div(denom_ov).backward()
        stash_ov = w.grad.detach().cpu().clone()
        w.grad = None
        lp_g_o2 = (x_ov[g_idx_ov] @ w).log_softmax(-1).gather(-1, tok_ov[g_idx_ov, None]).squeeze(-1)
        r_o2 = (lp_g_o2 - old_lp_ov[g_idx_ov]).exp()
        (-torch.minimum(r_o2 * adv_g_ov[g_idx_ov], r_o2.clamp(0.8, 1.28) * adv_g_ov[g_idx_ov]).sum() / denom_ov).backward()
        w.grad.add_(stash_ov)
        ov_diff = float((w.grad - g_ov_ref).abs().max().item())
        assert ov_diff < 1e-6, f'Overlapping branch grad mismatch: {ov_diff}'

        # Verify V-SRPO DualHeadRidgeRouter: exact Dual==Primal weighted ridge, log1p/expm1 math, Explore-first 15% unbiased split
        rng_r = np.random.default_rng(2026)
        N_s, D_s = 120, 64
        X_s = rng_r.normal(size=(N_s, D_s)).astype(np.float32)
        w_true_h = rng_r.normal(size=(D_s,)) * 0.2
        w_true_d = rng_r.normal(size=(D_s,)) * 0.15
        ht_true = np.clip(1.5 + X_s @ w_true_h + 0.05 * rng_r.normal(size=N_s), 0.05, 5.0)
        rkl_true = np.maximum(0.05, np.expm1(np.clip(0.8 + X_s @ w_true_d + 0.05 * rng_r.normal(size=N_s), 0.0, 3.0)))
        wts_s = np.power(0.85, rng_r.integers(0, 6, size=N_s))
        # Check Dual vs Primal equality (explicitly force both branches by varying N vs D)
        mu_p, sd_p, w_p, ym_p = DualHeadRidgeRouter._fit_weighted_ridge_head(X_s, ht_true, wts_s, alpha=25.0)  # N > D -> primal
        # Dual solve manually on exact same weighted problem
        wn_s = wts_s / wts_s.sum()
        xc_s = X_s.astype(np.float64) - mu_p[None, :]
        Z_s = xc_s / sd_p[None, :]
        sw_s = np.sqrt(wts_s)
        Zw_s = Z_s * sw_s[:, None]
        yw_s = (ht_true - ym_p) * sw_s
        K_s = Zw_s @ Zw_s.T + 25.0 * np.eye(N_s)
        w_dual_check = Zw_s.T @ np.linalg.solve(K_s, yw_s)
        dual_primal_diff = float(np.max(np.abs(w_p - w_dual_check)))
        assert dual_primal_diff < 1e-5, f'Dual vs Primal weighted ridge mismatch: {dual_primal_diff}'

        # Check end-to-end DualHeadRidgeRouter add_and_fit + predict + log1p/expm1 recovery
        rtr = DualHeadRidgeRouter(ridge_alpha=25.0, eta_h=0.92, eta_d=0.75, buffer_max=500)
        rtr.add_and_fit(X_s[:90], rkl_true[:90], ht_true[:90], round_idx=1)
        assert rtr.fitted and rtr.buffer_size == 90
        vh, hth, ldh, _ = rtr.predict(X_s[90:])
        v_true_te = rkl_true[90:] * np.exp(-ht_true[90:])
        sp_v = _spearman_np(vh, v_true_te)
        sp_h = _spearman_np(hth, ht_true[90:])
        assert sp_v is not None and sp_v > 0.75 and sp_h is not None and sp_h > 0.80, f'Router CV weak: sp_v={sp_v}, sp_h={sp_h}'
        # Exact formula check: v_hat == max(0, expm1(clip(ldh,-1,5))) * exp(-clip(hth,0,LN256))
        vh_ref = np.maximum(0.0, np.expm1(np.clip(ldh, -1.0, 5.0))) * np.exp(-np.clip(hth, 0.0, LN256))
        assert float(np.max(np.abs(vh - vh_ref))) < 1e-12

        # Check Explore-First 15% + Exploit 85% disjointness & exact total budget K=30%
        N_tot_u = 1600
        K_u = int(round(0.30 * N_tot_u))  # 480
        K_exp_u = max(1, int(round(0.15 * K_u)))  # 72
        K_top_u = K_u - K_exp_u  # 408
        scores_u = rng_r.random(N_tot_u)
        exp_idx_u = rng_r.choice(N_tot_u, size=K_exp_u, replace=False)
        exp_mask_u = np.zeros(N_tot_u, dtype=bool)
        exp_mask_u[exp_idx_u] = True
        rem_idx_u = np.flatnonzero(~exp_mask_u)
        top_idx_u = rem_idx_u[np.argsort(scores_u[rem_idx_u], kind='mergesort')[-K_top_u:]]
        assert len(exp_idx_u) == 72 and len(top_idx_u) == 408
        assert len(set(exp_idx_u.tolist()) & set(top_idx_u.tolist())) == 0
        assert len(set(exp_idx_u.tolist()) | set(top_idx_u.tolist())) == 480

        # Check exact chunk RKL/H_T/v_t calculation with valid_mask
        s_lp_u = torch.randn(8, 7, 256).log_softmax(-1).numpy().astype(np.float16)
        t_lp_u = torch.randn(8, 7, 256).log_softmax(-1).numpy().astype(np.float16)
        vm_u = np.ones((8, 7), dtype=bool)
        vm_u[5:, :] = False
        rkl_u, ht_u, v_u = compute_exact_chunk_rkl_ht(s_lp_u, t_lp_u, vm_u)
        assert rkl_u >= 0.0 and 0.0 <= ht_u <= LN256 + 1e-4 and abs(v_u - rkl_u * math.exp(-ht_u)) < 1e-6

        # End-to-end build_training_batch verification for v_srpo, v_srpo_nogrpo, oracle_value, anti_oracle
        class _FakeTeacher:
            def __init__(self, seed=99):
                self._rng = np.random.default_rng(seed)
            def to_gpu(self): pass
            def to_cpu(self): pass
            def encode_prompt_cpu(self, inst): return inst
            def score_chunks_full(self, imgs, p_cpu, toks, temp, batch_size=16, return_logprobs_all=False):
                N_q = len(imgs)
                # Deterministic per-img entropy/logits keyed by img[0,0,0] so router can learn real signal
                t_all = np.empty((N_q, NUM_CHUNKS, ACTION_DIM, 256), dtype=np.float16)
                t_lp = np.empty((N_q, NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
                t_ent = np.empty((N_q,), dtype=np.float32)
                for idx_q, im in enumerate(imgs):
                    sig = float(im[0, 0, 0]) / 255.0  # 0..1 signal
                    # Sharp teacher when sig < 0.5, high-entropy teacher when sig >= 0.5
                    scale = 6.0 * (1.0 - sig) + 0.1
                    base = np.linspace(-scale, scale, 256, dtype=np.float32)
                    lse = float(np.log(np.exp(base - base.max()).sum()) + base.max())
                    lp = base - lse
                    p = np.exp(lp)
                    t_all[idx_q] = lp[None, None, :].astype(np.float16)
                    t_lp[idx_q] = lp[np.clip(toks[idx_q] - LO, 0, 255)]
                    t_ent[idx_q] = float(-(p * lp).sum())
                return t_lp, t_ent, (t_all if return_logprobs_all else None)

        mock_trajs = []
        rng_m = np.random.default_rng(321)
        for ti_m in range(4):
            is_s = ti_m < 2
            M_m = 20 if is_s else 30
            sigs = rng_m.integers(0, 256, size=M_m, dtype=np.uint8)
            imgs_m = [np.full((4, 4, 3), int(sv), dtype=np.uint8) for sv in sigs]
            toks_m = rng_m.integers(LO, HI, size=(M_m, 8, 7), dtype=np.int64)
            s_all_m = np.full((M_m, 8, 7, 256), -math.log(256.0), dtype=np.float16)
            # Encode sig strongly in hidden repr so Ridge predicts H_T & v_t cleanly
            hid_m = np.zeros((M_m, 32), dtype=np.float16)
            hid_m[:, 0] = (sigs.astype(np.float32) / 255.0).astype(np.float16)
            hid_m[:, 1:] = rng_m.normal(0.0, 0.05, size=(M_m, 31)).astype(np.float16)
            st14_m = np.zeros((M_m, 14), dtype=np.float32)
            mock_trajs.append(Trajectory(
                task_id=2, init_id=0, group_id=0, instruction='mock',
                imgs=imgs_m, token_ids=toks_m, old_log_probs=np.full((M_m, 8, 7), -math.log(256.0), dtype=np.float32),
                valid_mask=np.ones((M_m, 8, 7), dtype=bool),
                student_ent=np.ones(M_m, dtype=np.float32), vis_diff=np.ones(M_m, dtype=np.float32),
                act_disp=np.ones(M_m, dtype=np.float32), reward=1.0 if is_s else 0.0, env_steps=M_m * 8,
                stu_hidden=hid_m, stu_stats14=st14_m, stu_lp_all=s_all_m,
            ))
        tot_m = sum(len(t.imgs) for t in mock_trajs)  # 100
        exp_k30 = int(round(0.30 * tot_m))  # 30
        ft = _FakeTeacher()

        # Test Oracle vs Anti-Oracle: BOTH query 100%, train 30%, Top > All > Bottom
        s_ora, st_ora = build_training_batch(
            mock_trajs, mode='oracle_value', teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
            opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
            temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(1),
            state_budget_frac=0.30,
        )
        s_ant, st_ant = build_training_batch(
            mock_trajs, mode='anti_oracle', teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
            opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
            temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(1),
            state_budget_frac=0.30,
        )
        assert st_ora['teacher_query_chunks'] == tot_m and st_ant['teacher_query_chunks'] == tot_m
        assert st_ora['train_opd_chunks'] == exp_k30 and st_ant['train_opd_chunks'] == exp_k30
        assert st_ora['n_opd_chunks'] == exp_k30 and st_ant['n_opd_chunks'] == exp_k30
        assert st_ora['router_diag']['selected_mean_v'] > st_ora['router_diag']['round_all_mean_v'] > st_ant['router_diag']['selected_mean_v']

        # Test V-SRPO warmup (r=1,2) + active routing (r=3) & V-SRPO No-GRPO
        rtr_m = DualHeadRidgeRouter(ridge_alpha=5.0, eta_h=0.92, eta_d=0.75, buffer_max=500)
        for r_m in (1, 2, 3):
            s_vs, st_vs = build_training_batch(
                mock_trajs, mode='v_srpo', teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
                opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
                temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(10 + r_m),
                state_budget_frac=0.30, router=rtr_m, round_idx=r_m, router_warmup_rounds=2, router_explore_frac=0.15,
            )
            assert st_vs['teacher_query_chunks'] == exp_k30 and st_vs['train_opd_chunks'] == exp_k30
            assert st_vs['n_grpo_chunks'] > 0 and st_vs['n_opd_chunks'] == exp_k30
            if r_m <= 2:
                assert st_vs['router_diag']['n_explore'] == exp_k30 and st_vs['router_diag']['n_exploit'] == 0
                assert st_vs['router_diag']['probe_spearman_v'] is None
            else:
                assert st_vs['router_diag']['n_explore'] == int(round(0.15 * exp_k30))
                assert st_vs['router_diag']['n_exploit'] == exp_k30 - st_vs['router_diag']['n_explore']
                assert st_vs['router_diag']['probe_spearman_v'] is not None
                assert st_vs['router_diag']['exploit_vs_explore_v_ratio'] > 1.2

        rtr_ng = DualHeadRidgeRouter(ridge_alpha=5.0, eta_h=0.92, eta_d=0.75, buffer_max=500)
        s_ng, st_ng = build_training_batch(
            mock_trajs, mode='v_srpo_nogrpo', teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
            opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
            temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(11),
            state_budget_frac=0.30, router=rtr_ng, round_idx=1, router_warmup_rounds=2, router_explore_frac=0.15,
        )
        assert st_ng['teacher_query_chunks'] == exp_k30 and st_ng['n_grpo_chunks'] == 0 and st_ng['n_opd_chunks'] == exp_k30

        # Test state_random_nogrpo (zero GRPO, exact 30% budget)
        s_srng, st_srng = build_training_batch(
            mock_trajs, mode='state_random_nogrpo', teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
            opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
            temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(11),
            state_budget_frac=0.30,
        )
        assert st_srng['teacher_query_chunks'] == exp_k30 and st_srng['n_grpo_chunks'] == 0 and st_srng['n_opd_chunks'] == exp_k30

        # Test Value-Weighted FL (v_fl_nogrpo): exact seed S_0 pre-coverage, submodular gains, CPU vs GPU parity, & logit grad eff rank
        # Build 4 clusters of 10 identical-direction states (cluster 0 has highest v=10, clusters 1..3 have v=5,4,3)
        H_cl = np.zeros((40, 16), dtype=np.float32)
        v_cl = np.zeros(40, dtype=np.float64)
        for ci, val_c in enumerate([10.0, 5.0, 4.0, 3.0]):
            H_cl[ci * 10 : (ci + 1) * 10, ci] = 1.0
            v_cl[ci * 10 : (ci + 1) * 10] = val_c
        seed_cl = np.array([0], dtype=np.int64)  # Cluster 0 already covered by Explore-First S_0!
        fl_cpu, _, meta_cpu = select_value_weighted_fl(H_cl, v_cl, k_exploit=3, seed_idxs=seed_cl, device='cpu')
        assert len(fl_cpu) == 3 and len(set(fl_cpu.tolist()) & {0}) == 0
        # Because Cluster 0 is already covered by S_0={0}, FL MUST pick one state from EACH of Clusters 1, 2, 3!
        picked_clusters = sorted(int(idx) // 10 for idx in fl_cpu)
        assert picked_clusters == [1, 2, 3], f'FL failed S_0 pre-coverage cluster diversification: {picked_clusters}'
        assert abs(meta_cpu['fl_v_cov_final'] - 1.0) < 1e-6 and meta_cpu['fl_first_gain'] >= meta_cpu['fl_last_gain'] - 1e-6
        if torch.cuda.is_available():
            fl_gpu, _, meta_gpu = select_value_weighted_fl(H_cl, v_cl, k_exploit=3, seed_idxs=seed_cl, device='cuda')
            assert sorted(int(idx) // 10 for idx in fl_gpu) == [1, 2, 3]
            assert abs(meta_gpu['fl_v_cov_final'] - meta_cpu['fl_v_cov_final']) < 1e-5
            # Production-scale GPU timing test (M=2080, K_exp=94, K_fl=530)
            rng_fl = np.random.default_rng(2026)
            H_big = rng_fl.normal(size=(2080, 4096)).astype(np.float32)
            v_big = rng_fl.uniform(0.0, 3.0, size=2080).astype(np.float64)
            s0_big = rng_fl.choice(2080, size=94, replace=False)
            fl_big, fl_big_sec, fl_big_meta = select_value_weighted_fl(H_big, v_big, k_exploit=530, seed_idxs=s0_big, device='cuda')
            assert len(fl_big) == 530 and len(set(fl_big.tolist()) & set(s0_big.tolist())) == 0
            assert fl_big_meta['fl_v_cov_final'] > fl_big_meta['fl_v_cov_seed']
            print(f'  [FL GPU bench] M=2080 K=94+530 wall={fl_big_sec*1000:.1f}ms cov={fl_big_meta["fl_v_cov_seed"]:.3f}->{fl_big_meta["fl_v_cov_final"]:.3f}')

        # Verify closed-form logit Exact-RKL gradient matches autograd & effective rank bounds
        z_t = torch.randn(4, 8, 7, 256, requires_grad=True)
        q_t = torch.randn(4, 8, 7, 256).log_softmax(-1)
        vm_t = torch.ones(4, 8, 7)
        vm_t[0, 5:, :] = 0.0
        p_lp_t = z_t.log_softmax(-1)
        loss_ag = ((p_lp_t.exp() * (p_lp_t - q_t)).sum(-1) * vm_t).sum()
        g_ag = torch.autograd.grad(loss_ag, z_t)[0].detach().numpy()
        p_np = p_lp_t.detach().exp().numpy()
        diff_np = p_lp_t.detach().numpy() - q_t.numpy()
        g_cf = p_np * (diff_np - (p_np * diff_np).sum(axis=-1, keepdims=True)) * vm_t.numpy()[..., None]
        assert float(np.max(np.abs(g_ag - g_cf))) < 1e-5, 'Closed-form logit RKL grad mismatch!'
        er_dup = compute_selected_eff_rank_stats(
            np.ones((6, 16), dtype=np.float32),
            np.repeat(p_lp_t.detach().numpy()[:1], 6, axis=0),
            np.repeat(q_t.numpy()[:1], 6, axis=0),
            np.ones((6, 8, 7), dtype=bool),
            device='cpu',
        )
        assert abs(er_dup['logit_grad_eff_rank'] - 1.0) < 1e-4 and abs(er_dup['hidden_eff_rank'] - 1.0) < 1e-4

        # End-to-end v_fl_nogrpo warmup R1..R2 + active R3 (identical warmup to v_srpo_nogrpo, zero GRPO, telemetry present)
        rtr_fl = DualHeadRidgeRouter(ridge_alpha=5.0, eta_h=0.92, eta_d=0.75, buffer_max=500, device='cpu')
        for r_fl in (1, 2, 3):
            s_fl, st_fl = build_training_batch(
                mock_trajs, mode='v_fl_nogrpo', teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
                opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
                temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(10 + r_fl),
                state_budget_frac=0.30, router=rtr_fl, round_idx=r_fl, router_warmup_rounds=2, router_explore_frac=0.15,
            )
            assert st_fl['teacher_query_chunks'] == exp_k30 and st_fl['train_opd_chunks'] == exp_k30
            assert st_fl['n_grpo_chunks'] == 0 and st_fl['n_opd_chunks'] == exp_k30
            assert st_fl['grad_rank_stats']['logit_grad_eff_rank'] >= 1.0
            if r_fl == 3:
                assert st_fl['router_diag']['fl_v_weighted_cov_hatv'] is not None
                assert st_fl['router_diag']['exploit_ht_gt2_frac'] is not None
                assert st_fl['router_diag']['pred_val_capture_pct'] is not None
                assert st_fl['router_diag']['est_true_val_capture_ratio'] is not None

        # End-to-end RePop-OPD build_training_batch + unit_test_repop
        from repop_engine import RePopEntropyPredictor, unit_test_repop
        unit_test_repop()
        rp_pred_u = RePopEntropyPredictor(eta_h=0.92, buffer_max=500, n_cv_folds=4, device='cpu')
        for mt_i, mt in enumerate(mock_trajs):
            mt.init_id = mt_i
            mt.repop_pred_ht = np.full(len(mt.imgs), np.nan, dtype=np.float32)
        s_rp1, st_rp1 = build_training_batch(
            mock_trajs, mode='repop', teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
            opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
            temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(77),
            round_idx=1, repop_predictor=rp_pred_u,
        )
        assert st_rp1['teacher_query_chunks'] == tot_m and st_rp1['train_opd_chunks'] == tot_m
        assert st_rp1['n_grpo_chunks'] == 0 and st_rp1['n_opd_chunks'] == tot_m
        assert rp_pred_u.fitted and st_rp1['repop_predictor_diag']['buffer_size'] == tot_m
        # Verify clock_rollback & random_matched also produce exact 100% No-GRPO Exact RKL batches
        for cmode in ('clock_rollback', 'random_matched'):
            _, st_cm = build_training_batch(
                mock_trajs, mode=cmode, teacher=ft, teacher_temp=1.6, lam_opd=1.0, opd_clip=0.0,
                opd_loss='exact_rkl', frame_keep_frac=0.4, stall_vis_thresh=1.5, min_chunks_per_fail=4,
                temporal_strategy='stall_entropy', fail_grpo_weight=0.0, rng=np.random.default_rng(78),
            )
            assert st_cm['teacher_query_chunks'] == tot_m and st_cm['n_grpo_chunks'] == 0 and st_cm['n_opd_chunks'] == tot_m

        # GPU vs CPU fp64 Ridge parity & Top-K overlap benchmark (full production size 4096 x 4110 when CUDA available)
        gpu_ridge_msg = 'gpu_ridge=no_cuda'
        if torch.cuda.is_available():
            rng_g = np.random.default_rng(777)
            N_g, D_g, N_te = 4096, 4110, 1600
            X_g = rng_g.normal(size=(N_g, D_g)).astype(np.float16).astype(np.float32)
            X_te_g = rng_g.normal(size=(N_te, D_g)).astype(np.float16).astype(np.float32)
            w_ref = rng_g.normal(size=(D_g,)).astype(np.float32) * 0.02
            y_h_g = np.clip(1.2 + X_g @ w_ref + 0.1 * rng_g.normal(size=N_g), 0.05, 5.0).astype(np.float32)
            y_d_g = np.clip(0.9 + X_g @ (w_ref * 0.8) + 0.1 * rng_g.normal(size=N_g), 0.01, 3.0).astype(np.float32)
            wt_g = np.power(0.92, rng_g.integers(0, 12, size=N_g)).astype(np.float64)
            t_c0 = time.monotonic()
            hc_h = DualHeadRidgeRouter._fit_weighted_ridge_head(X_g, y_h_g, wt_g, 5000.0, device='cpu')
            hc_d = DualHeadRidgeRouter._fit_weighted_ridge_head(X_g, y_d_g, wt_g, 5000.0, device='cpu')
            cpu_ms = (time.monotonic() - t_c0) * 1000.0
            # Warmup CUDA context then time GPU fp64 dual solve
            _ = DualHeadRidgeRouter._fit_weighted_ridge_head(X_g[:64], y_h_g[:64], wt_g[:64], 5000.0, device='cuda')
            t_g0 = time.monotonic()
            hg_h = DualHeadRidgeRouter._fit_weighted_ridge_head(X_g, y_h_g, wt_g, 5000.0, device='cuda')
            hg_d = DualHeadRidgeRouter._fit_weighted_ridge_head(X_g, y_d_g, wt_g, 5000.0, device='cuda')
            gpu_ms = (time.monotonic() - t_g0) * 1000.0
            w_diff_h = float(np.max(np.abs(hc_h[2] - hg_h[2])))
            w_diff_d = float(np.max(np.abs(hc_d[2] - hg_d[2])))
            p_hc = DualHeadRidgeRouter._predict_head(hc_h, X_te_g)
            p_dc = DualHeadRidgeRouter._predict_head(hc_d, X_te_g)
            v_c = np.maximum(0.0, np.expm1(np.clip(p_dc, -1.0, 5.0))) * np.exp(-np.clip(p_hc, 0.0, LN256))
            p_hg = DualHeadRidgeRouter._predict_head(hg_h, X_te_g)
            p_dg = DualHeadRidgeRouter._predict_head(hg_d, X_te_g)
            v_g = np.maximum(0.0, np.expm1(np.clip(p_dg, -1.0, 5.0))) * np.exp(-np.clip(p_hg, 0.0, LN256))
            v_diff = float(np.max(np.abs(v_c - v_g)))
            k30 = int(round(0.30 * N_te))
            top_c = set(np.argsort(v_c, kind='mergesort')[-k30:].tolist())
            top_g = set(np.argsort(v_g, kind='mergesort')[-k30:].tolist())
            overlap_pct = 100.0 * len(top_c & top_g) / k30
            assert max(w_diff_h, w_diff_d) < 1e-5 and v_diff < 1e-4 and overlap_pct >= 99.5, (
                f'GPU vs CPU Ridge drift! w_diff={max(w_diff_h,w_diff_d):.2e} v_diff={v_diff:.2e} overlap={overlap_pct:.2f}%'
            )
            gpu_ridge_msg = f'gpu_ridge_4096(cpu={cpu_ms:.0f}ms,gpu={gpu_ms:.0f}ms,w_diff={max(w_diff_h,w_diff_d):.2e},v_diff={v_diff:.2e},top30_ov={overlap_pct:.2f}%)'

        print(
            f'DECOUPLED SRPO + STATE ROUTING + OVERLAP + EXACT RKL/JS + V-SRPO ROUTER + E2E ORACLE/ANTI/NOGRPO TESTS PASSED! '
            f'max_diff={max_diff:.2e} bal_diff={bal_diff:.2e} rkl_rb_diff={rkl_grad_diff:.2e} '
            f'js_diff={js_grad_diff:.2e} ov_diff={ov_diff:.2e} dual_primal_diff={dual_primal_diff:.2e} '
            f'rtr_sp_v={sp_v:.3f} rtr_sp_h={sp_h:.3f} ora_v={st_ora["router_diag"]["selected_mean_v"]:.3f} '
            f'ant_v={st_ant["router_diag"]["selected_mean_v"]:.3f} vsrpo_r3_ratio={st_vs["router_diag"]["exploit_vs_explore_v_ratio"]:.2f}x '
            f'{gpu_ridge_msg}'
        )
    except ImportError:
        print('torch not installed; skipped decoupled grad test.')


# Lazy-load heavy torch/transformers/peft imports so --unit-test-routing runs anywhere cleanly
def _import_runtime():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import LlamaTokenizerFast
    from openvla.modeling_prismatic import OpenVLAConfig, OpenVLAForActionPrediction

    OpenVLAForActionPrediction._supports_sdpa = True
    # Disable Hopper cuDNN SDPA backend which exhibits up to 1.35 nat no_grad vs with_grad drift on torch 2.14+cu130;
    # Flash/MemEff SDPA preserves exact 0.00000 parity at full speed.
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    return torch, F, Image, LoraConfig, PeftModel, get_peft_model, LlamaTokenizerFast, OpenVLAConfig, OpenVLAForActionPrediction


def decode_action_tokens(token_ids: np.ndarray, stats: dict) -> np.ndarray:
    bins = np.linspace(-1.0, 1.0, 256)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    disc = np.clip(32000 - token_ids - 1, 0, len(bin_centers) - 1)
    norm = bin_centers[disc]
    low = np.asarray(stats['q01'], dtype=np.float64)
    high = np.asarray(stats['q99'], dtype=np.float64)
    mask = np.asarray(stats['mask'], dtype=bool)
    return np.where(mask, low + 0.5 * (norm + 1.0) * (high - low), norm)


def libero_env_action(raw_action: np.ndarray) -> np.ndarray:
    a = raw_action.astype(np.float64).copy()
    a[..., 6] = np.where(a[..., 6] > 0.5, -1.0, 1.0)
    return a


def obs_to_rgb224(obs: dict, jpeg_roundtrip: bool = False) -> np.ndarray:
    from PIL import Image

    img = obs['agentview_image'][::-1, ::-1]
    if jpeg_roundtrip:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, 'JPEG', quality=95)
        buf.seek(0)
        return np.asarray(Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS))
    return np.asarray(Image.fromarray(img).resize((224, 224), Image.Resampling.LANCZOS))


def make_libero10_envs(task_id: int, init_ids: list[int], resolution: int = 256):
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()['libero_10']()
    task = suite.get_task(task_id)
    _orig_torch_load = torch.load

    def _compat_load(*a, **kw):
        kw.setdefault('weights_only', False)
        return _orig_torch_load(*a, **kw)

    torch.load = _compat_load
    try:
        inits = suite.get_task_init_states(task_id)
    finally:
        torch.load = _orig_torch_load

    bddl = os.path.join(get_libero_path('bddl_files'), task.problem_folder, task.bddl_file)
    envs, obs_list = [], []
    for iid in init_ids:
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(inits[iid % len(inits)])
        for _ in range(WAIT_STEPS):
            obs, _, _, _ = env.step(DUMMY)
        envs.append(env)
        obs_list.append(obs)
    return task.language, envs, obs_list


def _patch_bidirectional_llama(model) -> int:
    n_patched = 0
    for layer in model.language_model.model.layers:
        if hasattr(layer, 'self_attn'):
            layer.self_attn.is_causal = False
            n_patched += 1
    assert n_patched == len(model.language_model.model.layers) and n_patched == 32
    return n_patched


class OpenVLAOFTModelWrapper:
    def __init__(
        self,
        model_dir: str,
        is_student: bool,
        device: str = 'cuda',
        lora_rank: int = 32,
        lora_alpha: int = 16,
        lora_init_path: Optional[str] = None,
        grad_ckpt: bool = True,
        allow_offload: bool = True,
    ):
        torch, F, _, LoraConfig, PeftModel, get_peft_model, LlamaTokenizerFast, OpenVLAConfig, OpenVLAForActionPrediction = _import_runtime()
        self.torch = torch
        self.F = F
        t0 = time.monotonic()
        self.model_dir = str(model_dir)
        self.is_student = is_student
        self.allow_offload = allow_offload
        self.device = torch.device(device)

        root = Path(model_dir)
        cfg = OpenVLAConfig.from_pretrained(root)
        ds_path = root / 'dataset_statistics.json'
        if ds_path.is_file():
            cfg.norm_stats.update(json.loads(ds_path.read_text()))
        cfg._attn_implementation = 'sdpa'

        base_model, info = OpenVLAForActionPrediction.from_pretrained(
            root, config=cfg, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
            output_loading_info=True, low_cpu_mem_usage=False,
        )
        assert not info['missing_keys'] and not info['mismatched_keys'] and not info['error_msgs'], f'Load error: {info}'
        bad_unexp = [k for k in info['unexpected_keys'] if not k.startswith('value_head.')]
        assert not bad_unexp, f'Unexpected keys: {bad_unexp}'
        _patch_bidirectional_llama(base_model)

        unnorm_key = 'libero_10_no_noops' if 'libero_10_no_noops' in base_model.norm_stats else 'libero_10'
        self.stats = base_model.get_action_stats(unnorm_key)
        self.tokenizer = LlamaTokenizerFast.from_pretrained(root)
        pre = json.loads((root / 'preprocessor_config.json').read_text())

        if is_student:
            if lora_init_path:
                self.model = PeftModel.from_pretrained(base_model, lora_init_path, is_trainable=True)
            else:
                lora_cfg = LoraConfig(
                    r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.0,
                    target_modules='all-linear', init_lora_weights='gaussian',
                )
                self.model = get_peft_model(base_model, lora_cfg)
            self.base = self.model.base_model.model
            _patch_bidirectional_llama(self.base)
            self.n_lora_modules = sum(1 for _, m in self.model.named_modules() if hasattr(m, 'lora_A'))
            self.n_trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            if grad_ckpt:
                self.base.language_model.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={'use_reentrant': False}
                )
                self.base.language_model.config.use_cache = False
            self.model.eval()
        else:
            self.model = base_model
            self.base = base_model
            self.model.eval().requires_grad_(False)
            self.n_lora_modules = 0
            self.n_trainable_params = 0

        norm = pre['tvf_normalize_params']
        self.norm_mean_cpu = torch.tensor([d['mean'] for d in norm], dtype=torch.float32).view(1, 2, 3, 1, 1)
        self.norm_std_cpu = torch.tensor([d['std'] for d in norm], dtype=torch.float32).view(1, 2, 3, 1, 1)
        lin = torch.linspace(-(0.9 ** 0.5), 0.9 ** 0.5, 224)
        self.grid_cpu = torch.stack(torch.meshgrid(lin, lin, indexing='xy'), -1)[None]
        self._on_gpu = False
        self.norm_mean = self.norm_std = self.grid = None
        self.prompt_cache = {}
        role = 'Student(LoRA)' if is_student else 'Teacher(Frozen)'
        print(f'[{role}] loaded {model_dir} in {time.monotonic() - t0:.1f}s (lora={self.n_lora_modules}, trainable={self.n_trainable_params:,})', flush=True)

    def to_gpu(self):
        if not self._on_gpu:
            self.model.to(self.device)
            self.norm_mean = self.norm_mean_cpu.to(self.device)
            self.norm_std = self.norm_std_cpu.to(self.device)
            self.grid = self.grid_cpu.to(self.device)
            self._on_gpu = True

    def to_cpu(self):
        if not self.allow_offload:
            return
        if self._on_gpu:
            self.model.to('cpu')
            self.norm_mean = self.norm_std = self.grid = None
            self._on_gpu = False
            gc.collect()
            self.torch.cuda.empty_cache()

    def encode_prompt_cpu(self, instruction: str):
        if instruction not in self.prompt_cache:
            ids = self.tokenizer(
                f'In: What action should the robot take to {instruction.lower()}?\nOut: ',
                return_tensors='pt',
            ).input_ids
            assert int(ids[0, 0]) == 1
            if int(ids[0, -1]) != 29871:
                ids = self.torch.cat((ids, ids.new_tensor([[29871]])), dim=1)
            self.prompt_cache[instruction] = ids
        return self.prompt_cache[instruction]

    def preprocess_imgs(self, imgs_u8: list[np.ndarray]):
        x = self.torch.as_tensor(np.stack(imgs_u8), device=self.device).float().permute(0, 3, 1, 2)
        crop = self.F.grid_sample(x, self.grid.expand(len(x), -1, -1, -1), align_corners=True).round() / 255.0
        return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

    def forward_chunk_logits(self, imgs_u8: list[np.ndarray], prompt_ids_cpu, fixed_batch_size: int = 0, return_hidden: bool = False):
        assert self._on_gpu
        torch = self.torch
        orig_B = len(imgs_u8)
        if fixed_batch_size > 0:
            if orig_B > fixed_batch_size:
                if return_hidden:
                    parts_l, parts_h = [], []
                    for s in range(0, orig_B, fixed_batch_size):
                        pl, ph = self.forward_chunk_logits(
                            imgs_u8[s:s + fixed_batch_size], prompt_ids_cpu,
                            fixed_batch_size=fixed_batch_size, return_hidden=True,
                        )
                        parts_l.append(pl)
                        parts_h.append(ph)
                    return torch.cat(parts_l, dim=0), torch.cat(parts_h, dim=0)
                parts = [
                    self.forward_chunk_logits(imgs_u8[s:s + fixed_batch_size], prompt_ids_cpu, fixed_batch_size=fixed_batch_size)
                    for s in range(0, orig_B, fixed_batch_size)
                ]
                return torch.cat(parts, dim=0)
            if orig_B < fixed_batch_size:
                imgs_u8 = list(imgs_u8) + [imgs_u8[-1]] * (fixed_batch_size - orig_B)
        B = len(imgs_u8)
        pix = self.preprocess_imgs(imgs_u8)
        p_ids = prompt_ids_cpu.to(self.device).expand(B, -1)
        n_prompt_tokens = p_ids.shape[1] - 1

        lm = self.base.language_model
        text_emb = lm.model.embed_tokens(p_ids)
        vision_emb = self.base.projector(self.base.vision_backbone(pix))
        n_patches = vision_emb.shape[1]
        zero_act_emb = torch.zeros((B, N_ACT_TOKENS, text_emb.shape[-1]), device=self.device, dtype=text_emb.dtype)
        mm_emb = torch.cat([text_emb[:, :1], vision_emb, text_emb[:, 1:], zero_act_emb], dim=1)
        if torch.is_grad_enabled() and not mm_emb.requires_grad:
            mm_emb.requires_grad_(True)

        S = mm_emb.shape[1]
        bidi_mask = torch.zeros((B, 1, S, S), device=self.device, dtype=mm_emb.dtype)
        pos_ids = torch.arange(S, device=self.device).unsqueeze(0).expand(B, -1)
        out = lm.model(inputs_embeds=mm_emb, attention_mask=bidi_mask, position_ids=pos_ids, use_cache=False, return_dict=True)
        start = n_patches + n_prompt_tokens
        act_hidden = out.last_hidden_state[:, start:start + N_ACT_TOKENS, :]
        act_logits = lm.lm_head(act_hidden).float()[:, :, LO:HI]
        logits_out = act_logits.view(B, NUM_CHUNKS, ACTION_DIM, 256)[:orig_B]
        if return_hidden:
            # Strictly detached mean-pooled action hidden state [orig_B, 4096]
            h_mean = act_hidden[:orig_B].detach().float().mean(dim=1)
            return logits_out, h_mean
        return logits_out

    def sample_chunk_batch(
        self,
        imgs_u8: list[np.ndarray],
        prompt_ids_cpu,
        temp: float,
        rng: Optional[np.random.Generator] = None,
        sub_batch: int = 0,
        return_router_data: bool = False,
    ):
        torch = self.torch
        with torch.no_grad():
            if return_router_data:
                logits, h_mean = self.forward_chunk_logits(
                    imgs_u8, prompt_ids_cpu, fixed_batch_size=sub_batch, return_hidden=True,
                )
            else:
                logits = self.forward_chunk_logits(imgs_u8, prompt_ids_cpu, fixed_batch_size=sub_batch)
                h_mean = None
            B = logits.shape[0]
            t_val = float(temp)
            if t_val == 0.0:
                lp_all = logits.log_softmax(dim=-1)
                probs = lp_all.exp()
                idx = logits.argmax(dim=-1)
                taken_lp = lp_all.gather(-1, idx[..., None]).squeeze(-1)
                ent = -(probs * lp_all).sum(dim=-1).mean(dim=(1, 2))
            else:
                lp_all = (logits / t_val).log_softmax(dim=-1)
                probs = lp_all.exp()
                flat_p = probs.reshape(-1, 256)
                if rng is not None:
                    u = torch.as_tensor(rng.random(flat_p.shape[0]), device=self.device, dtype=torch.float32)[:, None]
                    idx = (flat_p.cumsum(-1) < u).sum(-1).clamp_max(255).view(B, NUM_CHUNKS, ACTION_DIM)
                else:
                    idx = torch.multinomial(flat_p, num_samples=1).squeeze(-1).view(B, NUM_CHUNKS, ACTION_DIM)
                taken_lp = lp_all.gather(-1, idx[..., None]).squeeze(-1)
                ent = -(probs * lp_all).sum(dim=-1).mean(dim=(1, 2))
            toks = (idx + LO).cpu().numpy().astype(np.int64)
            raw_act = decode_action_tokens(toks.reshape(-1, ACTION_DIM), self.stats).reshape(B, NUM_CHUNKS, ACTION_DIM)
            env_act = libero_env_action(raw_act)
            taken_lp_np = taken_lp.cpu().numpy().astype(np.float32)
            ent_np = ent.cpu().numpy().astype(np.float32)
            if return_router_data:
                # 14-d free student stats: 7 per-dim mean entropy + 7 per-dim mean max-prob (strictly detached)
                per_dim_ent = (-(probs * lp_all).sum(dim=-1)).mean(dim=1)  # [B, 7]
                per_dim_maxp = probs.max(dim=-1).values.mean(dim=1)        # [B, 7]
                stats14_np = torch.cat([per_dim_ent, per_dim_maxp], dim=-1).detach().cpu().numpy().astype(np.float32)
                h_np = h_mean.detach().half().cpu().numpy()                # [B, 4096] fp16
                lp_all_np = lp_all.detach().half().cpu().numpy()           # [B, 8, 7, 256] fp16
                return env_act, toks, taken_lp_np, ent_np, h_np, stats14_np, lp_all_np
            return env_act, toks, taken_lp_np, ent_np

    def score_chunks_full(self, imgs_u8: list[np.ndarray], prompt_ids_cpu, token_ids: np.ndarray, temp: float, batch_size: int = 16, return_logprobs_all: bool = False):
        torch = self.torch
        N = len(imgs_u8)
        out_lp = np.empty((N, NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
        out_ent = np.empty((N,), dtype=np.float32)
        out_all = np.empty((N, NUM_CHUNKS, ACTION_DIM, 256), dtype=np.float16) if return_logprobs_all else None
        t_val = max(float(temp), 1e-6)
        with torch.no_grad():
            for s in range(0, N, batch_size):
                e = min(s + batch_size, N)
                logits = self.forward_chunk_logits(imgs_u8[s:e], prompt_ids_cpu, fixed_batch_size=batch_size)
                lp_all = (logits / t_val).log_softmax(dim=-1)
                idx = torch.as_tensor(token_ids[s:e] - LO, device=self.device, dtype=torch.long)[..., None]
                out_lp[s:e] = lp_all.gather(-1, idx).squeeze(-1).cpu().numpy()
                out_ent[s:e] = (-(lp_all.exp() * lp_all).sum(dim=-1).mean(dim=(1, 2))).cpu().numpy()
                if return_logprobs_all:
                    out_all[s:e] = lp_all.half().cpu().numpy()
        return out_lp, out_ent, out_all


def rollout_group(
    student: OpenVLAOFTModelWrapper,
    task_id: int,
    init_id: int,
    group_id: int,
    group_size: int,
    temp: float,
    rng: np.random.Generator,
    rollout_sub_batch: int = 4,
    cache_router_data: bool = False,
    max_steps: int = MAX_STEPS,
) -> list[Trajectory]:
    instruction, envs, obs_list = make_libero10_envs(task_id, [init_id] * group_size)
    prompt_ids_cpu = student.encode_prompt_cpu(instruction)

    imgs_acc = [[] for _ in range(group_size)]
    toks_acc = [[] for _ in range(group_size)]
    lps_acc = [[] for _ in range(group_size)]
    vm_acc = [[] for _ in range(group_size)]
    ents_acc = [[] for _ in range(group_size)]
    vdiff_acc = [[] for _ in range(group_size)]
    adisp_acc = [[] for _ in range(group_size)]
    hid_acc = [[] for _ in range(group_size)] if cache_router_data else None
    st14_acc = [[] for _ in range(group_size)] if cache_router_data else None
    lpall_acc = [[] for _ in range(group_size)] if cache_router_data else None
    prev_img = [None] * group_size
    done = [False] * group_size
    succ = [False] * group_size
    steps = [0] * group_size

    try:
        while any(not d for d in done):
            active = [i for i, d in enumerate(done) if not d]
            batch_imgs = [obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
            if cache_router_data:
                env_acts, toks, lps, ents, h_np, s14_np, lpall_np = student.sample_chunk_batch(
                    batch_imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=rollout_sub_batch, return_router_data=True,
                )
            else:
                env_acts, toks, lps, ents = student.sample_chunk_batch(
                    batch_imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=rollout_sub_batch,
                )
            for bi, i in enumerate(active):
                cur_img = batch_imgs[bi]
                vd = 255.0 if prev_img[i] is None else float(np.abs(cur_img.astype(np.float32) - prev_img[i].astype(np.float32)).mean())
                prev_img[i] = cur_img
                act_seq = env_acts[bi]
                disp = float(np.linalg.norm(act_seq[:, :3], axis=-1).mean())

                executed_k = 0
                for k in range(NUM_CHUNKS):
                    if done[i] or steps[i] >= max_steps:
                        done[i] = True
                        break
                    obs_list[i], _, env_done, _ = envs[i].step(act_seq[k].tolist())
                    steps[i] += 1
                    executed_k += 1
                    if envs[i].check_success():
                        succ[i] = True
                        done[i] = True
                        break
                    elif env_done or steps[i] >= max_steps:
                        done[i] = True
                        break
                if steps[i] >= max_steps:
                    done[i] = True

                vm = np.zeros((NUM_CHUNKS, ACTION_DIM), dtype=bool)
                vm[:executed_k, :] = True

                imgs_acc[i].append(cur_img)
                toks_acc[i].append(toks[bi])
                lps_acc[i].append(lps[bi])
                vm_acc[i].append(vm)
                ents_acc[i].append(float(ents[bi]))
                vdiff_acc[i].append(vd)
                adisp_acc[i].append(disp)
                if cache_router_data:
                    hid_acc[i].append(h_np[bi])
                    st14_acc[i].append(s14_np[bi])
                    lpall_acc[i].append(lpall_np[bi])
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass

    return [
        Trajectory(
            task_id=task_id, init_id=init_id, group_id=group_id, instruction=instruction,
            imgs=imgs_acc[i],
            token_ids=np.stack(toks_acc[i], axis=0),
            old_log_probs=np.stack(lps_acc[i], axis=0),
            valid_mask=np.stack(vm_acc[i], axis=0),
            student_ent=np.asarray(ents_acc[i], dtype=np.float32),
            vis_diff=np.asarray(vdiff_acc[i], dtype=np.float32),
            act_disp=np.asarray(adisp_acc[i], dtype=np.float32),
            reward=1.0 if succ[i] else 0.0,
            env_steps=steps[i],
            stu_hidden=np.stack(hid_acc[i], axis=0) if cache_router_data else None,
            stu_stats14=np.stack(st14_acc[i], axis=0) if cache_router_data else None,
            stu_lp_all=np.stack(lpall_acc[i], axis=0) if cache_router_data else None,
        )
        for i in range(group_size)
    ]


def eval_student(student: OpenVLAOFTModelWrapper, tasks: list[int], eval_inits: list[int], temp: float, batch_size: int = 10, seed: int = 12345, fixed_sub_batch: int = 4) -> dict:
    student.model.eval()
    student.to_gpu()
    rng = np.random.default_rng(seed)
    per_task = {}
    total_ok = total_n = 0
    t0 = time.monotonic()

    for tid in tasks:
        ok_t = 0
        steps_t = []
        per_init_ok = {}
        per_init_steps = {}
        for s in range(0, len(eval_inits), batch_size):
            sub = eval_inits[s:s + batch_size]
            instruction, envs, obs_list = make_libero10_envs(tid, sub)
            prompt_ids_cpu = student.encode_prompt_cpu(instruction)
            n = len(sub)
            done = [False] * n
            succ = [False] * n
            st = [0] * n
            try:
                while any(not d for d in done):
                    active = [i for i, d in enumerate(done) if not d]
                    imgs = [obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                    env_acts, _, _, _ = student.sample_chunk_batch(imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=fixed_sub_batch)
                    for bi, i in enumerate(active):
                        for k in range(NUM_CHUNKS):
                            if done[i] or st[i] >= MAX_STEPS:
                                done[i] = True
                                break
                            obs_list[i], _, env_done, _ = envs[i].step(env_acts[bi, k].tolist())
                            st[i] += 1
                            if envs[i].check_success():
                                succ[i] = True
                                done[i] = True
                                break
                            elif env_done or st[i] >= MAX_STEPS:
                                done[i] = True
                                break
                        if st[i] >= MAX_STEPS:
                            done[i] = True
            finally:
                for env in envs:
                    try:
                        env.close()
                    except Exception:
                        pass
            for loc_i, iid in enumerate(sub):
                per_init_ok[int(iid)] = int(succ[loc_i])
                per_init_steps[int(iid)] = int(st[loc_i])
            ok_t += sum(succ)
            steps_t.extend(st)
        per_task[tid] = {'ok': ok_t, 'n': len(eval_inits), 'sr': ok_t / max(len(eval_inits), 1), 'mean_steps': float(np.mean(steps_t)), 'per_init': per_init_ok, 'per_init_steps': per_init_steps}
        total_ok += ok_t
        total_n += len(eval_inits)

    return {'temp': temp, 'ok': total_ok, 'n': total_n, 'sr': total_ok / max(total_n, 1), 'per_task': per_task, 'wall_sec': time.monotonic() - t0}


def _count_strata(trajs: list[Trajectory], masks: list[np.ndarray]) -> dict[str, int]:
    strata = {'succ_early': 0, 'succ_mid': 0, 'succ_late': 0, 'fail_early': 0, 'fail_mid': 0, 'fail_late': 0}
    for tr, msk in zip(trajs, masks):
        M = len(tr.imgs)
        pref = 'succ' if tr.reward >= 0.5 else 'fail'
        for m in np.flatnonzero(msk):
            u = float(m) / float(max(M - 1, 1))
            st = 'early' if u < (1.0 / 3.0) else ('mid' if u < (2.0 / 3.0) else 'late')
            strata[f'{pref}_{st}'] += 1
    return strata


def _gini_np(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    s = float(x.sum())
    if s <= 1e-12:
        return 0.0
    xs = np.sort(x)
    n = xs.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * xs) / (n * s)) - (n + 1.0) / n)


def _compute_coverage_stats(trajs: list[Trajectory], masks: list[np.ndarray]) -> dict:
    """Read-only coverage, temporal redundancy, and hidden-space coverage telemetry (zero RNG/model side effects)."""
    q_counts = [int(m.sum()) for m in masks]
    t_lens = [len(tr.imgs) for tr in trajs]
    t_rews = [int(tr.reward >= 0.5) for tr in trajs]
    q_rates = [q / max(l, 1) for q, l in zip(q_counts, t_lens)]
    gaps, norm_gaps, run_lens = [], [], []
    for tr, msk in zip(trajs, masks):
        idxs = np.flatnonzero(msk)
        M = len(tr.imgs)
        if idxs.size >= 2:
            d = np.diff(idxs)
            gaps.extend(d.tolist())
            norm_gaps.extend((d / float(max(M - 1, 1))).tolist())
        if idxs.size >= 1:
            run = 1
            for a, b in zip(idxs[:-1], idxs[1:]):
                if b == a + 1:
                    run += 1
                else:
                    run_lens.append(run)
                    run = 1
            run_lens.append(run)

    out = {
        'per_traj_q_counts': q_counts,
        'per_traj_len': t_lens,
        'per_traj_reward': t_rews,
        'traj_any_query_frac': float(np.mean([c > 0 for c in q_counts])) if q_counts else 0.0,
        'traj_q_gini': _gini_np(np.asarray(q_counts, dtype=np.float64)),
        'traj_q_rate_gini': _gini_np(np.asarray(q_rates, dtype=np.float64)),
        'mean_temporal_gap': float(np.mean(gaps)) if gaps else None,
        'mean_norm_temporal_gap': float(np.mean(norm_gaps)) if norm_gaps else None,
        'mean_contiguous_run_len': float(np.mean(run_lens)) if run_lens else None,
        'max_contiguous_run_len': int(max(run_lens)) if run_lens else 0,
        'n_contiguous_runs': int(len(run_lens)),
        'hidden_fl_cov_cos': None,
        'hidden_sel_nn_cos': None,
    }
    # Optional hidden-space facility-location coverage & nearest-neighbor redundancy (when stu_hidden is collected)
    if trajs and trajs[0].stu_hidden is not None:
        H_all = np.concatenate([tr.stu_hidden for tr in trajs], axis=0).astype(np.float32, copy=False)
        flat_msk = np.concatenate([msk.astype(bool) for msk in masks], axis=0)
        if flat_msk.sum() >= 2 and H_all.shape[0] == flat_msk.shape[0]:
            norms = np.linalg.norm(H_all, axis=1, keepdims=True)
            Hn = H_all / np.maximum(norms, 1e-8)
            Hs = Hn[flat_msk]
            sim = Hn @ Hs.T  # (N_all, N_sel)
            out['hidden_fl_cov_cos'] = float(sim.max(axis=1).mean())
            sim_ss = sim[flat_msk]
            np.fill_diagonal(sim_ss, -2.0)
            out['hidden_sel_nn_cos'] = float(sim_ss.max(axis=1).mean())
    return out


def build_training_batch(
    trajs: list[Trajectory],
    mode: str,
    teacher: Optional[OpenVLAOFTModelWrapper],
    teacher_temp: float,
    lam_opd: float,
    opd_clip: float,
    opd_loss: str,
    frame_keep_frac: float,
    stall_vis_thresh: float,
    min_chunks_per_fail: int,
    temporal_strategy: str,
    fail_grpo_weight: float,
    rng: np.random.Generator,
    teacher_batch_size: int = 16,
    state_budget_frac: float = 0.65,
    router: Optional[DualHeadRidgeRouter] = None,
    round_idx: int = 1,
    router_warmup_rounds: int = 2,
    router_explore_frac: float = 0.15,
    repop_predictor=None,
) -> tuple[list[dict], dict]:
    # 1. Group-First GRPO advantage BEFORE routing
    by_group: dict[int, list[int]] = {}
    for idx, tr in enumerate(trajs):
        by_group.setdefault(tr.group_id, []).append(idx)

    grpo_adv = np.zeros(len(trajs), dtype=np.float32)
    n_all_succ = n_mixed = n_all_fail = 0
    for gid, idxs in by_group.items():
        rews = np.array([trajs[i].reward for i in idxs], dtype=np.float32)
        mu, sd = float(rews.mean()), float(rews.std())
        if mu >= 1.0 - 1e-6:
            n_all_succ += 1
        elif mu <= 1e-6:
            n_all_fail += 1
        else:
            n_mixed += 1
        for i in idxs:
            grpo_adv[i] = ((trajs[i].reward - mu) / (sd + 1e-6)) if sd > 1e-6 else 0.0

    # 2. Pre-Query Routing Masks
    flat_pairs = [(ti, m) for ti, tr in enumerate(trajs) for m in range(len(tr.imgs))]
    total_chunks = len(flat_pairs)
    k_budget = min(total_chunks, max(0, int(round(float(state_budget_frac) * total_chunks))))

    router_predict_sec = 0.0
    selector_sec = 0.0
    router_fit_sec = 0.0
    X_round_all: Optional[np.ndarray] = None
    H_round_all: Optional[np.ndarray] = None
    v_hat_all: Optional[np.ndarray] = None
    ht_hat_all: Optional[np.ndarray] = None
    ld_hat_all: Optional[np.ndarray] = None
    fl_meta: dict = {}
    fl_v_weighted_cov_hatv: Optional[float] = None
    pred_val_capture_pct: Optional[float] = None
    explore_flat_idxs = np.array([], dtype=int)
    exploit_flat_idxs = np.array([], dtype=int)

    is_router_mode = mode in ('v_srpo', 'v_srpo_nogrpo', 'v_fl_nogrpo')
    if is_router_mode:
        assert router is not None
        query_masks = [np.zeros(len(tr.imgs), dtype=bool) for tr in trajs]
        if total_chunks > 0:
            H_round_all = np.concatenate([tr.stu_hidden for tr in trajs], axis=0)
            X_round_all = DualHeadRidgeRouter.build_features(
                H_round_all,
                np.concatenate([tr.stu_stats14 for tr in trajs], axis=0),
            )
            if k_budget > 0:
                if (round_idx <= router_warmup_rounds) or (not router.fitted):
                    explore_flat_idxs = rng.choice(total_chunks, size=k_budget, replace=False)
                    exploit_flat_idxs = np.array([], dtype=int)
                else:
                    v_hat_all, ht_hat_all, ld_hat_all, router_predict_sec = router.predict(X_round_all)
                    # Explore-FIRST strictly uniformly over ALL round chunks (unbiased diagnostic probe!)
                    k_explore = min(k_budget, max(1, int(round(float(router_explore_frac) * k_budget))))
                    explore_flat_idxs = rng.choice(total_chunks, size=k_explore, replace=False)
                    exp_mask = np.zeros(total_chunks, dtype=bool)
                    exp_mask[explore_flat_idxs] = True
                    # Exploit-SECOND over remaining chunks: Top-K (v_srpo / v_srpo_nogrpo) or Value-Weighted FL (v_fl_nogrpo)
                    k_exploit = k_budget - k_explore
                    if k_exploit > 0:
                        if mode == 'v_fl_nogrpo':
                            exploit_flat_idxs, selector_sec, fl_meta = select_value_weighted_fl(
                                H_round_all, v_hat_all, k_exploit=k_exploit,
                                seed_idxs=explore_flat_idxs, device=router.device,
                            )
                        else:
                            t_sel0 = time.monotonic()
                            rem_idxs = np.flatnonzero(~exp_mask)
                            exploit_flat_idxs = rem_idxs[np.argsort(v_hat_all[rem_idxs], kind='mergesort')[-k_exploit:]]
                            selector_sec = time.monotonic() - t_sel0
                    else:
                        exploit_flat_idxs = np.array([], dtype=int)

                    # Read-only round-level predicted value capture & value-weighted FL coverage (logged identically for Top-K & FL!)
                    all_sel_idxs = np.concatenate([explore_flat_idxs, exploit_flat_idxs])
                    v_pos = np.maximum(v_hat_all, 0.0)
                    topk_pred_sum = float(v_pos[np.argsort(v_pos, kind='mergesort')[-k_budget:]].sum())
                    if topk_pred_sum > 1e-12:
                        pred_val_capture_pct = 100.0 * float(v_pos[all_sel_idxs].sum()) / topk_pred_sum
                    if 'fl_v_cov_final' in fl_meta and fl_meta['fl_v_cov_final'] is not None:
                        fl_v_weighted_cov_hatv = float(fl_meta['fl_v_cov_final'])
                    elif float(v_pos.sum()) > 1e-12 and len(all_sel_idxs) > 0:
                        H_f = np.asarray(H_round_all, dtype=np.float32)
                        Hn = H_f / np.maximum(np.linalg.norm(H_f, axis=1, keepdims=True), 1e-8)
                        sim_sel = np.maximum(Hn @ Hn[all_sel_idxs].T, 0.0)
                        fl_v_weighted_cov_hatv = float((v_pos * sim_sel.max(axis=1)).sum() / float(v_pos.sum()))

                for idx in np.concatenate([explore_flat_idxs, exploit_flat_idxs]):
                    ti, m = flat_pairs[int(idx)]
                    query_masks[ti][m] = True
    elif mode in ('oracle_value', 'anti_oracle'):
        # Symmetric Oracle / Anti-Oracle: query 100% of round chunks from Teacher, then select Top-K / Bottom-K for OPD training
        query_masks = [np.ones(len(tr.imgs), dtype=bool) for tr in trajs]
    else:
        query_masks = compute_routing_masks(
            trajs, mode=mode, frame_keep_frac=frame_keep_frac,
            stall_vis_thresh=stall_vis_thresh, min_chunks_per_fail=min_chunks_per_fail,
            temporal_strategy=temporal_strategy, rng=rng, state_budget_frac=state_budget_frac,
        )

    q_strata = _count_strata(trajs, query_masks)
    total_fail_chunks = sum(len(tr.imgs) for tr in trajs if tr.reward < 0.5)
    total_succ_chunks = total_chunks - total_fail_chunks
    n_query_chunks = int(sum(int(m.sum()) for m in query_masks))
    n_query_trajs = int(sum(1 for m in query_masks if m.any()))
    is_value_mode = is_router_mode or mode in ('oracle_value', 'anti_oracle')
    need_full_dist = (opd_loss in ('exact_rkl', 'exact_fkl', 'exact_js')) or is_value_mode or (mode == 'repop')

    # 3. Phase 2 Offloaded Teacher Scoring ONLY on queried chunks
    opd_adv_list: list[Optional[np.ndarray]] = [None] * len(trajs)
    tea_lp_all_map: dict[tuple[int, int], np.ndarray] = {}
    teacher_gpu_sec = 0.0
    raw_opd_vals, teacher_ents = [], []

    if n_query_chunks > 0:
        assert teacher is not None
        teacher.to_gpu()
        t_tea_0 = time.monotonic()
        by_inst: dict[str, list[tuple[int, int]]] = {}
        for ti, (tr, qm) in enumerate(zip(trajs, query_masks)):
            if qm.any():
                opd_adv_list[ti] = np.zeros((len(tr.imgs), NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
            for m in np.flatnonzero(qm):
                by_inst.setdefault(tr.instruction, []).append((ti, int(m)))

        for inst, pairs in by_inst.items():
            p_cpu = teacher.encode_prompt_cpu(inst)
            q_imgs = [trajs[ti].imgs[m] for ti, m in pairs]
            q_toks = np.stack([trajs[ti].token_ids[m] for ti, m in pairs], axis=0)
            t_lps, t_ents, t_all = teacher.score_chunks_full(
                q_imgs, p_cpu, q_toks, temp=teacher_temp, batch_size=teacher_batch_size, return_logprobs_all=need_full_dist,
            )
            teacher_ents.append(t_ents)
            for k_idx, (ti, m) in enumerate(pairs):
                raw_diff = t_lps[k_idx] - trajs[ti].old_log_probs[m]
                vm = trajs[ti].valid_mask[m]
                if vm.any():
                    raw_opd_vals.append(raw_diff[vm])
                if opd_clip > 0.0:
                    opd_adv_list[ti][m] = np.clip(raw_diff, -opd_clip, opd_clip)
                else:
                    opd_adv_list[ti][m] = raw_diff.astype(np.float32)
                if need_full_dist:
                    tea_lp_all_map[(ti, m)] = t_all[k_idx]

        teacher_gpu_sec = time.monotonic() - t_tea_0
        teacher.to_cpu()

    # 3.5 Post-Query Value Accounting, Unbiased Probe Evaluation, Router Update, and Oracle/Anti-Oracle Selection
    train_opd_masks = query_masks
    router_diag: dict = {}
    repop_pred_diag: dict = {}

    if mode == 'repop' and repop_predictor is not None and total_chunks > 0:
        from repop_engine import RePopEntropyPredictor
        rp_X_list = []
        rp_ht_list = []
        rp_init_list = []
        rp_pred_list = []
        for ti, tr in enumerate(trajs):
            M_t = len(tr.imgs)
            if M_t == 0:
                continue
            rp_X_list.append(RePopEntropyPredictor.build_features(tr.stu_hidden, tr.stu_stats14))
            rp_init_list.append(np.full(M_t, int(tr.init_id), dtype=np.int32))
            t_hts = []
            for m in range(M_t):
                _, ht_i, _ = compute_exact_chunk_rkl_ht(
                    tr.stu_lp_all[m], tea_lp_all_map[(ti, int(m))], tr.valid_mask[m],
                )
                t_hts.append(ht_i)
            rp_ht_list.append(np.asarray(t_hts, dtype=np.float32))
            if getattr(tr, 'repop_pred_ht', None) is not None:
                rp_pred_list.append(np.asarray(tr.repop_pred_ht, dtype=np.float64))
            else:
                rp_pred_list.append(np.full(M_t, np.nan, dtype=np.float64))

        X_rp = np.concatenate(rp_X_list, axis=0)
        ht_rp = np.concatenate(rp_ht_list, axis=0)
        ini_rp = np.concatenate(rp_init_list, axis=0)
        pred_rp = np.concatenate(rp_pred_list, axis=0)
        valid_pred = np.isfinite(pred_rp)
        online_sp = _spearman_np(pred_rp[valid_pred], ht_rp[valid_pred]) if valid_pred.sum() >= 3 else None
        online_mae = float(np.abs(pred_rp[valid_pred] - ht_rp[valid_pred]).mean()) if valid_pred.sum() >= 1 else None
        fit_info = repop_predictor.add_and_fit(X_rp, ht_rp, ini_rp, round_idx=round_idx)
        router_fit_sec = float(fit_info['fit_sec'])
        repop_pred_diag = {
            **fit_info,
            'online_ht_spearman': online_sp,
            'online_ht_mae': online_mae,
            'online_n_eval': int(valid_pred.sum()),
            'round_true_ht_mean': float(ht_rp.mean()),
            'round_true_ht_gt2_frac': float((ht_rp > 2.0).mean()),
            'round_true_ht_lt1p5_frac': float((ht_rp < 1.5).mean()),
        }

    if is_value_mode and total_chunks > 0:
        pair_to_flat = {pair: idx for idx, pair in enumerate(flat_pairs)}
        queried_flat_list = []
        queried_rkl = []
        queried_ht = []
        queried_v = []
        for ti, tr in enumerate(trajs):
            for m in np.flatnonzero(query_masks[ti]):
                rkl_i, ht_i, v_i = compute_exact_chunk_rkl_ht(
                    tr.stu_lp_all[m], tea_lp_all_map[(ti, int(m))], tr.valid_mask[m],
                )
                queried_flat_list.append(pair_to_flat[(ti, int(m))])
                queried_rkl.append(rkl_i)
                queried_ht.append(ht_i)
                queried_v.append(v_i)

        q_flat_arr = np.asarray(queried_flat_list, dtype=int)
        q_rkl_arr = np.asarray(queried_rkl, dtype=np.float64)
        q_ht_arr = np.asarray(queried_ht, dtype=np.float64)
        q_v_arr = np.asarray(queried_v, dtype=np.float64)
        flat_to_val = {int(fi): (float(r), float(h), float(v)) for fi, r, h, v in zip(q_flat_arr, q_rkl_arr, q_ht_arr, q_v_arr)}

        if is_router_mode:
            exp_vals = [flat_to_val[int(fi)] for fi in explore_flat_idxs]
            ex_rkl = np.asarray([x[0] for x in exp_vals], dtype=np.float64)
            ex_ht = np.asarray([x[1] for x in exp_vals], dtype=np.float64)
            ex_v = np.asarray([x[2] for x in exp_vals], dtype=np.float64)

            router_diag = {
                'buffer_size_before': router.buffer_size,
                'n_explore': int(len(explore_flat_idxs)),
                'n_exploit': int(len(exploit_flat_idxs)),
                'explore_mean_v': float(ex_v.mean()) if len(ex_v) > 0 else None,
                'explore_mean_ht': float(ex_ht.mean()) if len(ex_ht) > 0 else None,
                'explore_mean_rkl': float(ex_rkl.mean()) if len(ex_rkl) > 0 else None,
                'explore_mean_hatv': float(v_hat_all[explore_flat_idxs].mean()) if (v_hat_all is not None and len(explore_flat_idxs) > 0) else None,
                'exploit_mean_v': None,
                'exploit_mean_ht': None,
                'exploit_p50_ht': None,
                'exploit_p90_ht': None,
                'exploit_ht_gt2_frac': None,
                'exploit_ht_gt3_frac': None,
                'exploit_low_v_frac': None,
                'exploit_hatv_low_frac': None,
                'exploit_mean_hatv': None,
                'exploit_mean_rkl': None,
                'exploit_vs_explore_v_ratio': None,
                'selected_all_mean_v': float(q_v_arr.mean()) if len(q_v_arr) > 0 else None,
                'selected_all_mean_ht': float(q_ht_arr.mean()) if len(q_ht_arr) > 0 else None,
                'selected_all_mean_rkl': float(q_rkl_arr.mean()) if len(q_rkl_arr) > 0 else None,
                'selected_all_ht_gt2_frac': float((q_ht_arr > 2.0).mean()) if len(q_ht_arr) > 0 else None,
                'est_true_val_capture_ratio': (
                    float(q_v_arr.mean() / ex_v.mean())
                    if (len(q_v_arr) > 0 and len(ex_v) > 0 and float(ex_v.mean()) > 1e-12) else None
                ),
                'pred_val_capture_pct': pred_val_capture_pct,
                'fl_v_weighted_cov_hatv': fl_v_weighted_cov_hatv,
                'fl_meta': fl_meta if fl_meta else None,
                'selector_sec': selector_sec,
                'probe_spearman_v': None,
                'probe_pearson_v': None,
                'probe_spearman_ht': None,
                'probe_r2_ht': None,
                'probe_spearman_log_rkl': None,
                'probe_r2_log_rkl': None,
                'probe_topB_capture_pct': None,
                'probe_topB_lift_vs_rand': None,
            }

            # Evaluate pre-update predictions strictly on the unbiased Explore-First probe
            if v_hat_all is not None and len(explore_flat_idxs) >= 3:
                vh_ex = v_hat_all[explore_flat_idxs]
                hth_ex = ht_hat_all[explore_flat_idxs]
                ldh_ex = ld_hat_all[explore_flat_idxs]
                ex_log_rkl = np.log1p(np.maximum(ex_rkl, 0.0))
                router_diag['probe_spearman_v'] = _spearman_np(vh_ex, ex_v)
                router_diag['probe_pearson_v'] = _pearson_np(vh_ex, ex_v)
                router_diag['probe_spearman_ht'] = _spearman_np(hth_ex, ex_ht)
                router_diag['probe_r2_ht'] = _r2_np(ex_ht, hth_ex)
                router_diag['probe_spearman_log_rkl'] = _spearman_np(ldh_ex, ex_log_rkl)
                router_diag['probe_r2_log_rkl'] = _r2_np(ex_log_rkl, ldh_ex)
                k_sub = max(1, int(round(float(state_budget_frac) * len(explore_flat_idxs))))
                top_pred_sub = np.argsort(vh_ex, kind='mergesort')[-k_sub:]
                top_ora_sub = np.argsort(ex_v, kind='mergesort')[-k_sub:]
                ora_sum = float(ex_v[top_ora_sub].sum())
                router_diag['probe_topB_capture_pct'] = (
                    100.0 * float(ex_v[top_pred_sub].sum()) / ora_sum if ora_sum > 1e-12 else None
                )
                ex_mean = float(ex_v.mean())
                router_diag['probe_topB_lift_vs_rand'] = (
                    float(ex_v[top_pred_sub].mean()) / ex_mean if ex_mean > 1e-12 else None
                )

            if len(exploit_flat_idxs) > 0:
                xp_vals = [flat_to_val[int(fi)] for fi in exploit_flat_idxs]
                xp_rkl = np.asarray([x[0] for x in xp_vals], dtype=np.float64)
                xp_ht = np.asarray([x[1] for x in xp_vals], dtype=np.float64)
                xp_v = np.asarray([x[2] for x in xp_vals], dtype=np.float64)
                router_diag['exploit_mean_v'] = float(xp_v.mean())
                router_diag['exploit_mean_ht'] = float(xp_ht.mean())
                router_diag['exploit_p50_ht'] = float(np.percentile(xp_ht, 50))
                router_diag['exploit_p90_ht'] = float(np.percentile(xp_ht, 90))
                router_diag['exploit_ht_gt2_frac'] = float((xp_ht > 2.0).mean())
                router_diag['exploit_ht_gt3_frac'] = float((xp_ht > 3.0).mean())
                router_diag['exploit_low_v_frac'] = float((xp_v < 0.25).mean())
                router_diag['exploit_mean_rkl'] = float(xp_rkl.mean())
                if v_hat_all is not None:
                    vh_xp = v_hat_all[exploit_flat_idxs]
                    router_diag['exploit_mean_hatv'] = float(vh_xp.mean())
                    router_diag['exploit_hatv_low_frac'] = float((vh_xp < 0.25).mean())
                if router_diag['explore_mean_v'] is not None and router_diag['explore_mean_v'] > 1e-12:
                    router_diag['exploit_vs_explore_v_ratio'] = float(xp_v.mean() / router_diag['explore_mean_v'])

            # Fit router strictly AFTER recording pre-update probe diagnostics, using ONLY within-budget queried training states
            if len(q_flat_arr) > 0:
                router_fit_sec = router.add_and_fit(
                    X_round_all[q_flat_arr], q_rkl_arr, q_ht_arr, round_idx=round_idx,
                )
            router_diag['buffer_size_after'] = router.buffer_size
            router_diag['router_predict_sec'] = router_predict_sec
            router_diag['router_fit_sec'] = router_fit_sec

        elif mode in ('oracle_value', 'anti_oracle'):
            # Re-index values cleanly across 0..total_chunks-1 and select Top-K (oracle) or Bottom-K (anti_oracle)
            v_all = np.array([flat_to_val[i][2] for i in range(total_chunks)], dtype=np.float64)
            ht_all = np.array([flat_to_val[i][1] for i in range(total_chunks)], dtype=np.float64)
            rkl_all = np.array([flat_to_val[i][0] for i in range(total_chunks)], dtype=np.float64)
            train_opd_masks = [np.zeros(len(tr.imgs), dtype=bool) for tr in trajs]
            if k_budget > 0:
                order = np.argsort(v_all, kind='mergesort')
                sel_flat = order[-k_budget:] if mode == 'oracle_value' else order[:k_budget]
                sel_set = set(int(x) for x in sel_flat.tolist())
                for idx in sel_flat:
                    ti, m = flat_pairs[int(idx)]
                    train_opd_masks[ti][m] = True
                # Drop unselected tea_lp_all entries immediately to keep memory lean
                for idx, pair in enumerate(flat_pairs):
                    if idx not in sel_set and pair in tea_lp_all_map:
                        del tea_lp_all_map[pair]
                router_diag = {
                    'round_all_mean_v': float(v_all.mean()),
                    'round_all_mean_ht': float(ht_all.mean()),
                    'round_all_mean_rkl': float(rkl_all.mean()),
                    'selected_mean_v': float(v_all[sel_flat].mean()),
                    'selected_mean_ht': float(ht_all[sel_flat].mean()),
                    'selected_mean_rkl': float(rkl_all[sel_flat].mean()),
                    'selected_vs_all_v_ratio': float(v_all[sel_flat].mean() / max(float(v_all.mean()), 1e-12)),
                }

    train_strata = _count_strata(trajs, train_opd_masks)
    n_train_opd_chunks = int(sum(int(m.sum()) for m in train_opd_masks))

    # Read-only online effective gradient rank & hidden effective rank on actual selected OPD states S
    grad_rank_stats: Optional[dict] = None
    if is_value_mode and n_train_opd_chunks >= 2 and trajs and trajs[0].stu_lp_all is not None:
        sel_pairs_er = [(ti, int(m)) for ti, msk in enumerate(train_opd_masks) for m in np.flatnonzero(msk)]
        if len(sel_pairs_er) >= 2:
            H_sel_er = np.stack([trajs[ti].stu_hidden[m] for ti, m in sel_pairs_er], axis=0) if trajs[0].stu_hidden is not None else None
            s_lp_er = np.stack([trajs[ti].stu_lp_all[m] for ti, m in sel_pairs_er], axis=0)
            t_lp_er = np.stack([tea_lp_all_map[(ti, m)] for ti, m in sel_pairs_er], axis=0)
            vm_er = np.stack([trajs[ti].valid_mask[m] for ti, m in sel_pairs_er], axis=0)
            er_dev = router.device if router is not None else 'auto'
            grad_rank_stats = compute_selected_eff_rank_stats(H_sel_er, s_lp_er, t_lp_er, vm_er, device=er_dev)
            del H_sel_er, s_lp_er, t_lp_er, vm_er

    # 4. Assemble active chunk samples with strict trajectory-level length normalization
    per_traj_chunks: list[list[dict]] = []
    n_grpo_chunks = n_opd_chunks = 0

    for ti, tr in enumerate(trajs):
        M = len(tr.imgs)
        qm = train_opd_masks[ti]
        g_adv = float(grpo_adv[ti])
        t_items = []
        for m in range(M):
            has_opd = bool(qm[m])
            if mode == 'grpo':
                use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
            elif mode == 'full_opd':
                use_g, use_o, gw = False, has_opd, 0.0
            elif mode == 'grpo_full_opd':
                use_g, use_o, gw = abs(g_adv) > 1e-8, has_opd, 1.0
            elif mode == 'hard_routing':
                if tr.reward >= 0.5:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
                else:
                    use_g, use_o, gw = False, has_opd, 0.0
            elif mode == 'grpo_fail_opd':
                if tr.reward >= 0.5:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
                else:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, has_opd, 1.0
            elif mode == 'temporal_frame_routing':
                if tr.reward >= 0.5:
                    use_g, use_o, gw = abs(g_adv) > 1e-8, False, 1.0
                else:
                    use_g = (abs(g_adv) > 1e-8) and (fail_grpo_weight > 0.0)
                    use_o = has_opd
                    gw = fail_grpo_weight
            elif mode in ('state_random', 'state_temporal', 'v_srpo', 'oracle_value', 'anti_oracle'):
                use_g = (tr.reward >= 0.5) and (abs(g_adv) > 1e-8)
                use_o = has_opd
                gw = 1.0 if use_g else 0.0
            elif mode in ('v_srpo_nogrpo', 'v_fl_nogrpo', 'state_random_nogrpo', 'repop', 'random_matched', 'clock_rollback'):
                use_g = False
                use_o = has_opd
                gw = 0.0
            else:
                raise ValueError(mode)

            if not (use_g or use_o):
                continue

            adv_pg = np.zeros((NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
            if use_g:
                adv_pg += gw * g_adv
                n_grpo_chunks += 1
            if use_o:
                n_opd_chunks += 1
                if opd_loss == 'sampled_ppo':
                    adv_pg += lam_opd * opd_adv_list[ti][m]

            t_items.append({
                'img': tr.imgs[m],
                'instruction': tr.instruction,
                'token_ids': tr.token_ids[m],
                'old_log_probs': tr.old_log_probs[m],
                'valid_mask': tr.valid_mask[m],
                'n_valid_toks': float(tr.valid_mask[m].sum()),
                'adv_pg': adv_pg,
                'adv_grpo': np.full((NUM_CHUNKS, ACTION_DIM), gw * g_adv, dtype=np.float32) if use_g else None,
                'adv_opd': opd_adv_list[ti][m] if (use_o and opd_loss == 'native_opd') else None,
                'has_pg': use_g or (use_o and opd_loss == 'sampled_ppo'),
                'has_grpo': bool(use_g),
                'has_native_opd': bool(use_o and opd_loss in ('native_opd', 'exact_rkl', 'exact_js')),
                'has_exact_opd': use_o and need_full_dist,
                'tea_lp_all': tea_lp_all_map.get((ti, m), None),
                'reward': tr.reward,
            })
        if t_items:
            per_traj_chunks.append(t_items)

    samples = []
    n_active_trajs = len(per_traj_chunks)
    for t_items in per_traj_chunks:
        w = 1.0 / (n_active_trajs * len(t_items))
        for it in t_items:
            it['weight'] = w
            samples.append(it)

    if raw_opd_vals:
        raw_cat = np.concatenate(raw_opd_vals)
        opd_stats = {
            'opd_raw_mean': float(raw_cat.mean()),
            'opd_reverse_kl_est': float((-raw_cat).mean()),
            'opd_raw_std': float(raw_cat.std()),
            'opd_raw_p05': float(np.percentile(raw_cat, 5)),
            'opd_raw_p50': float(np.percentile(raw_cat, 50)),
            'opd_raw_p95': float(np.percentile(raw_cat, 95)),
            'opd_pos_frac': float((raw_cat > 0).mean()),
            'opd_clip_frac': float((np.abs(raw_cat) >= opd_clip).mean()) if opd_clip > 0.0 else 0.0,
            'teacher_ent_mean': float(np.concatenate(teacher_ents).mean()),
        }
    else:
        opd_stats = {
            'opd_raw_mean': 0.0, 'opd_reverse_kl_est': 0.0, 'opd_raw_std': 0.0,
            'opd_raw_p05': 0.0, 'opd_raw_p50': 0.0, 'opd_raw_p95': 0.0,
            'opd_pos_frac': 0.0, 'opd_clip_frac': 0.0, 'teacher_ent_mean': 0.0,
        }

    total_valid_toks = int(sum(int(tr.valid_mask.sum()) for tr in trajs))
    succ_valid_toks = int(sum(int(tr.valid_mask.sum()) for tr in trajs if tr.reward >= 0.5))
    nonzero_grpo_valid_toks = int(sum(int(it['n_valid_toks']) for it in samples if it['has_grpo']))
    n_groups = len(by_group)

    stats = {
        'n_trajs': len(trajs),
        'n_succ': int(sum(tr.reward >= 0.5 for tr in trajs)),
        'n_fail': int(sum(tr.reward < 0.5 for tr in trajs)),
        'rollout_sr': float(np.mean([tr.reward for tr in trajs])),
        'env_steps': int(sum(tr.env_steps for tr in trajs)),
        'max_traj_env_steps': int(max(tr.env_steps for tr in trajs)) if trajs else 0,
        'total_chunks': total_chunks,
        'succ_chunks': total_succ_chunks,
        'fail_chunks': total_fail_chunks,
        'total_valid_toks': total_valid_toks,
        'succ_valid_toks': succ_valid_toks,
        'nonzero_grpo_valid_toks': nonzero_grpo_valid_toks,
        'succ_token_frac': succ_valid_toks / max(total_valid_toks, 1),
        'nonzero_grpo_token_frac': nonzero_grpo_valid_toks / max(total_valid_toks, 1),
        'n_all_succ_groups': n_all_succ,
        'n_mixed_groups': n_mixed,
        'n_all_fail_groups': n_all_fail,
        'all_succ_group_frac': n_all_succ / max(n_groups, 1),
        'mixed_group_frac': n_mixed / max(n_groups, 1),
        'all_fail_group_frac': n_all_fail / max(n_groups, 1),
        'teacher_query_chunks': n_query_chunks,
        'teacher_query_trajs': n_query_trajs,
        'teacher_query_frac': n_query_chunks / max(total_chunks, 1),
        'teacher_saving_pct': 100.0 * (1.0 - n_query_chunks / max(total_chunks, 1)),
        'train_opd_chunks': n_train_opd_chunks,
        'train_opd_frac': n_train_opd_chunks / max(total_chunks, 1),
        'teacher_gpu_sec': teacher_gpu_sec,
        'router_predict_sec': router_predict_sec,
        'selector_sec': selector_sec,
        'router_fit_sec': router_fit_sec,
        'router_diag': router_diag,
        'repop_predictor_diag': repop_pred_diag,
        'grad_rank_stats': grad_rank_stats,
        'n_active_trajs': n_active_trajs,
        'n_active_chunks': len(samples),
        'n_grpo_chunks': n_grpo_chunks,
        'n_opd_chunks': n_opd_chunks,
        'all_strata': _count_strata(trajs, [np.ones(len(tr.imgs), dtype=bool) for tr in trajs]),
        'q_strata': q_strata,
        'train_strata': train_strata,
        'coverage_stats': _compute_coverage_stats(trajs, train_opd_masks),
        'student_ent_mean': float(np.mean([tr.student_ent.mean() for tr in trajs])),
        **opd_stats,
    }
    return samples, stats


def _grad_l2_norm(params) -> float:
    sq = 0.0
    for p in params:
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


def _update_ema_grad_balance(
    state: dict,
    raw_grpo_gn: float,
    raw_opd_gn: float,
    decay: float,
    min_lam: float,
    max_lam: float,
    eps: float,
    default_lam: float,
) -> tuple[float, bool, Optional[float]]:
    """Updates EMA of lambda_raw = ||g_GRPO|| / (||g_OPD|| + eps) cleanly.

    - First valid ratio initializes EMA directly.
    - Subsequent valid steps apply ema = decay * ema + (1 - decay) * lambda_raw.
    - Empty branch or near-zero gradient (<= eps) skips EMA update.
    - Returns (clamped lambda_eff, ema_updated, lambda_raw_or_None).
    """
    if raw_grpo_gn > eps and raw_opd_gn > eps:
        lam_raw = raw_grpo_gn / (raw_opd_gn + eps)
        if state['ema'] is None:
            state['ema'] = lam_raw
        else:
            state['ema'] = decay * state['ema'] + (1.0 - decay) * lam_raw
        lam_eff = min(max(state['ema'], min_lam), max_lam)
        return lam_eff, True, lam_raw
    lam_eff = min(max(state['ema'], min_lam), max_lam) if state['ema'] is not None else default_lam
    return lam_eff, False, None


def ppo_update_round(
    student: OpenVLAOFTModelWrapper,
    optimizer,
    samples: list[dict],
    train_temp: float,
    opd_loss: str,
    lam_opd: float,
    ppo_epochs: int,
    opt_steps_per_epoch: int,
    micro_batch_size: int,
    clip_low: float,
    clip_high: float,
    kl_stop: float,
    grad_clip: float,
    rng: np.random.Generator,
    recompute_old_lp: bool = False,
    agg_mode: str = 'traj_mean',
    grad_balance: str = 'none',
    grad_bal_state: Optional[dict] = None,
    grad_bal_ema_decay: float = 0.9,
    grad_bal_min_lam: float = 0.05,
    grad_bal_max_lam: float = 1.0,
    grad_bal_eps: float = 1e-8,
    round_total_valid_toks: int = 0,
) -> dict:
    """Phase 3: Reload Student to GPU and run clipped PPO/GRPO + OPD updates.

    Supports:
      - `opd_loss == 'native_opd'`: Strictly decoupled loss
            L = L_GRPO^succ (PPO-clipped surrogate) + lam_eff * L_NativeOPD^fail (-log pi * sg(r_OPD))
        with zero-extra-VRAM disjoint branch gradient-norm & cosine tracking, plus optional
        `grad_balance == 'ema_ratio'` dynamic EMA ratio balancing.
      - Legacy `sampled_ppo`, `exact_rkl`, `exact_fkl` modes preserved unchanged.
      - `kl_stop <= 0.0` disables early stopping while preserving full KL monitoring.
    """
    torch = student.torch
    if not samples:
        return {
            'opt_steps': 0, 'loss': 0.0, 'grpo_loss': 0.0, 'opd_loss_val': 0.0,
            'approx_kl': 0.0, 'max_kl': 0.0, 'skipped_mb_kl': None,
            'clip_frac': 0.0, 'grad_norm': 0.0,
            'raw_grpo_grad_norm': 0.0, 'raw_opd_grad_norm': 0.0,
            'grpo_grad_norm': 0.0, 'opd_grad_norm': 0.0,
            'weighted_grpo_grad_norm': 0.0, 'weighted_opd_grad_norm': 0.0,
            'grad_norm_ratio': None, 'weighted_grad_norm_ratio': None, 'grad_cosine': None,
            'lambda_raw_mean': None, 'lambda_eff_mean': lam_opd,
            'lambda_ema_end': grad_bal_state['ema'] if grad_bal_state is not None else None,
            'step_metrics': [],
            'step0_ratio_max_err': None, 'kl_stopped': False, 'train_gpu_sec': 0.0,
        }

    student.to_gpu()
    student.model.eval()
    t0 = time.monotonic()
    t_val = max(float(train_temp), 1e-6)

    # Optional: recompute old_log_probs at exact micro_batch_size for strict zero-drift ratio while preserving behavior_log_probs
    if recompute_old_lp:
        by_inst_all: dict[str, list[int]] = {}
        for i, s in enumerate(samples):
            by_inst_all.setdefault(s['instruction'], []).append(i)
        with torch.no_grad():
            for inst, idxs in by_inst_all.items():
                p_cpu = student.encode_prompt_cpu(inst)
                for s in range(0, len(idxs), micro_batch_size):
                    sub = idxs[s:s + micro_batch_size]
                    logits = student.forward_chunk_logits([samples[i]['img'] for i in sub], p_cpu, fixed_batch_size=micro_batch_size)
                    lp_all = (logits / t_val).log_softmax(dim=-1)
                    toks = torch.as_tensor(np.stack([samples[i]['token_ids'] for i in sub]), device=student.device, dtype=torch.long)
                    rec_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1).cpu().numpy()
                    for k, i in enumerate(sub):
                        samples[i]['old_log_probs'] = rec_lp[k]

    lora_params = [p for p in student.model.parameters() if p.requires_grad]
    n_samples = len(samples)
    steps_per_ep = max(1, min(opt_steps_per_epoch, max(1, n_samples // micro_batch_size)))

    losses, grpo_losses, opd_losses = [], [], []
    kls, clip_fracs, gnorms = [], [], []
    raw_grpo_gnorms, raw_opd_gnorms = [], []
    grpo_gnorms, opd_gnorms, gn_ratios, w_gn_ratios, grad_cosines = [], [], [], [], []
    lam_raws, lam_effs = [], []
    step_metrics: list[dict] = []
    step0_ratio_max_err: Optional[float] = None
    kl_stopped = False
    skipped_mb_kl: Optional[float] = None
    total_opt_steps = 0

    for ep in range(ppo_epochs):
        perm = rng.permutation(n_samples)
        chunks_split = np.array_split(perm, steps_per_ep)

        for idxs in chunks_split:
            if len(idxs) == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            mb_weight_sum = sum(samples[i]['weight'] for i in idxs)
            mb_valid_toks = sum(samples[i]['n_valid_toks'] for i in idxs)
            if mb_weight_sum <= 0 or mb_valid_toks <= 0:
                continue
            step_tok_denom = (
                max(float(round_total_valid_toks) / float(steps_per_ep), 1.0)
                if (agg_mode == 'round_token_mean' and round_total_valid_toks > 0)
                else float(mb_valid_toks)
            )

            mb_succ_toks = sum(samples[i]['n_valid_toks'] for i in idxs if samples[i]['reward'] >= 0.5)
            mb_grpo_toks = sum(samples[i]['n_valid_toks'] for i in idxs if samples[i]['has_grpo'])

            mb_loss_val = 0.0
            mb_grpo_loss_val = 0.0
            mb_opd_loss_val = 0.0
            mb_kl_num = 0.0
            mb_clip_num = 0.0
            mb_clip_denom = 0
            mb_tok_cnt = 0
            raw_grpo_gn = 0.0
            raw_opd_gn = 0.0
            step_grpo_gn = 0.0
            step_opd_gn = 0.0
            step_grad_cos: Optional[float] = None
            step_lam_raw: Optional[float] = None
            step_lam_eff = lam_opd
            step_ema_updated = False

            if opd_loss in ('native_opd', 'exact_rkl', 'exact_js'):
                kl_seen_idxs: set[int] = set()

                def _run_native_branch(branch_idxs: list[int], branch_kind: str, opd_scale: float = 1.0) -> float:
                    nonlocal step0_ratio_max_err, mb_kl_num, mb_clip_num, mb_clip_denom, mb_tok_cnt
                    b_loss = 0.0
                    by_inst_b: dict[str, list[int]] = {}
                    for i in branch_idxs:
                        by_inst_b.setdefault(samples[i]['instruction'], []).append(int(i))
                    for inst, inst_idxs in by_inst_b.items():
                        p_cpu = student.encode_prompt_cpu(inst)
                        for s in range(0, len(inst_idxs), micro_batch_size):
                            sub_i = inst_idxs[s:s + micro_batch_size]
                            imgs = [samples[i]['img'] for i in sub_i]
                            toks = torch.as_tensor(np.stack([samples[i]['token_ids'] for i in sub_i]), device=student.device, dtype=torch.long)
                            old_lp = torch.as_tensor(np.stack([samples[i]['old_log_probs'] for i in sub_i]), device=student.device, dtype=torch.float32)
                            vm = torch.as_tensor(np.stack([samples[i]['valid_mask'] for i in sub_i]), device=student.device, dtype=torch.float32)

                            logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_batch_size)
                            lp_all = (logits / t_val).log_softmax(dim=-1)
                            new_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1)

                            def _opd_tok_loss():
                                if opd_loss == 'native_opd':
                                    adv_o = torch.as_tensor(np.stack([samples[i]['adv_opd'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                    return -opd_scale * new_lp * adv_o
                                t_lp_all = torch.as_tensor(np.stack([samples[i]['tea_lp_all'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                s_p = lp_all.exp()
                                if opd_loss == 'exact_rkl':
                                    tok_div = (s_p * (lp_all - t_lp_all)).sum(dim=-1)
                                else:  # exact_js
                                    t_p = t_lp_all.exp()
                                    log_m = torch.log((0.5 * (s_p + t_p)).clamp_min(1e-12))
                                    tok_div = 0.5 * (s_p * (lp_all - log_m)).sum(dim=-1) + 0.5 * (t_p * (t_lp_all - log_m)).sum(dim=-1)
                                return opd_scale * tok_div

                            if branch_kind == 'opd':
                                with torch.no_grad():
                                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                                    ratio = log_ratio.exp()
                                tok_loss = _opd_tok_loss() * vm
                            elif branch_kind == 'grpo':
                                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                                ratio = log_ratio.exp()
                                adv_g = torch.as_tensor(np.stack([samples[i]['adv_grpo'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                surr1 = ratio * adv_g
                                surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_g
                                tok_loss = -torch.minimum(surr1, surr2) * vm
                            else:
                                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                                ratio = log_ratio.exp()
                                adv_g = torch.as_tensor(np.stack([samples[i]['adv_grpo'] for i in sub_i]), device=student.device, dtype=torch.float32)
                                surr1 = ratio * adv_g
                                surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_g
                                tok_loss = (-torch.minimum(surr1, surr2) + _opd_tok_loss()) * vm

                            if total_opt_steps == 0:
                                vm_bool = vm > 0.5
                                if vm_bool.any():
                                    err = float((ratio.detach()[vm_bool] - 1.0).abs().max().item())
                                    step0_ratio_max_err = err if step0_ratio_max_err is None else max(step0_ratio_max_err, err)

                            if agg_mode in ('token_mean', 'round_token_mean'):
                                micro_loss = tok_loss.sum() / step_tok_denom
                            else:
                                w = torch.as_tensor([samples[i]['weight'] / mb_weight_sum for i in sub_i], device=student.device, dtype=torch.float32)
                                vm_denom = vm.sum(dim=(1, 2)).clamp_min(1.0)
                                micro_loss = ((tok_loss.sum(dim=(1, 2)) / vm_denom) * w).sum()

                            micro_loss.backward()
                            b_loss += float(micro_loss.detach().item())

                            with torch.no_grad():
                                r_det = ratio.detach()
                                lr_det = log_ratio.detach()
                                k3 = (r_det - 1.0 - lr_det) * vm
                                for loc_b, sample_idx in enumerate(sub_i):
                                    if sample_idx not in kl_seen_idxs:
                                        kl_seen_idxs.add(sample_idx)
                                        mb_kl_num += float(k3[loc_b].sum().item())
                                        mb_tok_cnt += int(vm[loc_b].sum().item())
                                if branch_kind in ('grpo', 'both'):
                                    clipped = (((r_det < 1.0 - clip_low) | (r_det > 1.0 + clip_high)).float()) * vm
                                    mb_clip_num += float(clipped.sum().item())
                                    mb_clip_denom += int(vm.sum().item())
                    return b_loss

                # Include overlapping success chunks cleanly in BOTH branch passes so exact ||g_GRPO||, ||g_OPD||, cos are always computed!
                all_opd_idxs = [int(i) for i in idxs if samples[i]['has_native_opd']]
                all_grpo_idxs = [int(i) for i in idxs if samples[i]['has_grpo']]

                use_ema_bal = (grad_balance == 'ema_ratio')
                if use_ema_bal and grad_bal_state is None:
                    grad_bal_state = {'ema': None}

                if all_opd_idxs and all_grpo_idxs:
                    # Compute RAW unweighted OPD gradient first (scale=1.0), stash on CPU (0 extra GPU VRAM)
                    raw_opd_loss = _run_native_branch(all_opd_idxs, 'opd', opd_scale=1.0)
                    raw_opd_gn = _grad_l2_norm(lora_params)
                    stashed_opd = [p.grad.detach().cpu().clone() if p.grad is not None else None for p in lora_params]
                    optimizer.zero_grad(set_to_none=True)

                    # Compute RAW GRPO gradient
                    mb_grpo_loss_val = _run_native_branch(all_grpo_idxs, 'grpo')
                    raw_grpo_gn = _grad_l2_norm(lora_params)

                    if use_ema_bal:
                        step_lam_eff, step_ema_updated, step_lam_raw = _update_ema_grad_balance(
                            grad_bal_state, raw_grpo_gn, raw_opd_gn,
                            grad_bal_ema_decay, grad_bal_min_lam, grad_bal_max_lam, grad_bal_eps, lam_opd,
                        )
                    else:
                        step_lam_eff = lam_opd
                        step_lam_raw = (raw_grpo_gn / (raw_opd_gn + grad_bal_eps)) if (raw_grpo_gn > grad_bal_eps and raw_opd_gn > grad_bal_eps) else None

                    step_grpo_gn = raw_grpo_gn
                    step_opd_gn = step_lam_eff * raw_opd_gn
                    mb_opd_loss_val = step_lam_eff * raw_opd_loss

                    dot_prod = 0.0
                    for p, g_cpu in zip(lora_params, stashed_opd):
                        if g_cpu is None:
                            continue
                        g_gpu = g_cpu.to(p.device)
                        if p.grad is None:
                            p.grad = g_gpu * step_lam_eff
                        else:
                            dot_prod += float((p.grad.detach().float() * g_gpu.float()).sum().item())
                            p.grad.add_(g_gpu, alpha=step_lam_eff)
                        del g_gpu
                    del stashed_opd
                    if raw_grpo_gn > 1e-12 and raw_opd_gn > 1e-12:
                        step_grad_cos = dot_prod / (raw_grpo_gn * raw_opd_gn)
                    mb_loss_val = mb_grpo_loss_val + mb_opd_loss_val
                else:
                    if all_opd_idxs and not all_grpo_idxs:
                        raw_opd_loss = _run_native_branch(all_opd_idxs, 'opd', opd_scale=1.0)
                        raw_opd_gn = _grad_l2_norm(lora_params)
                        if use_ema_bal:
                            step_lam_eff, step_ema_updated, step_lam_raw = _update_ema_grad_balance(
                                grad_bal_state, 0.0, raw_opd_gn,
                                grad_bal_ema_decay, grad_bal_min_lam, grad_bal_max_lam, grad_bal_eps, lam_opd,
                            )
                        else:
                            step_lam_eff = lam_opd
                        if step_lam_eff != 1.0:
                            for p in lora_params:
                                if p.grad is not None:
                                    p.grad.mul_(step_lam_eff)
                        step_opd_gn = step_lam_eff * raw_opd_gn
                        mb_opd_loss_val = step_lam_eff * raw_opd_loss
                        mb_loss_val = mb_opd_loss_val
                    elif all_grpo_idxs and not all_opd_idxs:
                        mb_grpo_loss_val = _run_native_branch(all_grpo_idxs, 'grpo')
                        raw_grpo_gn = _grad_l2_norm(lora_params)
                        if use_ema_bal:
                            step_lam_eff, step_ema_updated, step_lam_raw = _update_ema_grad_balance(
                                grad_bal_state, raw_grpo_gn, 0.0,
                                grad_bal_ema_decay, grad_bal_min_lam, grad_bal_max_lam, grad_bal_eps, lam_opd,
                            )
                        else:
                            step_lam_eff = lam_opd
                        step_grpo_gn = raw_grpo_gn
                        mb_loss_val = mb_grpo_loss_val
            else:
                by_inst: dict[str, list[int]] = {}
                for i in idxs:
                    by_inst.setdefault(samples[i]['instruction'], []).append(int(i))

                for inst, inst_idxs in by_inst.items():
                    p_cpu = student.encode_prompt_cpu(inst)
                    for s in range(0, len(inst_idxs), micro_batch_size):
                        sub_i = inst_idxs[s:s + micro_batch_size]
                        imgs = [samples[i]['img'] for i in sub_i]
                        toks = torch.as_tensor(np.stack([samples[i]['token_ids'] for i in sub_i]), device=student.device, dtype=torch.long)
                        old_lp = torch.as_tensor(np.stack([samples[i]['old_log_probs'] for i in sub_i]), device=student.device, dtype=torch.float32)
                        vm = torch.as_tensor(np.stack([samples[i]['valid_mask'] for i in sub_i]), device=student.device, dtype=torch.float32)
                        adv_pg = torch.as_tensor(np.stack([samples[i]['adv_pg'] for i in sub_i]), device=student.device, dtype=torch.float32)
                        w = torch.as_tensor([samples[i]['weight'] / mb_weight_sum for i in sub_i], device=student.device, dtype=torch.float32)

                        logits = student.forward_chunk_logits(imgs, p_cpu, fixed_batch_size=micro_batch_size)
                        lp_all = (logits / t_val).log_softmax(dim=-1)
                        new_lp = lp_all.gather(-1, (toks - LO)[..., None]).squeeze(-1)

                        log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                        ratio = log_ratio.exp()

                        if total_opt_steps == 0:
                            vm_bool = vm > 0.5
                            if vm_bool.any():
                                err = float((ratio[vm_bool] - 1.0).abs().max().item())
                                step0_ratio_max_err = err if step0_ratio_max_err is None else max(step0_ratio_max_err, err)

                        # Masked PPO/GRPO surrogate loss
                        surr1 = ratio * adv_pg
                        surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_pg
                        vm_denom = vm.sum(dim=(1, 2)).clamp_min(1.0)
                        per_chunk_loss = -(torch.minimum(surr1, surr2) * vm).sum(dim=(1, 2)) / vm_denom

                        # Optional exact full-vocab categorical Reverse-KL or Forward-KL on routed chunks
                        if opd_loss in ('exact_rkl', 'exact_fkl'):
                            exact_flags = [samples[i]['has_exact_opd'] for i in sub_i]
                            if any(exact_flags):
                                ex_loss = torch.zeros_like(per_chunk_loss)
                                for loc_b, i in enumerate(sub_i):
                                    if not samples[i]['has_exact_opd']:
                                        continue
                                    t_lp_all = torch.as_tensor(samples[i]['tea_lp_all'], device=student.device, dtype=torch.float32)
                                    s_lp = lp_all[loc_b]
                                    if opd_loss == 'exact_rkl':
                                        s_p = s_lp.exp()
                                        tok_kl = (s_p * (s_lp - t_lp_all)).sum(dim=-1)
                                    else:
                                        t_p = t_lp_all.exp()
                                        tok_kl = (t_p * (t_lp_all - s_lp)).sum(dim=-1)
                                    ex_loss[loc_b] = lam_opd * (tok_kl * vm[loc_b]).sum() / vm_denom[loc_b]
                                per_chunk_loss = per_chunk_loss + ex_loss

                        micro_loss = (per_chunk_loss * w).sum()
                        micro_loss.backward()

                        mb_loss_val += float(micro_loss.detach().item())
                        with torch.no_grad():
                            k3 = (ratio - 1.0 - log_ratio) * vm
                            mb_kl_num += float(k3.sum().item())
                            clipped = (((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float()) * vm
                            n_tok = int(vm.sum().item())
                            mb_clip_num += float(clipped.sum().item())
                            mb_clip_denom += n_tok
                            mb_tok_cnt += n_tok

            mb_kl = mb_kl_num / max(mb_tok_cnt, 1)
            mb_cf = mb_clip_num / max(mb_clip_denom, 1) if mb_clip_denom > 0 else 0.0

            # PRE-STEP KL EARLY STOP (Zero 1-step lag! Disabled when kl_stop <= 0.0)
            if kl_stop > 0.0 and total_opt_steps >= 1 and mb_kl > kl_stop:
                optimizer.zero_grad(set_to_none=True)
                kl_stopped = True
                skipped_mb_kl = mb_kl
                break

            gn = float(torch.nn.utils.clip_grad_norm_(lora_params, grad_clip).item())
            optimizer.step()
            total_opt_steps += 1
            losses.append(mb_loss_val)
            grpo_losses.append(mb_grpo_loss_val)
            opd_losses.append(mb_opd_loss_val)
            kls.append(mb_kl)
            clip_fracs.append(mb_cf)
            gnorms.append(gn)
            raw_grpo_gnorms.append(raw_grpo_gn)
            raw_opd_gnorms.append(raw_opd_gn)
            grpo_gnorms.append(step_grpo_gn)
            opd_gnorms.append(step_opd_gn)
            lam_effs.append(step_lam_eff)
            if step_lam_raw is not None:
                lam_raws.append(step_lam_raw)
            if raw_opd_gn > 1e-12 and raw_grpo_gn > 1e-12:
                gn_ratios.append(raw_grpo_gn / raw_opd_gn)
            if step_opd_gn > 1e-12 and step_grpo_gn > 1e-12:
                w_gn_ratios.append(step_grpo_gn / step_opd_gn)
            if step_grad_cos is not None:
                grad_cosines.append(step_grad_cos)
            step_metrics.append({
                'step': total_opt_steps,
                'loss': mb_loss_val,
                'grpo_loss': mb_grpo_loss_val,
                'opd_loss_val': mb_opd_loss_val,
                'raw_grpo_grad_norm': raw_grpo_gn,
                'raw_opd_grad_norm': raw_opd_gn,
                'weighted_grpo_grad_norm': step_grpo_gn,
                'weighted_opd_grad_norm': step_opd_gn,
                'merged_grad_norm': gn,
                'grad_cosine': step_grad_cos,
                'lambda_raw': step_lam_raw,
                'lambda_ema': grad_bal_state['ema'] if grad_bal_state is not None else None,
                'lambda_eff': step_lam_eff,
                'ema_updated': step_ema_updated,
                'mb_succ_token_frac': mb_succ_toks / max(mb_valid_toks, 1.0),
                'mb_nonzero_grpo_token_frac': mb_grpo_toks / max(mb_valid_toks, 1.0),
                'approx_kl': mb_kl,
                'clip_frac': mb_cf,
            })

        if kl_stopped:
            break

    return {
        'opt_steps': total_opt_steps,
        'loss': float(np.mean(losses)) if losses else 0.0,
        'grpo_loss': float(np.mean(grpo_losses)) if grpo_losses else 0.0,
        'opd_loss_val': float(np.mean(opd_losses)) if opd_losses else 0.0,
        'approx_kl': float(np.mean(kls)) if kls else 0.0,
        'max_kl': float(np.max(kls)) if kls else 0.0,
        'skipped_mb_kl': skipped_mb_kl,
        'clip_frac': float(np.mean(clip_fracs)) if clip_fracs else 0.0,
        'grad_norm': float(np.mean(gnorms)) if gnorms else 0.0,
        'raw_grpo_grad_norm': float(np.mean(raw_grpo_gnorms)) if raw_grpo_gnorms else 0.0,
        'raw_opd_grad_norm': float(np.mean(raw_opd_gnorms)) if raw_opd_gnorms else 0.0,
        'grpo_grad_norm': float(np.mean(grpo_gnorms)) if grpo_gnorms else 0.0,
        'opd_grad_norm': float(np.mean(opd_gnorms)) if opd_gnorms else 0.0,
        'weighted_grpo_grad_norm': float(np.mean(grpo_gnorms)) if grpo_gnorms else 0.0,
        'weighted_opd_grad_norm': float(np.mean(opd_gnorms)) if opd_gnorms else 0.0,
        'grad_norm_ratio': float(np.mean(gn_ratios)) if gn_ratios else None,
        'weighted_grad_norm_ratio': float(np.mean(w_gn_ratios)) if w_gn_ratios else None,
        'grad_cosine': float(np.mean(grad_cosines)) if grad_cosines else None,
        'lambda_raw_mean': float(np.mean(lam_raws)) if lam_raws else None,
        'lambda_eff_mean': float(np.mean(lam_effs)) if lam_effs else lam_opd,
        'lambda_ema_end': grad_bal_state['ema'] if grad_bal_state is not None else None,
        'step_metrics': step_metrics,
        'step0_ratio_max_err': step0_ratio_max_err,
        'kl_stopped': kl_stopped,
        'train_gpu_sec': time.monotonic() - t0,
    }


def compute_fixed_val_teacher_kl(student: OpenVLAOFTModelWrapper, diag_cache: dict, train_temp: float, fixed_batch_size: int = 4) -> dict:
    """Computes exact 256-bin categorical D_KL(p_S || p_T) and D_KL(p_T || p_S) on fixed validation states."""
    torch = student.torch
    student.to_gpu()
    student.model.eval()
    rkl_per_state, fkl_per_state, am_per_state, ent_per_state = [], [], [], []
    strata_rkl: dict[str, list[float]] = {}
    with torch.no_grad():
        for inst, entry in diag_cache.items():
            p_cpu = student.encode_prompt_cpu(inst)
            imgs = entry['imgs']
            tea_lp_all = entry['tea_lp_all']  # [N, 8, 7, 256] float32/float16 on CPU
            strata_tags = entry.get('strata_tags', None)
            for s in range(0, len(imgs), fixed_batch_size):
                e = min(s + fixed_batch_size, len(imgs))
                s_logits = student.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=fixed_batch_size)
                s_lp = (s_logits / train_temp).log_softmax(dim=-1)
                s_p = s_lp.exp()
                t_lp = torch.as_tensor(tea_lp_all[s:e], device=student.device, dtype=torch.float32)
                t_p = t_lp.exp()
                rkl_b = (s_p * (s_lp - t_lp)).sum(dim=-1).mean(dim=(1, 2)).cpu().numpy()
                fkl_b = (t_p * (t_lp - s_lp)).sum(dim=-1).mean(dim=(1, 2)).cpu().numpy()
                am_b = (s_lp.argmax(dim=-1) == t_lp.argmax(dim=-1)).float().mean(dim=(1, 2)).cpu().numpy()
                ent_b = (-(s_p * s_lp).sum(dim=-1)).mean(dim=(1, 2)).cpu().numpy()
                rkl_per_state.extend(rkl_b.tolist())
                fkl_per_state.extend(fkl_b.tolist())
                am_per_state.extend(am_b.tolist())
                ent_per_state.extend(ent_b.tolist())
                if strata_tags is not None:
                    for loc_k, tag in enumerate(strata_tags[s:e]):
                        strata_rkl.setdefault(tag, []).append(float(rkl_b[loc_k]))
    out = {
        'val_stu_tea_rkl': float(np.mean(rkl_per_state)),
        'val_stu_tea_fkl': float(np.mean(fkl_per_state)),
        'val_argmax_match': float(np.mean(am_per_state)),
        'val_stu_ent': float(np.mean(ent_per_state)),
    }
    if strata_rkl:
        out['strata_rkl'] = {k: float(np.mean(v)) for k, v in sorted(strata_rkl.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unit-test-routing', action='store_true')
    ap.add_argument('--mode', default='grpo', choices=[
        'grpo', 'full_opd', 'grpo_full_opd', 'hard_routing', 'grpo_fail_opd',
        'temporal_frame_routing', 'state_random', 'state_random_nogrpo', 'state_temporal',
        'v_srpo', 'v_srpo_nogrpo', 'v_fl_nogrpo', 'oracle_value', 'anti_oracle',
        'repop', 'random_matched', 'clock_rollback',
    ])
    ap.add_argument('--student-dir', default='')
    ap.add_argument('--teacher-dir', default='')
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--tasks', default='5')
    ap.add_argument('--train-inits', default='0-29')
    ap.add_argument('--eval-inits', default='30-39', help='Held-out validation inits')
    ap.add_argument('--test-inits', default='40-49', help='Independent held-out test inits evaluated ONLY at final round')
    ap.add_argument('--rounds', type=int, default=12)
    ap.add_argument('--groups-per-round', type=int, default=4)
    ap.add_argument('--group-size', type=int, default=8)
    ap.add_argument('--rollout-sub-batch', type=int, default=4)
    ap.add_argument('--train-temp', type=float, default=0.7)
    ap.add_argument('--teacher-temp', type=float, default=1.0)
    ap.add_argument('--eval-temp', type=float, default=0.0)
    ap.add_argument('--eval-temps', default='', help='Comma-separated eval temperatures (e.g. "0.0,1.6"); overrides --eval-temp if non-empty')
    ap.add_argument('--eval-every', type=int, default=2)
    ap.add_argument('--eval-batch-size', type=int, default=10)
    ap.add_argument('--lora-rank', type=int, default=32)
    ap.add_argument('--lora-alpha', type=int, default=16)
    ap.add_argument('--lora-init', default=None)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--lam-opd', type=float, default=0.25)
    ap.add_argument('--opd-clip', type=float, default=5.0, help='Clip raw OPD reward to [-c, c]; set <=0 to disable clipping')
    ap.add_argument('--opd-loss', default='sampled_ppo', choices=['sampled_ppo', 'exact_rkl', 'exact_fkl', 'native_opd', 'exact_js'])
    ap.add_argument('--agg-mode', default='traj_mean', choices=['traj_mean', 'token_mean', 'round_token_mean'], help='Loss aggregation across minibatch')
    ap.add_argument('--state-budget-frac', type=float, default=0.65, help='Exact round-level chunk OPD budget for state_random / state_temporal / v_srpo / oracle_value / anti_oracle')
    ap.add_argument('--router-ridge-alpha', type=float, default=5000.0, help='L2 regularization for dual-head weighted Ridge router')
    ap.add_argument('--router-eta-h', type=float, default=0.92, help='Round recency decay for H_T head')
    ap.add_argument('--router-eta-d', type=float, default=0.75, help='Round recency decay for log1p(RKL) head')
    ap.add_argument('--router-buffer-max', type=int, default=4096, help='FIFO replay cap for online router')
    ap.add_argument('--router-warmup-rounds', type=int, default=2, help='Initial random warmup rounds (at exact budget B) before active routing')
    ap.add_argument('--router-explore-frac', type=float, default=0.15, help='Explore-first uniform random fraction of round query budget K')
    ap.add_argument('--router-device', default='auto', choices=['auto', 'cuda', 'cpu'], help='Solve backend for DualHeadRidgeRouter (auto=CUDA fp64 with CPU fallback)')
    ap.add_argument('--train-max-steps', type=int, default=MAX_STEPS, help='Per-trajectory step horizon during training rollout ONLY (e.g. 256 for Prefix-256); eval always uses full 520 steps')
    ap.add_argument('--target-env-steps', type=int, default=0, help='Optional cumulative executed env-step budget (stops after finishing the round reaching this budget; --rounds acts as cap)')
    ap.add_argument('--repop-warmup-rounds', type=int, default=2, help='RePop initial data-collection rounds with 0 triggers')
    ap.add_argument('--repop-eta-h', type=float, default=0.92, help='RePop entropy predictor round recency decay')
    ap.add_argument('--repop-buffer-max', type=int, default=4096, help='RePop entropy predictor FIFO buffer cap')
    ap.add_argument('--matched-schedule', default='', help='Path to RePop repop_trigger_schedule.json for random_matched control')
    ap.add_argument('--fixed-diag-bank', default='', help='Optional pre-cached shared 640-state .npz diagnostic bank (0 teacher queries)')
    ap.add_argument('--save-milestone-rounds', default='', help='Comma-separated milestone rounds to preserve ckpt_rXX (e.g. "15,30")')
    ap.add_argument('--grad-balance', default='none', choices=['none', 'ema_ratio'], help='Branch gradient balancing mode for native_opd')
    ap.add_argument('--grad-bal-ema-decay', type=float, default=0.9)
    ap.add_argument('--grad-bal-min-lam', type=float, default=0.05)
    ap.add_argument('--grad-bal-max-lam', type=float, default=1.0)
    ap.add_argument('--grad-bal-eps', type=float, default=1e-8)
    ap.add_argument('--ppo-epochs', type=int, default=1)
    ap.add_argument('--opt-steps-per-epoch', type=int, default=4)
    ap.add_argument('--micro-batch-size', type=int, default=4)
    ap.add_argument('--teacher-batch-size', type=int, default=16)
    ap.add_argument('--clip-low', type=float, default=0.2)
    ap.add_argument('--clip-high', type=float, default=0.28)
    ap.add_argument('--kl-stop', type=float, default=0.025, help='Pre-step KL early stop threshold; set <=0 to disable')
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--recompute-old-lp', action='store_true')
    ap.add_argument('--frame-keep-frac', type=float, default=0.4)
    ap.add_argument('--stall-vis-thresh', type=float, default=1.5)
    ap.add_argument('--min-chunks-per-fail', type=int, default=4)
    ap.add_argument('--temporal-strategy', default='stall_entropy', choices=['stall_only', 'stall_entropy', 'stall_random', 'stall_uniform'])
    ap.add_argument('--fail-grpo-weight', type=float, default=0.0)
    ap.add_argument('--diag-val-kl', action='store_true', help='Compute fixed-state exact 256-bin student-teacher RKL at eval rounds (tracked separately)')
    ap.add_argument('--no-offload', action='store_true', help='Keep Student and Teacher resident on GPU (recommended on 80/96GB GPUs; avoids CPU offload overhead & Hopper to_cpu drift)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    if args.unit_test_routing:
        unit_test_routing()
        return

    torch, *_ = _import_runtime()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))

    tasks = parse_int_list(args.tasks)
    train_inits = parse_int_list(args.train_inits)
    eval_inits = parse_int_list(args.eval_inits)
    test_inits = parse_int_list(args.test_inits) if args.test_inits else []

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    student = OpenVLAOFTModelWrapper(
        args.student_dir, is_student=True, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_init_path=args.lora_init, grad_ckpt=True, allow_offload=(not args.no_offload),
    )
    teacher = None
    if args.mode != 'grpo' or args.diag_val_kl:
        teacher = OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False, allow_offload=(not args.no_offload))

    # Optional fixed validation state bank for true 256-bin D_KL(p_S || p_T) tracking (counted ONLY in diag_teacher_chunks!)
    diag_cache = None
    diag_teacher_chunks = 0
    if args.fixed_diag_bank:
        raw_b = np.load(args.fixed_diag_bank, allow_pickle=False)
        inst_b = str(raw_b['instruction'])
        tea_key = 'tea_lp_1p0' if abs(float(args.teacher_temp) - 1.0) < 1e-4 and 'tea_lp_1p0' in raw_b.files else 'tea_lp_1p6'
        st_names = ['early', 'mid', 'late']
        tags = [
            f"{'succ' if int(sc) == 1 else 'fail'}_{st_names[int(sg)]}"
            for sc, sg in zip(raw_b['traj_succs'], raw_b['stage_ids'])
        ]
        diag_cache = {
            inst_b: {
                'imgs': list(raw_b['imgs']),
                'tea_lp_all': raw_b[tea_key].astype(np.float16),
                'strata_tags': tags,
            }
        }
        print(f'[DiagValKL] loaded shared pre-cached bank {args.fixed_diag_bank} ({len(raw_b["imgs"])} states, key={tea_key}, 0 teacher queries)', flush=True)
    elif args.diag_val_kl and teacher is not None:
        student.to_gpu()
        diag_imgs_by_inst: dict[str, list[np.ndarray]] = {}
        for tid in tasks:
            d_trajs = rollout_group(student, tid, init_id=eval_inits[0], group_id=0, group_size=2, temp=args.train_temp, rng=np.random.default_rng(777), rollout_sub_batch=args.rollout_sub_batch)
            for tr in d_trajs:
                step_idxs = np.linspace(0, len(tr.imgs) - 1, min(16, len(tr.imgs))).round().astype(int)
                diag_imgs_by_inst.setdefault(tr.instruction, []).extend([tr.imgs[k] for k in step_idxs])
        student.to_cpu()
        teacher.to_gpu()
        diag_cache = {}
        for inst, imgs in diag_imgs_by_inst.items():
            p_cpu = teacher.encode_prompt_cpu(inst)
            dummy_toks = np.full((len(imgs), NUM_CHUNKS, ACTION_DIM), LO, dtype=np.int64)
            _, _, t_all = teacher.score_chunks_full(imgs, p_cpu, dummy_toks, temp=args.teacher_temp, batch_size=args.teacher_batch_size, return_logprobs_all=True)
            diag_cache[inst] = {'imgs': imgs, 'tea_lp_all': t_all.astype(np.float32)}
            diag_teacher_chunks += len(imgs)
        teacher.to_cpu()
        print(f'[DiagValKL] cached {diag_teacher_chunks} fixed val states (excluded from training budget)', flush=True)

    optimizer = torch.optim.AdamW([p for p in student.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    metrics_path = out_dir / 'metrics.jsonl'
    eval_csv = out_dir / 'eval.csv'
    with eval_csv.open('w', newline='') as f:
        csv.writer(f).writerow([
            'round', 'split', 'cum_env_steps', 'cum_teacher_chunks', 'cum_train_opd_chunks', 'cum_total_chunks',
            'diag_teacher_chunks', 'cum_teacher_gpu_sec', 'cum_e2e_wall_sec', 'temp', 'ok', 'n', 'sr',
            'val_stu_tea_rkl', 'val_stu_tea_fkl', 'val_argmax_match', 'wall_sec',
        ])

    eval_temps = [float(x.strip()) for x in args.eval_temps.split(',') if x.strip()] if args.eval_temps else [float(args.eval_temp)]

    pair_pool = [(t, i) for t in tasks for i in train_inits]
    sched_rng = np.random.default_rng(args.seed + 999)
    schedule = []
    while len(schedule) < args.rounds * args.groups_per_round:
        order = sched_rng.permutation(len(pair_pool))
        schedule.extend([pair_pool[k] for k in order])

    cum_env_steps = cum_teacher_chunks = cum_train_opd_chunks = cum_total_chunks = 0
    cum_teacher_gpu_sec = cum_e2e_wall_sec = cum_router_sec = cum_selector_sec = 0.0
    cum_repop_triggers = cum_repop_donor_copies = cum_repop_rollbacks = 0
    val_sr_hist: dict[float, list[float]] = {t: [] for t in eval_temps}
    grad_bal_state = {'ema': None}
    need_router_cache = args.mode in ('v_srpo', 'v_srpo_nogrpo', 'v_fl_nogrpo', 'oracle_value', 'anti_oracle', 'repop')
    is_repop_family = args.mode in ('repop', 'random_matched', 'clock_rollback')
    router = (
        DualHeadRidgeRouter(
            ridge_alpha=args.router_ridge_alpha,
            eta_h=args.router_eta_h,
            eta_d=args.router_eta_d,
            buffer_max=args.router_buffer_max,
            device=args.router_device,
        )
        if args.mode in ('v_srpo', 'v_srpo_nogrpo', 'v_fl_nogrpo')
        else None
    )
    repop_predictor = None
    repop_schedule_out: dict = {}
    matched_schedule_in: dict = {}
    if args.mode == 'repop':
        from repop_engine import RePopEntropyPredictor
        repop_predictor = RePopEntropyPredictor(
            eta_h=args.repop_eta_h,
            buffer_max=args.repop_buffer_max,
            device=args.router_device,
        )
    elif args.mode == 'random_matched':
        assert args.matched_schedule and Path(args.matched_schedule).exists(), f'random_matched requires valid --matched-schedule JSON: {args.matched_schedule}'
        matched_schedule_in = json.loads(Path(args.matched_schedule).read_text(encoding='utf-8'))
        print(f'[RandomMatched] loaded matched trigger schedule from {args.matched_schedule} ({len(matched_schedule_in)} rounds)', flush=True)

    milestone_rounds = set(parse_int_list(args.save_milestone_rounds)) if args.save_milestone_rounds else set()
    strata_log_path = out_dir / 'eval_diag_strata.jsonl'
    eval_ep_log_path = out_dir / 'eval_episodes.jsonl'

    def log_eval(r: int, split: str, init_list: list[int]):
        dkl = compute_fixed_val_teacher_kl(student, diag_cache, args.train_temp, fixed_batch_size=args.micro_batch_size) if (diag_cache is not None and split == 'val') else {}
        if dkl and 'strata_rkl' in dkl:
            with strata_log_path.open('a') as sf:
                sf.write(json.dumps({'round': r, 'overall_rkl': dkl['val_stu_tea_rkl'], 'argmax_match': dkl['val_argmax_match'], 'stu_ent': dkl['val_stu_ent'], 'strata_rkl': dkl['strata_rkl']}) + '\n')
        evs = {}
        eval_seed = args.seed + 10000
        for et in eval_temps:
            ev = eval_student(student, tasks, init_list, temp=et, batch_size=args.eval_batch_size, seed=eval_seed, fixed_sub_batch=args.micro_batch_size)
            evs[et] = ev
            with eval_csv.open('a', newline='') as f:
                csv.writer(f).writerow([
                    r, split, cum_env_steps, cum_teacher_chunks, cum_train_opd_chunks, cum_total_chunks,
                    diag_teacher_chunks, f'{cum_teacher_gpu_sec:.1f}', f'{cum_e2e_wall_sec:.1f}',
                    et, ev['ok'], ev['n'], f'{ev["sr"]:.4f}',
                    f'{dkl.get("val_stu_tea_rkl", float("nan")):.4f}',
                    f'{dkl.get("val_stu_tea_fkl", float("nan")):.4f}',
                    f'{dkl.get("val_argmax_match", float("nan")):.4f}',
                    f'{ev["wall_sec"]:.1f}',
                ])
            with eval_ep_log_path.open('a') as ef:
                for tid_e, tinfo in ev['per_task'].items():
                    for iid_e, ok_e in tinfo['per_init'].items():
                        ef.write(json.dumps({
                            'task_id': int(tid_e), 'train_seed': int(args.seed), 'round': int(r),
                            'split': split, 'init_id': int(iid_e), 'eval_seed': int(eval_seed),
                            'temperature': float(et), 'method': args.mode,
                            'success': int(ok_e), 'steps': int(tinfo['per_init_steps'][iid_e]),
                        }) + '\n')
            extra_s = f' RKL={dkl["val_stu_tea_rkl"]:.3f} FKL={dkl["val_stu_tea_fkl"]:.3f} am={100*dkl["val_argmax_match"]:.1f}%' if dkl else ''
            print(f'  ==> [R{r:02d} {split.upper()} T={et}] SR={ev["ok"]}/{ev["n"]} ({100*ev["sr"]:.1f}%){extra_s} ({ev["wall_sec"]:.1f}s)', flush=True)
        return evs

    log_eval(0, 'val', eval_inits)

    last_eval_round = 0
    for r in range(1, args.rounds + 1):
        t_r0 = time.monotonic()
        student.to_gpu()
        student.model.eval()
        t_roll0 = time.monotonic()
        round_pairs = schedule[(r - 1) * args.groups_per_round : r * args.groups_per_round]
        trajs = []
        repop_group_metas = []
        if is_repop_family:
            from repop_engine import rollout_group_repop
            rd_matched = matched_schedule_in.get(str(r), {}) if args.mode == 'random_matched' else {}
            rd_sched_save = {}
            for g_idx, (tid, iid) in enumerate(round_pairs):
                g_matched = rd_matched.get(str(g_idx), {}) if rd_matched else None
                g_trajs, g_meta = rollout_group_repop(
                    student, tid, iid, g_idx, args.group_size, args.train_temp, rng,
                    repop_mode=args.mode, round_idx=r, rollout_sub_batch=args.rollout_sub_batch,
                    predictor=repop_predictor, warmup_rounds=args.repop_warmup_rounds,
                    matched_group_events=g_matched,
                    make_envs_fn=make_libero10_envs,
                    obs_to_img_fn=lambda o: obs_to_rgb224(o, jpeg_roundtrip=False),
                    trajectory_cls=Trajectory,
                )
                trajs.extend(g_trajs)
                repop_group_metas.append(g_meta)
                if args.mode == 'repop' and g_meta['schedule_events']:
                    rd_sched_save[str(g_idx)] = {str(k): v for k, v in g_meta['schedule_events'].items()}
            if args.mode == 'repop':
                repop_schedule_out[str(r)] = rd_sched_save
                (out_dir / 'repop_trigger_schedule.json').write_text(
                    json.dumps(repop_schedule_out, indent=2, allow_nan=False) + '\n', encoding='utf-8',
                )
        else:
            for g_idx, (tid, iid) in enumerate(round_pairs):
                trajs.extend(rollout_group(
                    student, tid, iid, g_idx, args.group_size, args.train_temp, rng,
                    rollout_sub_batch=args.rollout_sub_batch, cache_router_data=need_router_cache,
                    max_steps=args.train_max_steps,
                ))
        rollout_sec = time.monotonic() - t_roll0

        if args.mode != 'grpo':
            student.to_cpu()

        samples, bstats = build_training_batch(
            trajs, mode=args.mode, teacher=teacher, teacher_temp=args.teacher_temp,
            lam_opd=args.lam_opd, opd_clip=args.opd_clip, opd_loss=args.opd_loss,
            frame_keep_frac=args.frame_keep_frac, stall_vis_thresh=args.stall_vis_thresh,
            min_chunks_per_fail=args.min_chunks_per_fail, temporal_strategy=args.temporal_strategy,
            fail_grpo_weight=args.fail_grpo_weight, rng=rng, teacher_batch_size=args.teacher_batch_size,
            state_budget_frac=args.state_budget_frac,
            router=router, round_idx=r,
            router_warmup_rounds=args.router_warmup_rounds,
            router_explore_frac=args.router_explore_frac,
            repop_predictor=repop_predictor,
        )
        # Drop heavy per-round cached student distributions/hidden states right after Phase 2
        if need_router_cache:
            for tr in trajs:
                tr.stu_hidden = None
                tr.stu_stats14 = None
                tr.stu_lp_all = None

        ustats = ppo_update_round(
            student, optimizer, samples, train_temp=args.train_temp, opd_loss=args.opd_loss,
            lam_opd=args.lam_opd, ppo_epochs=args.ppo_epochs, opt_steps_per_epoch=args.opt_steps_per_epoch,
            micro_batch_size=args.micro_batch_size, clip_low=args.clip_low, clip_high=args.clip_high,
            kl_stop=args.kl_stop, grad_clip=args.grad_clip, rng=rng, recompute_old_lp=args.recompute_old_lp,
            agg_mode=args.agg_mode,
            grad_balance=args.grad_balance, grad_bal_state=grad_bal_state,
            grad_bal_ema_decay=args.grad_bal_ema_decay,
            grad_bal_min_lam=args.grad_bal_min_lam, grad_bal_max_lam=args.grad_bal_max_lam,
            grad_bal_eps=args.grad_bal_eps,
            round_total_valid_toks=bstats['total_valid_toks'],
        )

        cum_env_steps += bstats['env_steps']
        cum_teacher_chunks += bstats['teacher_query_chunks']
        cum_train_opd_chunks += bstats['train_opd_chunks']
        cum_total_chunks += bstats['total_chunks']
        cum_teacher_gpu_sec += bstats['teacher_gpu_sec']
        cum_router_sec += (bstats['router_predict_sec'] + bstats['router_fit_sec'])
        cum_selector_sec += bstats.get('selector_sec', 0.0)
        round_wall = time.monotonic() - t_r0
        cum_e2e_wall_sec += round_wall

        repop_round_summary = {}
        if is_repop_family and repop_group_metas:
            rd_dc = int(sum(m['n_donor_copies'] for m in repop_group_metas))
            rd_rb = int(sum(m['n_rollbacks'] for m in repop_group_metas))
            rd_tr = rd_dc + rd_rb
            cum_repop_donor_copies += rd_dc
            cum_repop_rollbacks += rd_rb
            cum_repop_triggers += rd_tr
            obs_diffs = [m['post_clone_obs_mean_diff_px'] for m in repop_group_metas if m['post_clone_obs_mean_diff_px'] is not None]
            repop_round_summary = {
                'repop_n_triggers': rd_tr,
                'repop_n_donor_copies': rd_dc,
                'repop_n_rollbacks': rd_rb,
                'cum_repop_triggers': cum_repop_triggers,
                'cum_repop_donor_copies': cum_repop_donor_copies,
                'cum_repop_rollbacks': cum_repop_rollbacks,
                'repop_unique_lineages_mean': float(np.mean([m['unique_lineages'] for m in repop_group_metas])),
                'repop_unique_lineages_per_group': [int(m['unique_lineages']) for m in repop_group_metas],
                'repop_distinct_donors_mean': float(np.mean([m['n_distinct_donors_used'] for m in repop_group_metas])),
                'repop_post_clone_obs_verified': int(sum(m['post_clone_obs_verified'] for m in repop_group_metas)),
                'repop_post_clone_obs_mean_diff_px': float(np.mean(obs_diffs)) if obs_diffs else None,
                'repop_group_events': [m['event_log'] for m in repop_group_metas],
            }

        rec = {
            'round': r, 'mode': args.mode, 'temporal_strategy': args.temporal_strategy, 'opd_loss': args.opd_loss,
            'agg_mode': args.agg_mode, 'grad_balance': args.grad_balance,
            'pairs': round_pairs, 'rollout_sec': rollout_sec, 'round_wall_sec': round_wall,
            'cum_e2e_wall_sec': cum_e2e_wall_sec, 'cum_router_sec': cum_router_sec, 'cum_selector_sec': cum_selector_sec,
            'cum_env_steps': cum_env_steps, 'cum_teacher_chunks': cum_teacher_chunks,
            'cum_train_opd_chunks': cum_train_opd_chunks,
            'cum_total_chunks': cum_total_chunks, 'diag_teacher_chunks': diag_teacher_chunks,
            'cum_teacher_saving_pct': 100.0 * (1.0 - cum_teacher_chunks / max(cum_total_chunks, 1)),
            'cum_train_opd_frac': cum_train_opd_chunks / max(cum_total_chunks, 1),
            'cum_teacher_gpu_sec': cum_teacher_gpu_sec,
            **repop_round_summary,
            **bstats, **ustats,
        }
        with metrics_path.open('a') as f:
            f.write(json.dumps(rec) + '\n')

        st0_s = 'null' if ustats['step0_ratio_max_err'] is None else f'{ustats["step0_ratio_max_err"]:.5f}'
        gn_extra = ''
        if args.opd_loss in ('native_opd', 'exact_rkl', 'exact_js'):
            cos_s = 'null' if ustats['grad_cosine'] is None else f'{ustats["grad_cosine"]:.3f}'
            if args.grad_balance != 'none':
                gn_extra = (
                    f' raw=({ustats["raw_grpo_grad_norm"]:.3f}/{ustats["raw_opd_grad_norm"]:.3f})'
                    f' w=({ustats["weighted_grpo_grad_norm"]:.3f}/{ustats["weighted_opd_grad_norm"]:.3f})'
                    f' lam={ustats["lambda_eff_mean"]:.3f} cos={cos_s}'
                    f' tok_s={100*bstats["succ_token_frac"]:.1f}% tok_g={100*bstats["nonzero_grpo_token_frac"]:.1f}%'
                    f' allS={100*bstats["all_succ_group_frac"]:.0f}% opd_rkl={bstats["opd_reverse_kl_est"]:.3f}'
                )
            else:
                gn_extra = (
                    f' gn_g={ustats["grpo_grad_norm"]:.3f} gn_o={ustats["opd_grad_norm"]:.3f} cos={cos_s}'
                    f' tok_s={100*bstats["succ_token_frac"]:.1f}% tok_g={100*bstats["nonzero_grpo_token_frac"]:.1f}%'
                    f' allS={100*bstats["all_succ_group_frac"]:.0f}% opd_rkl={bstats["opd_reverse_kl_est"]:.3f}'
                )
        rtr_extra = ''
        rd = bstats.get('router_diag') or {}
        rp_pd = bstats.get('repop_predictor_diag') or {}
        grs = bstats.get('grad_rank_stats') or {}
        if is_repop_family and repop_round_summary:
            on_sp = rp_pd.get('online_ht_spearman')
            oof_sp = rp_pd.get('oof_spearman')
            rtr_extra = (
                f' repop[steps={cum_env_steps} trig={repop_round_summary["repop_n_triggers"]}'
                f'(dc={repop_round_summary["repop_n_donor_copies"]},rb={repop_round_summary["repop_n_rollbacks"]})'
                f' lin={repop_round_summary["repop_unique_lineages_mean"]:.2f}'
                f' spH={"null" if on_sp is None else f"{on_sp:.3f}"}'
                f' oof={"null" if oof_sp is None else f"{oof_sp:.3f}"}'
                f' a={rp_pd.get("best_alpha", "-")}'
                f' cal=({rp_pd.get("cal_a", 1.0):.2f},{rp_pd.get("cal_b", 0.0):.2f})'
                f' fit={bstats.get("router_fit_sec", 0.0):.2f}s]'
            )
        elif args.mode in ('v_srpo', 'v_srpo_nogrpo', 'v_fl_nogrpo') and rd:
            sp_v = rd.get('probe_spearman_v')
            sp_h = rd.get('probe_spearman_ht')
            cap = rd.get('probe_topB_capture_pct')
            vr = rd.get('exploit_vs_explore_v_ratio')
            xp_ht = rd.get('exploit_mean_ht')
            g_erf = grs.get('logit_grad_eff_rank_frac')
            rtr_extra = (
                f' rtr[buf={rd.get("buffer_size_after", 0)}'
                f' spV={"null" if sp_v is None else f"{sp_v:.3f}"}'
                f' spH={"null" if sp_h is None else f"{sp_h:.3f}"}'
                f' cap={"null" if cap is None else f"{cap:.1f}%"}'
                f' x/e={"null" if vr is None else f"{vr:.2f}x"}'
                f' xpHT={"null" if xp_ht is None else f"{xp_ht:.2f}"}'
                f' gER={"null" if g_erf is None else f"{100*g_erf:.1f}%"}'
                f' sel={bstats.get("selector_sec", 0.0)*1000:.0f}ms'
                f' t={(bstats["router_predict_sec"]+bstats["router_fit_sec"])*1000:.0f}ms]'
            )
        elif args.mode in ('oracle_value', 'anti_oracle') and rd:
            rtr_extra = (
                f' val[sel={rd.get("selected_mean_v", 0):.3f}/all={rd.get("round_all_mean_v", 0):.3f}'
                f' ({rd.get("selected_vs_all_v_ratio", 0):.2f}x)'
                f' ht={rd.get("selected_mean_ht", 0):.2f}/{rd.get("round_all_mean_ht", 0):.2f}]'
            )
        print(
            f'[R{r:02d}/{args.rounds} {args.mode}/{args.opd_loss}] roll={bstats["n_succ"]}/{bstats["n_trajs"]} '
            f'grp={bstats["n_all_succ_groups"]}/{bstats["n_mixed_groups"]}/{bstats["n_all_fail_groups"]} '
            f'teaQ={bstats["teacher_query_chunks"]}/{bstats["total_chunks"]}({bstats["teacher_saving_pct"]:.1f}%save) '
            f'trnO={bstats["train_opd_chunks"]}/{bstats["total_chunks"]}({100*bstats["train_opd_frac"]:.1f}%) '
            f'st={ustats["opt_steps"]} kl={ustats["approx_kl"]:.4f} stop={int(ustats["kl_stopped"])} '
            f'st0={st0_s} gn={ustats["grad_norm"]:.3f}{gn_extra}{rtr_extra} wall={round_wall:.1f}s',
            flush=True,
        )

        hit_step_budget = (args.target_env_steps > 0) and (cum_env_steps >= args.target_env_steps)
        if (r % args.eval_every == 0) or (r == args.rounds) or hit_step_budget:
            evs = log_eval(r, 'val', eval_inits)
            last_eval_round = r
            for et, ev in evs.items():
                val_sr_hist[et].append(ev['sr'])
            student.model.save_pretrained(out_dir / 'ckpt_latest')
            if router is not None:
                router.save(out_dir / 'router_latest.npz')
            if repop_predictor is not None:
                repop_predictor.save(out_dir / 'repop_predictor_latest.npz')
        if r in milestone_rounds:
            student.model.save_pretrained(out_dir / f'ckpt_r{r:02d}')
            if router is not None:
                router.save(out_dir / f'router_r{r:02d}.npz')
            if repop_predictor is not None:
                repop_predictor.save(out_dir / f'repop_predictor_r{r:02d}.npz')
        if hit_step_budget:
            print(f'[STOP_TARGET_ENV_STEPS] Reached cum_env_steps={cum_env_steps} >= target={args.target_env_steps} at R{r:02d}', flush=True)
            break

    if test_inits:
        log_eval(args.rounds, 'test_final', test_inits)
    summary_parts = []
    for et in eval_temps:
        hist = val_sr_hist[et]
        if hist:
            last3 = float(np.mean(hist[-3:]))
            summary_parts.append(f'T={et}:final={100*hist[-1]:.1f}%/last3={100*last3:.1f}%')
    print(f'DONE mode={args.mode} {" ".join(summary_parts)} cum_tea_save={100*(1-cum_teacher_chunks/max(cum_total_chunks,1)):.1f}%', flush=True)


if __name__ == '__main__':
    main()
