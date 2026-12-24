"""RePop-OPD (Recoverability-Guided Population Resampling Distillation) Engine & Controls.

Implements the fixed Gate-1 Part B / C / D specification:
  - RePopEntropyPredictor:
      Standardized [h_t (4096-d), z_t (14-d)] -> log1p(H_T),
      5-fold cross-init CV inside current replay buffer for alpha selection (fast exact eigendecomp),
      OOF-calibrated linearly back to true H_T scale (re-fit every round, zero lookahead).
  - rollout_group_repop:
      Supports 3 rollout modes sharing exact full-state snapshot mechanics (libero_state_snapshot.py):
        1. 'repop':
           - Rounds 1..2: collect data only, never trigger.
           - Check every 16 steps (ep_step % 16 == 0) strictly inside episode step [128, 320].
           - Recipient: 2 consecutive checks with H_hat > 2.0.
           - Donor: active peer (not self, not recipient) with H_hat < 1.5 and (H_hat_recip - H_hat_donor) > 0.7.
           - Each donor copied at most once per check event.
           - Fallback when no qualified donor: roll back to the group's lowest-H_hat snapshot in step [96, 160];
             at most 2 rollbacks per slot.
           - After clone/rollback: re-render observation from restored simulator, copy ep_step from donor/snapshot,
             re-sample student action on the fresh observation; hard cap actual executed steps per slot at 520.
        2. 'random_matched':
           - Reads RePop's saved per-(round, group_id, chunk_iter) trigger schedule JSON.
           - Matches the exact trigger moments and counts (donor copies + rollbacks),
             but chooses recipient and donor/snapshot uniformly at random.
        3. 'clock_rollback':
           - Ignores Phi completely. Captures each slot's snapshot at ep_step == 128.
           - If not succeeded at ep_step == 256, rolls back to step-128 snapshot (max 2 rollbacks per slot).
      Every actually executed chunk enters Exact 256-bin RKL (No-GRPO) with identical normalization to Full OPD.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from libero_state_snapshot import capture_full_env_state, restore_full_env_state

LN256 = math.log(256.0)
LOG1P_LN256 = math.log1p(LN256)
ACTION_DIM = 7
NUM_CHUNKS = 8
MAX_STEPS = 520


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


class RePopEntropyPredictor:
    """Online standardized [h, s14] -> log1p(H_T) Ridge predictor with cross-init CV alpha & OOF scale calibration."""

    ALPHAS_DEFAULT = (1.0, 10.0, 100.0, 500.0, 2000.0, 5000.0, 15000.0, 50000.0, 200000.0)

    def __init__(
        self,
        eta_h: float = 0.92,
        buffer_max: int = 4096,
        alphas: tuple[float, ...] = ALPHAS_DEFAULT,
        n_cv_folds: int = 5,
        device: str = 'auto',
    ):
        self.eta_h = float(eta_h)
        self.buffer_max = int(buffer_max)
        self.alphas = tuple(float(a) for a in alphas)
        self.n_cv_folds = int(n_cv_folds)
        self.device = str(device)

        self.buf_x: list[np.ndarray] = []       # [N_r, D] float16
        self.buf_ht: list[np.ndarray] = []      # [N_r] float32 (true H_T)
        self.buf_round: list[np.ndarray] = []   # [N_r] int32
        self.buf_init: list[np.ndarray] = []    # [N_r] int32

        self.fitted: bool = False
        self.best_alpha: float = 5000.0
        self.cal_a: float = 1.0
        self.cal_b: float = 0.0
        self.last_oof_spearman: Optional[float] = None
        self.last_oof_mae_raw: Optional[float] = None
        self.last_oof_mae_cal: Optional[float] = None
        self._head = None  # (mu_x, sd_x, w_vec, y_mu)

    @property
    def buffer_size(self) -> int:
        return int(sum(len(a) for a in self.buf_ht))

    @staticmethod
    def build_features(stu_hidden: np.ndarray, stu_stats14: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [np.asarray(stu_hidden, dtype=np.float32), np.asarray(stu_stats14, dtype=np.float32)],
            axis=1,
        )

    @staticmethod
    def _make_group_folds(groups: np.ndarray, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
        uniq = sorted(set(int(g) for g in groups.tolist()))
        k = min(int(n_folds), len(uniq))
        if k < 2:
            # Fallback to contiguous block split only if <2 unique inits exist (e.g. tiny smoke test)
            n = len(groups)
            k = min(int(n_folds), max(2, n // 4))
            idx = np.arange(n)
            blocks = np.array_split(idx, k)
            splits = []
            for b_i in range(k):
                te = blocks[b_i]
                tr = np.concatenate([blocks[j] for j in range(k) if j != b_i])
                if len(tr) > 0 and len(te) > 0:
                    splits.append((tr, te))
            return splits
        # Balanced round-robin group assignment sorted by descending group size (exact GroupKFold logic)
        counts = sorted(((int((groups == g).sum()), g) for g in uniq), reverse=True)
        fold_groups: list[list[int]] = [[] for _ in range(k)]
        fold_sizes = [0] * k
        for cnt, g in counts:
            bi = int(np.argmin(fold_sizes))
            fold_groups[bi].append(g)
            fold_sizes[bi] += cnt
        splits = []
        for fg in fold_groups:
            te_mask = np.isin(groups, fg)
            tr = np.flatnonzero(~te_mask)
            te = np.flatnonzero(te_mask)
            if len(tr) > 0 and len(te) > 0:
                splits.append((tr, te))
        return splits

    @staticmethod
    def _cv_eval_alphas_dual(
        X: np.ndarray,
        y_log: np.ndarray,
        weights: np.ndarray,
        splits: list[tuple[np.ndarray, np.ndarray]],
        alphas: tuple[float, ...],
        device: str = 'auto',
    ) -> tuple[float, np.ndarray]:
        """Exact dual weighted Ridge CV over all alphas using ONE symmetric eigendecomposition per fold."""
        N = X.shape[0]
        n_a = len(alphas)
        oof_preds = np.zeros((n_a, N), dtype=np.float64)
        covered = np.zeros(N, dtype=bool)

        use_cuda = False
        if device in ('auto', 'cuda'):
            try:
                import torch
                use_cuda = torch.cuda.is_available()
            except Exception:
                use_cuda = False

        if use_cuda:
            import torch
            with torch.no_grad():
                X_all = torch.as_tensor(np.asarray(X, dtype=np.float64), dtype=torch.float64, device='cuda')
                y_all = torch.as_tensor(np.asarray(y_log, dtype=np.float64), dtype=torch.float64, device='cuda')
                w_all = torch.as_tensor(np.asarray(weights, dtype=np.float64), dtype=torch.float64, device='cuda')
                for tr, te in splits:
                    tr_t = torch.as_tensor(tr, dtype=torch.long, device='cuda')
                    te_t = torch.as_tensor(te, dtype=torch.long, device='cuda')
                    Xtr = X_all[tr_t]
                    Xte = X_all[te_t]
                    ytr = y_all[tr_t]
                    wtr = w_all[tr_t]
                    wn = wtr / torch.clamp(wtr.sum(), min=1e-12)
                    mu = (wn[:, None] * Xtr).sum(dim=0)
                    xc = Xtr - mu[None, :]
                    sd = torch.clamp(torch.sqrt(torch.clamp((wn[:, None] * (xc * xc)).sum(dim=0), min=0.0)), min=1e-5)
                    Ztr = xc / sd[None, :]
                    Zte = (Xte - mu[None, :]) / sd[None, :]
                    ymu = (wn * ytr).sum()
                    sw = torch.sqrt(torch.clamp(wtr, min=1e-12))
                    Zw = Ztr * sw[:, None]
                    yw = (ytr - ymu) * sw
                    K = Zw @ Zw.T
                    evals, evecs = torch.linalg.eigh(K)
                    evals = torch.clamp(evals, min=0.0)
                    q_yw = evecs.T @ yw
                    K_te = Zte @ Zw.T
                    for ai, a in enumerate(alphas):
                        dual = evecs @ (q_yw / (evals + float(a)))
                        pred = K_te @ dual + ymu
                        oof_preds[ai, te] = pred.cpu().numpy()
                    covered[te] = True
                    del Xtr, Xte, ytr, wtr, wn, mu, xc, sd, Ztr, Zte, sw, Zw, yw, K, evals, evecs, q_yw, K_te
                del X_all, y_all, w_all
                torch.cuda.synchronize()
        else:
            X64 = np.asarray(X, dtype=np.float64)
            y64 = np.asarray(y_log, dtype=np.float64)
            w64 = np.asarray(weights, dtype=np.float64)
            for tr, te in splits:
                Xtr, Xte = X64[tr], X64[te]
                ytr, wtr = y64[tr], w64[tr]
                wn = wtr / max(float(wtr.sum()), 1e-12)
                mu = (wn[:, None] * Xtr).sum(axis=0)
                xc = Xtr - mu[None, :]
                sd = np.maximum(np.sqrt(np.maximum((wn[:, None] * (xc * xc)).sum(axis=0), 0.0)), 1e-5)
                Ztr = xc / sd[None, :]
                Zte = (Xte - mu[None, :]) / sd[None, :]
                ymu = float((wn * ytr).sum())
                sw = np.sqrt(np.maximum(wtr, 1e-12))
                Zw = Ztr * sw[:, None]
                yw = (ytr - ymu) * sw
                K = Zw @ Zw.T
                evals, evecs = np.linalg.eigh(K)
                evals = np.maximum(evals, 0.0)
                q_yw = evecs.T @ yw
                K_te = Zte @ Zw.T
                for ai, a in enumerate(alphas):
                    dual = evecs @ (q_yw / (evals + float(a)))
                    oof_preds[ai, te] = K_te @ dual + ymu
                covered[te] = True

        # Pick alpha minimizing weighted OOF MSE on covered samples
        w_cov = weights[covered]
        y_cov = y_log[covered]
        best_ai = 0
        best_mse = float('inf')
        for ai in range(n_a):
            err = oof_preds[ai, covered] - y_cov
            mse = float((w_cov * err * err).sum() / max(float(w_cov.sum()), 1e-12))
            if mse < best_mse:
                best_mse = mse
                best_ai = ai
        return float(alphas[best_ai]), oof_preds[best_ai]

    @staticmethod
    def _fit_full_weighted_ridge(
        X: np.ndarray,
        y_log: np.ndarray,
        weights: np.ndarray,
        alpha: float,
        device: str = 'auto',
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        use_cuda = False
        if device in ('auto', 'cuda'):
            try:
                import torch
                use_cuda = torch.cuda.is_available()
            except Exception:
                use_cuda = False

        if use_cuda:
            import torch
            with torch.no_grad():
                X64 = torch.as_tensor(np.asarray(X, dtype=np.float64), dtype=torch.float64, device='cuda')
                y64 = torch.as_tensor(np.asarray(y_log, dtype=np.float64), dtype=torch.float64, device='cuda')
                w = torch.as_tensor(np.asarray(weights, dtype=np.float64), dtype=torch.float64, device='cuda')
                wn = w / torch.clamp(w.sum(), min=1e-12)
                mu = (wn[:, None] * X64).sum(dim=0)
                xc = X64 - mu[None, :]
                sd = torch.clamp(torch.sqrt(torch.clamp((wn[:, None] * (xc * xc)).sum(dim=0), min=0.0)), min=1e-5)
                Z = xc / sd[None, :]
                ymu = float((wn * y64).sum().item())
                sw = torch.sqrt(torch.clamp(w, min=1e-12))
                Zw = Z * sw[:, None]
                yw = (y64 - ymu) * sw
                N, D = Z.shape
                if N <= D:
                    K = Zw @ Zw.T
                    K.diagonal().add_(float(alpha))
                    dual = torch.linalg.solve(K, yw)
                    w_vec = Zw.T @ dual
                    del K, dual
                else:
                    A = Zw.T @ Zw
                    A.diagonal().add_(float(alpha))
                    w_vec = torch.linalg.solve(A, Zw.T @ yw)
                    del A
                out = (mu.float().cpu().numpy(), sd.float().cpu().numpy(), w_vec.float().cpu().numpy(), ymu)
                del X64, y64, w, wn, mu, xc, sd, Z, sw, Zw, yw, w_vec
                torch.cuda.synchronize()
                return out

        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y_log, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        wn = w / max(float(w.sum()), 1e-12)
        mu = (wn[:, None] * X64).sum(axis=0)
        xc = X64 - mu[None, :]
        sd = np.maximum(np.sqrt(np.maximum((wn[:, None] * (xc * xc)).sum(axis=0), 0.0)), 1e-5)
        Z = xc / sd[None, :]
        ymu = float((wn * y64).sum())
        sw = np.sqrt(np.maximum(w, 1e-12))
        Zw = Z * sw[:, None]
        yw = (y64 - ymu) * sw
        N, D = Z.shape
        if N <= D:
            K = Zw @ Zw.T
            K[np.diag_indices(N)] += float(alpha)
            dual = np.linalg.solve(K, yw)
            w_vec = Zw.T @ dual
        else:
            A = Zw.T @ Zw
            A[np.diag_indices(D)] += float(alpha)
            w_vec = np.linalg.solve(A, Zw.T @ yw)
        return mu.astype(np.float32), sd.astype(np.float32), w_vec.astype(np.float32), ymu

    @staticmethod
    def _fit_oof_linear_calibration(oof_raw_ht: np.ndarray, true_ht: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
        """Weighted 1D linear calibration true_ht ~ a * oof_raw_ht + b (monotone, a clamped to [0.5, 3.0])."""
        x = np.asarray(oof_raw_ht, dtype=np.float64)
        y = np.asarray(true_ht, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        wn = w / max(float(w.sum()), 1e-12)
        mx = float((wn * x).sum())
        my = float((wn * y).sum())
        vx = float((wn * (x - mx) ** 2).sum())
        if vx < 1e-8:
            return 1.0, float(my - mx)
        cov = float((wn * (x - mx) * (y - my)).sum())
        a = float(np.clip(cov / vx, 0.5, 3.0))
        b = float(my - a * mx)
        return a, b

    def add_and_fit(
        self,
        X_new: np.ndarray,
        ht_new: np.ndarray,
        init_ids_new: np.ndarray,
        round_idx: int,
    ) -> dict:
        t0 = time.monotonic()
        if len(ht_new) > 0:
            self.buf_x.append(np.asarray(X_new, dtype=np.float16))
            self.buf_ht.append(np.asarray(ht_new, dtype=np.float32))
            self.buf_round.append(np.full(len(ht_new), int(round_idx), dtype=np.int32))
            self.buf_init.append(np.asarray(init_ids_new, dtype=np.int32))

        X_all = np.concatenate(self.buf_x, axis=0)
        ht_all = np.concatenate(self.buf_ht, axis=0)
        rd_all = np.concatenate(self.buf_round, axis=0)
        ini_all = np.concatenate(self.buf_init, axis=0)
        if len(ht_all) > self.buffer_max:
            X_all = X_all[-self.buffer_max:]
            ht_all = ht_all[-self.buffer_max:]
            rd_all = rd_all[-self.buffer_max:]
            ini_all = ini_all[-self.buffer_max:]
        self.buf_x = [X_all]
        self.buf_ht = [ht_all]
        self.buf_round = [rd_all]
        self.buf_init = [ini_all]

        if len(ht_all) >= 16:
            age = np.maximum(int(round_idx) - rd_all, 0).astype(np.float64)
            w = np.power(self.eta_h, age)
            X_f32 = X_all.astype(np.float32)
            y_log = np.log1p(np.clip(ht_all.astype(np.float64), 0.0, LN256))

            splits = self._make_group_folds(ini_all, self.n_cv_folds)
            best_alpha, oof_log = self._cv_eval_alphas_dual(X_f32, y_log, w, splits, self.alphas, device=self.device)
            oof_raw_ht = np.expm1(np.clip(oof_log, 0.0, LOG1P_LN256))
            cal_a, cal_b = self._fit_oof_linear_calibration(oof_raw_ht, ht_all, w)
            oof_cal_ht = np.clip(cal_a * oof_raw_ht + cal_b, 0.0, LN256)

            self.best_alpha = best_alpha
            self.cal_a = cal_a
            self.cal_b = cal_b
            self.last_oof_spearman = _spearman_np(oof_cal_ht, ht_all)
            self.last_oof_mae_raw = float(np.abs(oof_raw_ht - ht_all).mean())
            self.last_oof_mae_cal = float(np.abs(oof_cal_ht - ht_all).mean())
            self._head = self._fit_full_weighted_ridge(X_f32, y_log, w, best_alpha, device=self.device)
            self.fitted = True

        return {
            'buffer_size': self.buffer_size,
            'best_alpha': self.best_alpha,
            'cal_a': self.cal_a,
            'cal_b': self.cal_b,
            'oof_spearman': self.last_oof_spearman,
            'oof_mae_raw': self.last_oof_mae_raw,
            'oof_mae_cal': self.last_oof_mae_cal,
            'fit_sec': time.monotonic() - t0,
        }

    def predict_ht(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted and self._head is not None
        mu_x, sd_x, w_vec, y_mu = self._head
        Z = (np.asarray(X, dtype=np.float32) - mu_x[None, :]) / sd_x[None, :]
        pred_log = (Z @ w_vec).astype(np.float64) + float(y_mu)
        raw_ht = np.expm1(np.clip(pred_log, 0.0, LOG1P_LN256))
        return np.clip(self.cal_a * raw_ht + self.cal_b, 0.0, LN256)

    def save(self, path: Path) -> None:
        if not self.fitted or self._head is None:
            return
        np.savez(
            path,
            mu_x=self._head[0], sd_x=self._head[1], w_vec=self._head[2],
            y_mu=np.array(self._head[3], dtype=np.float64),
            best_alpha=np.array(self.best_alpha, dtype=np.float64),
            cal_a=np.array(self.cal_a, dtype=np.float64),
            cal_b=np.array(self.cal_b, dtype=np.float64),
            buffer_size=np.array(self.buffer_size, dtype=np.int64),
        )


def rollout_group_repop(
    student,
    task_id: int,
    init_id: int,
    group_id: int,
    group_size: int,
    temp: float,
    rng: np.random.Generator,
    repop_mode: str,  # 'repop' | 'random_matched' | 'clock_rollback'
    round_idx: int,
    rollout_sub_batch: int = 4,
    predictor: Optional[RePopEntropyPredictor] = None,
    warmup_rounds: int = 2,
    matched_group_events: Optional[dict[int, dict]] = None,
    make_envs_fn: Optional[Callable] = None,
    obs_to_img_fn: Optional[Callable] = None,
    capture_state_fn: Optional[Callable] = None,
    restore_state_fn: Optional[Callable] = None,
    trajectory_cls=None,
) -> tuple[list, dict]:
    """Executes one parallel group rollout (G=4) under 'repop', 'random_matched', or 'clock_rollback'.

    Returns (list[Trajectory], group_repop_meta).
    Dependency-injected env/snapshot hooks allow 100% deterministic CPU unit testing!
    """
    assert repop_mode in ('repop', 'random_matched', 'clock_rollback')
    if capture_state_fn is None:
        capture_state_fn = capture_full_env_state
    if restore_state_fn is None:
        def restore_state_fn(env, snap):
            obs, _ = restore_full_env_state(env, snap)
            return obs

    instruction, envs, obs_list = make_envs_fn(task_id, [init_id] * group_size)
    prompt_ids_cpu = student.encode_prompt_cpu(instruction)

    imgs_acc = [[] for _ in range(group_size)]
    toks_acc = [[] for _ in range(group_size)]
    lps_acc = [[] for _ in range(group_size)]
    vm_acc = [[] for _ in range(group_size)]
    ents_acc = [[] for _ in range(group_size)]
    vdiff_acc = [[] for _ in range(group_size)]
    adisp_acc = [[] for _ in range(group_size)]
    hid_acc = [[] for _ in range(group_size)]
    st14_acc = [[] for _ in range(group_size)]
    lpall_acc = [[] for _ in range(group_size)]
    pred_ht_acc = [[] for _ in range(group_size)]
    ep_step_acc = [[] for _ in range(group_size)]

    prev_img = [None] * group_size
    done = [False] * group_size
    succ = [False] * group_size
    slot_exec_steps = [0] * group_size   # actual executed env steps (hard cap MAX_STEPS=520)
    ep_step = [0] * group_size           # simulator episode step (copied on clone/rollback)
    consec_bad = [0] * group_size
    rollback_count = [0] * group_size
    lineage_id = list(range(group_size))

    # Snapshot state
    best_group_snap: Optional[dict] = None          # For 'repop': lowest-H_hat in [96, 160]
    random_snap_pool: list[dict] = []               # For 'random_matched': all snapshots in [96, 160]
    clock_snap_128: list[Optional[dict]] = [None] * group_size  # For 'clock_rollback': per-slot step 128

    # Event telemetry & trigger schedule (keyed by chunk_iter for exact Random-matched replay!)
    n_donor_copies = 0
    n_rollbacks = 0
    donor_origins_used: set[int] = set()
    schedule_events: dict[int, dict] = {}
    event_log: list[dict] = []
    post_clone_obs_verified = 0
    post_clone_obs_diffs: list[float] = []

    repop_active = (
        repop_mode == 'repop'
        and round_idx > int(warmup_rounds)
        and predictor is not None
        and predictor.fitted
    )
    need_router_cache = (repop_mode == 'repop')

    chunk_iter = 0
    try:
        while any(not d for d in done):
            active = [i for i, d in enumerate(done) if not d]
            batch_imgs = [obs_to_img_fn(obs_list[i]) for i in active]

            if need_router_cache:
                env_acts, toks, lps, ents, h_np, s14_np, lpall_np = student.sample_chunk_batch(
                    batch_imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=rollout_sub_batch, return_router_data=True,
                )
            else:
                env_acts, toks, lps, ents = student.sample_chunk_batch(
                    batch_imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=rollout_sub_batch,
                )
                h_np = s14_np = lpall_np = None

            # Predict H_hat for active slots (zero extra model forward!)
            ht_hat_by_slot: dict[int, float] = {}
            if repop_active:
                X_act = RePopEntropyPredictor.build_features(h_np, s14_np)
                preds = predictor.predict_ht(X_act)
                for bi, i in enumerate(active):
                    ht_hat_by_slot[i] = float(preds[bi])

            # 1. Capture rollback snapshots BEFORE checking triggers
            if repop_active:
                for i in active:
                    if 96 <= ep_step[i] <= 160:
                        ht_i = ht_hat_by_slot[i]
                        if (best_group_snap is None) or (ht_i < best_group_snap['ht_hat']):
                            best_group_snap = {
                                'state': capture_state_fn(envs[i]),
                                'ep_step': int(ep_step[i]),
                                'ht_hat': float(ht_i),
                                'lineage_id': int(lineage_id[i]),
                                'src_slot': int(i),
                            }
            elif repop_mode == 'random_matched':
                for i in active:
                    if 96 <= ep_step[i] <= 160 and (ep_step[i] % 16 == 0):
                        random_snap_pool.append({
                            'state': capture_state_fn(envs[i]),
                            'ep_step': int(ep_step[i]),
                            'lineage_id': int(lineage_id[i]),
                            'src_slot': int(i),
                        })
            elif repop_mode == 'clock_rollback':
                for i in active:
                    if ep_step[i] == 128 and clock_snap_128[i] is None:
                        clock_snap_128[i] = {
                            'state': capture_state_fn(envs[i]),
                            'ep_step': 128,
                            'lineage_id': int(lineage_id[i]),
                            'src_slot': int(i),
                        }

            # 2. Check replacement / rollback triggers BEFORE stepping this chunk
            replaced_slots: list[int] = []
            ev_dc = 0
            ev_rb = 0

            if repop_active:
                # Update consec_bad for active slots at 16-step boundaries inside [128, 320]
                recipients = []
                for i in active:
                    if 128 <= ep_step[i] <= 320 and (ep_step[i] % 16 == 0):
                        if ht_hat_by_slot[i] > 2.0:
                            consec_bad[i] += 1
                        else:
                            consec_bad[i] = 0
                        if consec_bad[i] >= 2:
                            recipients.append(i)

                if recipients:
                    recip_set = set(recipients)
                    # Sort recipients worst-first (highest H_hat)
                    recipients.sort(key=lambda idx: ht_hat_by_slot[idx], reverse=True)
                    used_donors: set[int] = set()
                    # Capture donor states BEFORE mutating any env in this check event!
                    donor_snaps: dict[int, dict] = {}
                    plan: list[tuple[str, int, Optional[int]]] = []  # ('donor'|'rollback', recip, donor_or_None)

                    for r_slot in recipients:
                        # Eligible donors: active, not recipient, not used, H_hat < 1.5, margin > 0.7
                        cand_donors = [
                            j for j in active
                            if (j != r_slot)
                            and (j not in recip_set)
                            and (j not in used_donors)
                            and (ht_hat_by_slot[j] < 1.5)
                            and ((ht_hat_by_slot[r_slot] - ht_hat_by_slot[j]) > 0.7)
                        ]
                        if cand_donors:
                            cand_donors.sort(key=lambda j: ht_hat_by_slot[j])
                            d_slot = cand_donors[0]
                            used_donors.add(d_slot)
                            if d_slot not in donor_snaps:
                                donor_snaps[d_slot] = {
                                    'state': capture_state_fn(envs[d_slot]),
                                    'ep_step': int(ep_step[d_slot]),
                                    'lineage_id': int(lineage_id[d_slot]),
                                    'ht_hat': float(ht_hat_by_slot[d_slot]),
                                }
                            plan.append(('donor', r_slot, d_slot))
                        elif (rollback_count[r_slot] < 2) and (best_group_snap is not None):
                            plan.append(('rollback', r_slot, None))

                    for kind, r_slot, d_slot in plan:
                        pre_img = obs_to_img_fn(obs_list[r_slot])
                        pre_ep = int(ep_step[r_slot])
                        if kind == 'donor':
                            ds = donor_snaps[d_slot]
                            obs_list[r_slot] = restore_state_fn(envs[r_slot], ds['state'])
                            ep_step[r_slot] = int(ds['ep_step'])
                            lineage_id[r_slot] = int(ds['lineage_id'])
                            consec_bad[r_slot] = 0
                            n_donor_copies += 1
                            ev_dc += 1
                            donor_origins_used.add(int(d_slot))
                            event_log.append({
                                'chunk_iter': chunk_iter, 'kind': 'donor_copy',
                                'recipient': r_slot, 'donor': d_slot,
                                'pre_ep_step': pre_ep, 'post_ep_step': ep_step[r_slot],
                                'slot_exec_steps': slot_exec_steps[r_slot],
                                'ht_recip': round(ht_hat_by_slot[r_slot], 4),
                                'ht_donor': round(ds['ht_hat'], 4),
                            })
                        else:
                            obs_list[r_slot] = restore_state_fn(envs[r_slot], best_group_snap['state'])
                            ep_step[r_slot] = int(best_group_snap['ep_step'])
                            lineage_id[r_slot] = int(best_group_snap['lineage_id'])
                            rollback_count[r_slot] += 1
                            consec_bad[r_slot] = 0
                            n_rollbacks += 1
                            ev_rb += 1
                            event_log.append({
                                'chunk_iter': chunk_iter, 'kind': 'rollback',
                                'recipient': r_slot, 'src_slot': best_group_snap['src_slot'],
                                'pre_ep_step': pre_ep, 'post_ep_step': ep_step[r_slot],
                                'slot_exec_steps': slot_exec_steps[r_slot],
                                'ht_recip': round(ht_hat_by_slot[r_slot], 4),
                                'ht_snap': round(best_group_snap['ht_hat'], 4),
                                'rollback_num': rollback_count[r_slot],
                            })
                        post_img = obs_to_img_fn(obs_list[r_slot])
                        post_clone_obs_verified += 1
                        post_clone_obs_diffs.append(float(np.abs(post_img.astype(np.float32) - pre_img.astype(np.float32)).mean()))
                        replaced_slots.append(r_slot)

                if ev_dc > 0 or ev_rb > 0:
                    schedule_events[int(chunk_iter)] = {'n_donor_copies': int(ev_dc), 'n_rollbacks': int(ev_rb)}

            elif repop_mode == 'random_matched' and matched_group_events is not None:
                ev_spec = matched_group_events.get(int(chunk_iter)) or matched_group_events.get(str(chunk_iter))
                if ev_spec is not None and len(active) > 0:
                    req_dc = int(ev_spec.get('n_donor_copies', 0))
                    req_rb = int(ev_spec.get('n_rollbacks', 0))
                    # Snapshot all active envs upfront before any mutation
                    avail_recips = list(active)
                    rng.shuffle(avail_recips)
                    chosen_recips_dc = []
                    chosen_donors = []
                    used_donors_rm: set[int] = set()

                    if req_dc > 0 and len(active) >= 2:
                        # Pick up to min(req_dc, len(active)//2) disjoint (recipient, donor) pairs uniformly at random
                        n_pairs = min(req_dc, len(active) // 2)
                        perm_act = list(active)
                        rng.shuffle(perm_act)
                        chosen_recips_dc = perm_act[:n_pairs]
                        chosen_donors = perm_act[n_pairs:2 * n_pairs]
                        used_donors_rm.update(chosen_donors)
                        # If req_dc exceeded len(active)//2, convert remainder to rollback fallback
                        req_rb += (req_dc - n_pairs)
                    elif req_dc > 0:
                        req_rb += req_dc

                    donor_snaps_rm = {
                        d: {
                            'state': capture_state_fn(envs[d]),
                            'ep_step': int(ep_step[d]),
                            'lineage_id': int(lineage_id[d]),
                        }
                        for d in chosen_donors
                    }

                    for r_slot, d_slot in zip(chosen_recips_dc, chosen_donors):
                        pre_img = obs_to_img_fn(obs_list[r_slot])
                        pre_ep = int(ep_step[r_slot])
                        ds = donor_snaps_rm[d_slot]
                        obs_list[r_slot] = restore_state_fn(envs[r_slot], ds['state'])
                        ep_step[r_slot] = int(ds['ep_step'])
                        lineage_id[r_slot] = int(ds['lineage_id'])
                        n_donor_copies += 1
                        ev_dc += 1
                        donor_origins_used.add(int(d_slot))
                        post_img = obs_to_img_fn(obs_list[r_slot])
                        post_clone_obs_verified += 1
                        post_clone_obs_diffs.append(float(np.abs(post_img.astype(np.float32) - pre_img.astype(np.float32)).mean()))
                        replaced_slots.append(r_slot)
                        event_log.append({
                            'chunk_iter': chunk_iter, 'kind': 'random_donor_copy',
                            'recipient': r_slot, 'donor': d_slot,
                            'pre_ep_step': pre_ep, 'post_ep_step': ep_step[r_slot],
                            'slot_exec_steps': slot_exec_steps[r_slot],
                        })

                    if req_rb > 0 and random_snap_pool:
                        rem_rb_cands = [i for i in active if (i not in replaced_slots) and (rollback_count[i] < 2)]
                        if not rem_rb_cands:
                            rem_rb_cands = [i for i in active if i not in replaced_slots]
                        rng.shuffle(rem_rb_cands)
                        for r_slot in rem_rb_cands[:req_rb]:
                            pre_img = obs_to_img_fn(obs_list[r_slot])
                            pre_ep = int(ep_step[r_slot])
                            sn = random_snap_pool[int(rng.integers(0, len(random_snap_pool)))]
                            obs_list[r_slot] = restore_state_fn(envs[r_slot], sn['state'])
                            ep_step[r_slot] = int(sn['ep_step'])
                            lineage_id[r_slot] = int(sn['lineage_id'])
                            rollback_count[r_slot] += 1
                            n_rollbacks += 1
                            ev_rb += 1
                            post_img = obs_to_img_fn(obs_list[r_slot])
                            post_clone_obs_verified += 1
                            post_clone_obs_diffs.append(float(np.abs(post_img.astype(np.float32) - pre_img.astype(np.float32)).mean()))
                            replaced_slots.append(r_slot)
                            event_log.append({
                                'chunk_iter': chunk_iter, 'kind': 'random_rollback',
                                'recipient': r_slot, 'src_slot': sn['src_slot'],
                                'pre_ep_step': pre_ep, 'post_ep_step': ep_step[r_slot],
                                'slot_exec_steps': slot_exec_steps[r_slot],
                                'rollback_num': rollback_count[r_slot],
                            })

            elif repop_mode == 'clock_rollback':
                for i in active:
                    if ep_step[i] == 256 and rollback_count[i] < 2 and clock_snap_128[i] is not None:
                        pre_img = obs_to_img_fn(obs_list[i])
                        sn = clock_snap_128[i]
                        obs_list[i] = restore_state_fn(envs[i], sn['state'])
                        ep_step[i] = 128
                        rollback_count[i] += 1
                        n_rollbacks += 1
                        ev_rb += 1
                        post_img = obs_to_img_fn(obs_list[i])
                        post_clone_obs_verified += 1
                        post_clone_obs_diffs.append(float(np.abs(post_img.astype(np.float32) - pre_img.astype(np.float32)).mean()))
                        replaced_slots.append(i)
                        event_log.append({
                            'chunk_iter': chunk_iter, 'kind': 'clock_rollback',
                            'recipient': i, 'pre_ep_step': 256, 'post_ep_step': 128,
                            'slot_exec_steps': slot_exec_steps[i],
                            'rollback_num': rollback_count[i],
                        })

            # 3. Re-sample student actions on freshly rendered observations for ALL replaced slots!
            if replaced_slots:
                rep_imgs = [obs_to_img_fn(obs_list[i]) for i in replaced_slots]
                if need_router_cache:
                    r_acts, r_toks, r_lps, r_ents, r_h, r_s14, r_lpall = student.sample_chunk_batch(
                        rep_imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=rollout_sub_batch, return_router_data=True,
                    )
                    if repop_active:
                        X_rep = RePopEntropyPredictor.build_features(r_h, r_s14)
                        rep_preds = predictor.predict_ht(X_rep)
                else:
                    r_acts, r_toks, r_lps, r_ents = student.sample_chunk_batch(
                        rep_imgs, prompt_ids_cpu, temp=temp, rng=rng, sub_batch=rollout_sub_batch,
                    )
                    r_h = r_s14 = r_lpall = None

                slot_to_bi = {slot_i: bi for bi, slot_i in enumerate(active)}
                for ri, slot_i in enumerate(replaced_slots):
                    bi = slot_to_bi[slot_i]
                    batch_imgs[bi] = rep_imgs[ri]
                    env_acts[bi] = r_acts[ri]
                    toks[bi] = r_toks[ri]
                    lps[bi] = r_lps[ri]
                    ents[bi] = r_ents[ri]
                    if need_router_cache:
                        h_np[bi] = r_h[ri]
                        s14_np[bi] = r_s14[ri]
                        lpall_np[bi] = r_lpall[ri]
                        if repop_active:
                            ht_hat_by_slot[slot_i] = float(rep_preds[ri])

            # 4. Execute the chunk in each active simulator (strictly capping slot_exec_steps <= MAX_STEPS)
            for bi, i in enumerate(active):
                cur_img = batch_imgs[bi]
                cur_ep_before = int(ep_step[i])
                vd = 255.0 if prev_img[i] is None else float(np.abs(cur_img.astype(np.float32) - prev_img[i].astype(np.float32)).mean())
                prev_img[i] = cur_img
                act_seq = env_acts[bi]
                disp = float(np.linalg.norm(act_seq[:, :3], axis=-1).mean())

                executed_k = 0
                for k in range(NUM_CHUNKS):
                    if done[i] or slot_exec_steps[i] >= MAX_STEPS or ep_step[i] >= MAX_STEPS:
                        done[i] = True
                        break
                    obs_list[i], _, env_done, _ = envs[i].step(act_seq[k].tolist())
                    slot_exec_steps[i] += 1
                    ep_step[i] += 1
                    executed_k += 1
                    if envs[i].check_success():
                        succ[i] = True
                        done[i] = True
                        break
                    elif env_done or slot_exec_steps[i] >= MAX_STEPS or ep_step[i] >= MAX_STEPS:
                        done[i] = True
                        break
                if slot_exec_steps[i] >= MAX_STEPS or ep_step[i] >= MAX_STEPS:
                    done[i] = True

                if executed_k > 0:
                    vm = np.zeros((NUM_CHUNKS, ACTION_DIM), dtype=bool)
                    vm[:executed_k, :] = True
                    imgs_acc[i].append(cur_img)
                    toks_acc[i].append(toks[bi])
                    lps_acc[i].append(lps[bi])
                    vm_acc[i].append(vm)
                    ents_acc[i].append(float(ents[bi]))
                    vdiff_acc[i].append(vd)
                    adisp_acc[i].append(disp)
                    ep_step_acc[i].append(cur_ep_before)
                    if need_router_cache:
                        hid_acc[i].append(h_np[bi])
                        st14_acc[i].append(s14_np[bi])
                        lpall_acc[i].append(lpall_np[bi])
                        pred_ht_acc[i].append(ht_hat_by_slot.get(i, float('nan')))

            chunk_iter += 1
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass

    trajs = []
    for i in range(group_size):
        tr = trajectory_cls(
            task_id=task_id, init_id=init_id, group_id=group_id, instruction=instruction,
            imgs=imgs_acc[i],
            token_ids=np.stack(toks_acc[i], axis=0),
            old_log_probs=np.stack(lps_acc[i], axis=0),
            valid_mask=np.stack(vm_acc[i], axis=0),
            student_ent=np.asarray(ents_acc[i], dtype=np.float32),
            vis_diff=np.asarray(vdiff_acc[i], dtype=np.float32),
            act_disp=np.asarray(adisp_acc[i], dtype=np.float32),
            reward=1.0 if succ[i] else 0.0,
            env_steps=int(slot_exec_steps[i]),
            stu_hidden=np.stack(hid_acc[i], axis=0) if need_router_cache else None,
            stu_stats14=np.stack(st14_acc[i], axis=0) if need_router_cache else None,
            stu_lp_all=np.stack(lpall_acc[i], axis=0) if need_router_cache else None,
        )
        # Attach optional RePop read-only metadata dynamically
        tr.repop_pred_ht = np.asarray(pred_ht_acc[i], dtype=np.float32) if need_router_cache else None
        tr.repop_ep_steps = np.asarray(ep_step_acc[i], dtype=np.int32)
        tr.repop_lineage = int(lineage_id[i])
        tr.repop_rollbacks = int(rollback_count[i])
        trajs.append(tr)

    meta = {
        'group_id': int(group_id),
        'init_id': int(init_id),
        'n_donor_copies': int(n_donor_copies),
        'n_rollbacks': int(n_rollbacks),
        'n_triggers': int(n_donor_copies + n_rollbacks),
        'unique_lineages': int(len(set(lineage_id))),
        'lineage_ids': list(lineage_id),
        'n_distinct_donors_used': int(len(donor_origins_used)),
        'slot_exec_steps': list(slot_exec_steps),
        'final_ep_steps': list(ep_step),
        'rollback_counts': list(rollback_count),
        'post_clone_obs_verified': int(post_clone_obs_verified),
        'post_clone_obs_mean_diff_px': float(np.mean(post_clone_obs_diffs)) if post_clone_obs_diffs else None,
        'schedule_events': schedule_events,
        'event_log': event_log,
    }
    return trajs, meta


# ---------------------------------------------------------------------------
# Comprehensive CPU Unit Tests covering EVERY Part B & C rule
# ---------------------------------------------------------------------------
def unit_test_repop() -> None:
    """Strictly verifies all Part B & C rules on deterministic mock simulator + synthetic data."""
    from dataclasses import dataclass

    print('=== UNIT TEST: RePop-OPD (Part B / C / D Rules) ===')

    @dataclass
    class _MockTraj:
        task_id: int
        init_id: int
        group_id: int
        instruction: str
        imgs: list
        token_ids: np.ndarray
        old_log_probs: np.ndarray
        valid_mask: np.ndarray
        student_ent: np.ndarray
        vis_diff: np.ndarray
        act_disp: np.ndarray
        reward: float
        env_steps: int
        stu_hidden: Optional[np.ndarray] = None
        stu_stats14: Optional[np.ndarray] = None
        stu_lp_all: Optional[np.ndarray] = None

    class _MockEnv:
        def __init__(self, slot_id: int, succ_at_step: Optional[int] = None):
            self.slot_id = slot_id
            self.origin_id = slot_id
            self.step_num = 0
            self.succ_at_step = succ_at_step
            self.closed = False

        def obs(self):
            # Unique deterministic 4x4x3 image encoding (origin_id, step_num) so post-clone re-render is verifiable!
            arr = np.zeros((4, 4, 3), dtype=np.uint8)
            arr[:, :, 0] = self.origin_id * 50 + 10
            arr[:, :, 1] = min(255, self.step_num // 2)
            arr[:, :, 2] = (self.step_num % 16) * 10
            return {'img': arr, 'origin': self.origin_id, 'step': self.step_num}

        def step(self, _act):
            self.step_num += 1
            done = self.step_num >= MAX_STEPS
            return self.obs(), 0.0, done, {}

        def check_success(self):
            return (self.succ_at_step is not None) and (self.step_num >= self.succ_at_step)

        def close(self):
            self.closed = True

    def _cap(env: _MockEnv):
        return {'origin_id': env.origin_id, 'step_num': env.step_num, 'succ_at_step': env.succ_at_step}

    def _res(env: _MockEnv, snap: dict):
        env.origin_id = snap['origin_id']
        env.step_num = snap['step_num']
        env.succ_at_step = snap['succ_at_step']
        return env.obs()

    # Also verify tuple-unpacking compatibility with real restore_full_env_state returning (obs, step_count)
    def _res_tuple_wrap(fn):
        def _inner(env, snap):
            res = fn(env, snap)
            return res[0] if isinstance(res, tuple) else res
        return _inner

    def _obs_to_img(obs):
        return obs['img'].copy()

    class _MockStudent:
        def encode_prompt_cpu(self, inst):
            return inst

        def sample_chunk_batch(self, batch_imgs, prompt_ids_cpu, temp, rng, sub_batch=4, return_router_data=False):
            B = len(batch_imgs)
            env_acts = np.zeros((B, NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
            toks = np.full((B, NUM_CHUNKS, ACTION_DIM), 31800, dtype=np.int64)
            # Encode exact image signature in old_log_probs so we can verify post-clone action used post-clone obs!
            lps = np.zeros((B, NUM_CHUNKS, ACTION_DIM), dtype=np.float32)
            for b in range(B):
                lps[b, :, :] = -float(batch_imgs[b][0, 0, 0]) / 100.0 - float(batch_imgs[b][0, 0, 1]) / 1000.0
            ents = np.full((B,), 0.5, dtype=np.float32)
            if return_router_data:
                # Encode (origin_id, step_num) inside hidden[b, :2] so mock predictor can output exact deterministic H_hat!
                h = np.zeros((B, 16), dtype=np.float16)
                for b in range(B):
                    origin = int(round((int(batch_imgs[b][0, 0, 0]) - 10) / 50.0))
                    step = int(batch_imgs[b][0, 0, 1]) * 2
                    h[b, 0] = float(origin)
                    h[b, 1] = float(step)
                s14 = np.zeros((B, 14), dtype=np.float32)
                lpall = np.full((B, NUM_CHUNKS, ACTION_DIM, 4), -math.log(4.0), dtype=np.float16)
                return env_acts, toks, lps, ents, h, s14, lpall
            return env_acts, toks, lps, ents

    class _ScriptedPredictor:
        """Deterministic H_hat(origin, step) script to test every rule edge case."""
        def __init__(self, fn):
            self.fitted = True
            self._fn = fn

        def predict_ht(self, X):
            return np.array([float(self._fn(int(round(row[0])), int(round(row[1])))) for row in X], dtype=np.float64)

    # --- Test 1: RePopEntropyPredictor eigendecomp CV + OOF calibration + CPU solve exactness ---
    rng_u = np.random.default_rng(20261225)
    N_u, D_u = 180, 32
    X_u = rng_u.normal(size=(N_u, D_u)).astype(np.float32)
    w_true = rng_u.normal(size=(D_u,)) * 0.08
    inits_u = np.repeat(np.arange(10, dtype=np.int32), N_u // 10)
    y_log_true = np.clip(0.9 + X_u @ w_true + 0.04 * rng_u.normal(size=N_u), 0.05, LOG1P_LN256)
    ht_u = np.expm1(y_log_true).astype(np.float32)

    pred = RePopEntropyPredictor(eta_h=0.92, buffer_max=500, n_cv_folds=5, device='cpu')
    info = pred.add_and_fit(X_u[:144], ht_u[:144], inits_u[:144], round_idx=1)
    assert pred.fitted and info['buffer_size'] == 144
    assert info['oof_spearman'] is not None and info['oof_spearman'] > 0.85, f'Weak OOF sp: {info}'
    ht_te_pred = pred.predict_ht(X_u[144:])
    sp_te = _spearman_np(ht_te_pred, ht_u[144:])
    assert sp_te is not None and sp_te > 0.85, f'Weak test sp: {sp_te}'
    # Verify exact match between eigendecomp CV alpha solve and direct np.linalg.solve on fold 0
    splits_u = RePopEntropyPredictor._make_group_folds(inits_u[:144], 5)
    for tr, te in splits_u:
        assert len(set(inits_u[:144][tr].tolist()) & set(inits_u[:144][te].tolist())) == 0
    _, oof_check = RePopEntropyPredictor._cv_eval_alphas_dual(
        X_u[:144], np.log1p(ht_u[:144]), np.ones(144), splits_u, (pred.best_alpha,), device='cpu',
    )
    tr0, te0 = splits_u[0]
    mu0, sd0, w0, ymu0 = RePopEntropyPredictor._fit_full_weighted_ridge(
        X_u[:144][tr0], np.log1p(ht_u[:144][tr0]), np.ones(len(tr0)), pred.best_alpha, device='cpu',
    )
    direct_te0 = ((X_u[:144][te0] - mu0) / sd0) @ w0 + ymu0
    assert float(np.max(np.abs(oof_check[te0] - direct_te0))) < 1e-4, 'Dual eigendecomp != direct Ridge!'
    print(f'  [PASS 1] RePopEntropyPredictor: best_alpha={info["best_alpha"]}, cal=({info["cal_a"]:.3f},{info["cal_b"]:.3f}), oof_sp={info["oof_spearman"]:.3f}, te_sp={sp_te:.3f}')

    # --- Test 2: Warmup rounds 1..2 NEVER trigger ---
    def _mk_envs_basic(_tid, inits):
        envs = [_MockEnv(i) for i in range(len(inits))]
        return 'mock', envs, [e.obs() for e in envs]

    bad_pred = _ScriptedPredictor(lambda o, s: 4.0)
    _, meta_w = rollout_group_repop(
        _MockStudent(), 6, 0, 0, 4, 1.6, np.random.default_rng(1),
        repop_mode='repop', round_idx=2, predictor=bad_pred, warmup_rounds=2,
        make_envs_fn=_mk_envs_basic, obs_to_img_fn=_obs_to_img,
        capture_state_fn=_cap, restore_state_fn=_res, trajectory_cls=_MockTraj,
    )
    assert meta_w['n_triggers'] == 0, f'Triggered during warmup! {meta_w}'
    print('  [PASS 2] Warmup rounds 1-2: 0 triggers verified')

    # --- Test 3: Window [128, 320], Consecutive-2, Donor max-1-copy, Margin>0.7, Fallback Rollback max-2 ---
    # Slot 0: ALWAYS healthy (H_hat=0.5, lowest snap at step 112 with H_hat=0.2)
    # Slot 1: Bad from step 128..320 (H_hat=3.5) -> gets donor copy from Slot 0 at step 144 (2nd consec check!)
    # Slot 2: Bad from step 128..320 (H_hat=3.0) -> since Slot 0 can only be copied ONCE per check, Slot 2 falls back to rollback!
    # Slot 3: Oscillates bad/good (H_hat=3.0 at 128, 1.6 at 144, 3.0 at 160, 1.6 at 176...) -> NEVER hits consec=2, AND H_hat=1.6 >= 1.5 so NOT a donor!
    def _script_rule_test(origin, step):
        if origin == 0:
            return 0.2 if step == 112 else 0.5
        if origin == 1:
            return 3.5 if step >= 128 else 0.9
        if origin == 2:
            return 3.0 if step >= 128 else 0.9
        if origin == 3:
            # Alternating >2.0 and 1.6 at 16-step checks -> consec_bad never reaches 2, and >=1.5 so ineligible as donor
            return 3.0 if ((step // 16) % 2 == 0) else 1.6
        return 1.0

    trajs_r, meta_r = rollout_group_repop(
        _MockStudent(), 6, 0, 0, 4, 1.6, np.random.default_rng(7),
        repop_mode='repop', round_idx=3, predictor=_ScriptedPredictor(_script_rule_test), warmup_rounds=2,
        make_envs_fn=_mk_envs_basic, obs_to_img_fn=_obs_to_img,
        capture_state_fn=_cap, restore_state_fn=_res, trajectory_cls=_MockTraj,
    )
    # Check events at chunk_iter=18 (step 144):
    # - Slot 1 (worst H_hat=3.5) MUST get donor_copy from Slot 0 (ep_step=144, lineage=0)
    # - Slot 2 (H_hat=3.0) CANNOT also copy Slot 0 (max 1 copy per donor!), CANNOT copy Slot 3 (H_hat=1.6 >= 1.5!),
    #   so MUST fall back to rollback -> Slot 0's step 112 snapshot (H_hat=0.2, lowest in [96,160])!
    # - Slot 3 NEVER triggers (oscillating -> consec_bad resets to 0)!
    ev0, ev1 = meta_r['event_log'][0], meta_r['event_log'][1]
    assert ev0['kind'] == 'donor_copy' and ev0['recipient'] == 1 and ev0['donor'] == 0 and ev0['post_ep_step'] == 144, ev0
    assert ev1['kind'] == 'rollback' and ev1['recipient'] == 2 and ev1['post_ep_step'] == 112, ev1
    assert all(ev['recipient'] != 3 for ev in meta_r['event_log']), f'Oscillating slot 3 triggered! {meta_r["event_log"]}'
    assert all(128 <= ev['pre_ep_step'] <= 320 for ev in meta_r['event_log']), 'Triggered outside [128, 320]!'
    assert all(s == 520 for s in meta_r['slot_exec_steps']), f'Exec steps cap violated: {meta_r["slot_exec_steps"]}'
    # Verify post-clone observation was re-rendered and used to compute old_log_probs!
    # After step 144 (chunk index 18), Slot 1 became origin 0 -> img[0,0,0] = 10, old_lp = -0.10 - (144/2)/1000 = -0.172
    assert int(trajs_r[1].imgs[18][0, 0, 0]) == 10, 'Post-clone obs NOT re-rendered for Slot 1!'
    assert abs(float(trajs_r[1].old_log_probs[18, 0, 0]) - (-0.172)) < 1e-5, 'Post-clone action NOT re-sampled!'
    assert meta_r['unique_lineages'] == 2, f'Expected 2 lineages (0 and 3), got {meta_r["lineage_ids"]}'
    print(f'  [PASS 3] RePop core rules: donor_copy={meta_r["n_donor_copies"]}, rollback={meta_r["n_rollbacks"]}, lineages={meta_r["lineage_ids"]}, post_clone_obs_ok=True')

    # --- Test 4: All-bad group rollback cap = max 2 per slot ---
    def _script_all_bad(origin, step):
        return 0.4 if step == 112 else (3.5 if step >= 128 else 0.8)

    _, meta_ab = rollout_group_repop(
        _MockStudent(), 6, 0, 0, 4, 1.6, np.random.default_rng(9),
        repop_mode='repop', round_idx=3, predictor=_ScriptedPredictor(_script_all_bad), warmup_rounds=2,
        make_envs_fn=_mk_envs_basic, obs_to_img_fn=_obs_to_img,
        capture_state_fn=_cap, restore_state_fn=_res, trajectory_cls=_MockTraj,
    )
    assert meta_ab['n_donor_copies'] == 0
    assert meta_ab['rollback_counts'] == [2, 2, 2, 2], f'Rollback cap != 2: {meta_ab["rollback_counts"]}'
    assert meta_ab['n_rollbacks'] == 8 and all(s == 520 for s in meta_ab['slot_exec_steps'])
    print(f'  [PASS 4] All-bad rollback max-2 cap: rollbacks={meta_ab["rollback_counts"]}, exec_steps={meta_ab["slot_exec_steps"]}')

    # --- Test 5: Random-matched exact schedule & count parity ---
    _, meta_rm = rollout_group_repop(
        _MockStudent(), 6, 0, 0, 4, 1.6, np.random.default_rng(11),
        repop_mode='random_matched', round_idx=3, matched_group_events=meta_r['schedule_events'],
        make_envs_fn=_mk_envs_basic, obs_to_img_fn=_obs_to_img,
        capture_state_fn=_cap, restore_state_fn=_res, trajectory_cls=_MockTraj,
    )
    assert meta_rm['n_donor_copies'] == meta_r['n_donor_copies'], f'Donor copy count mismatch: {meta_rm} vs {meta_r}'
    assert meta_rm['n_rollbacks'] == meta_r['n_rollbacks'], f'Rollback count mismatch: {meta_rm} vs {meta_r}'
    assert [e['chunk_iter'] for e in meta_rm['event_log']] == [e['chunk_iter'] for e in meta_r['event_log']]
    assert all(s == 520 for s in meta_rm['slot_exec_steps'])
    print(f'  [PASS 5] Random-matched parity: triggers={meta_rm["n_triggers"]} (dc={meta_rm["n_donor_copies"]}, rb={meta_rm["n_rollbacks"]}) at exact chunk_iters')

    # --- Test 6: Clock-rollback exact 256 -> 128 twice (max 2) & skips succeeded slots ---
    def _mk_envs_clock(_tid, inits):
        # Slot 0 succeeds at step 200 (before 256 -> 0 rollbacks); Slots 1..3 never succeed -> 2 rollbacks each, final ep_step = 264!
        envs = [_MockEnv(0, succ_at_step=200), _MockEnv(1), _MockEnv(2), _MockEnv(3)]
        return 'mock', envs, [e.obs() for e in envs]

    trajs_c, meta_c = rollout_group_repop(
        _MockStudent(), 6, 0, 0, 4, 1.6, np.random.default_rng(13),
        repop_mode='clock_rollback', round_idx=1,
        make_envs_fn=_mk_envs_clock, obs_to_img_fn=_obs_to_img,
        capture_state_fn=_cap, restore_state_fn=_res, trajectory_cls=_MockTraj,
    )
    assert meta_c['rollback_counts'] == [0, 2, 2, 2], f'Clock rollback counts wrong: {meta_c["rollback_counts"]}'
    assert meta_c['slot_exec_steps'] == [200, 520, 520, 520], f'Clock exec steps wrong: {meta_c["slot_exec_steps"]}'
    assert meta_c['final_ep_steps'] == [200, 264, 264, 264], f'Clock final ep steps wrong: {meta_c["final_ep_steps"]}'
    assert trajs_c[0].reward == 1.0 and sum(t.env_steps for t in trajs_c) == 200 + 3 * 520
    print(f'  [PASS 6] Clock-rollback: rollbacks={meta_c["rollback_counts"]}, exec={meta_c["slot_exec_steps"]}, final_ep={meta_c["final_ep_steps"]}')

    print('ALL RePop-OPD UNIT TESTS PASSED!')


if __name__ == '__main__':
    unit_test_repop()
