"""Shared 640-State Action-Dimension & LIBERO Task-2 Physical Sub-Task Diagnostic Suite.

Runs on LB18 H20-1 (CUDA_VISIBLE_DEVICES=1, --no-offload) or any GPU without touching test inits 40-49.

Modes:
  1. --build-bank:
     Generates a deterministic, portable 640-state validation diagnostic bank on Task 2:
       - val inits 30..39 (10 inits) x 4 Student R0 stochastic rollouts (T=1.6, seed=777) = 40 rollouts
       - 16 uniformly spaced chunks per rollout = 640 states
       - Stores uint8 RGB (640, 224, 224, 3), rollout metadata (init_id, traj_idx, traj_success,
         chunk_idx, traj_len, rel_pos, stage_id [0=early,1=mid,2=late]), and Frozen Teacher
         256-bin log-probs at T=1.6 (float16 [640, 8, 7, 256]) AND T=1.0 (float16 [640, 8, 7, 256]).
     Saves to `<out_dir>/diag_bank_T2_val640.npz` (~80-110 MB) so all machines can reuse the EXACT same bank.

  2. --eval-models <spec1> <spec2> ...:
     Each spec is `name=kind:path`, where:
       - `student_r0=base:` (Student R0 with no LoRA)
       - `teacher=teacher:` (Frozen Teacher)
       - `diag2_s42_full=lora:/path/to/ckpt_latest` (Student + LoRA adapter)
     For each model:
       (A) 7-Dim Action-Level Analysis on the shared 640-state bank (at T=1.6 and T=1.0):
           Per-dim (dX, dY, dZ, RotX, RotY, RotZ, Gripper) Reverse-KL, Forward-KL, Argmax Match,
           Decoded Argmax Continuous MAE, Decoded Expected Continuous MAE, Student/Teacher Entropy,
           Gripper Binary Open/Close Agreement, Gripper Open-Prob MAE, and Intra-Chunk Gripper Switch Timing Error;
           stratified across ALL, SUCCESS_TRAJS, FAILURE_TRAJS, and FAIL_{EARLY,MID,LATE}.
       (B) Closed-Loop Physical Sub-Task Completion Diagnostic on val inits 30..39:
           Runs T=0.0 (10 eps) and T=1.6 (n_stoch_reps x 10 eps, default 4 -> 40 eps) tracking exact
           LIBERO/MuJoCo predicates at every physics step:
             - stove_turned_on: _eval_predicate(['turnon', 'flat_stove_1'])
             - moka_grasped:    _check_grasp(robots[0].gripper, objects_dict['moka_pot_1'])
             - moka_lifted:     moka_z > moka_z_init + 0.04
             - moka_on_stove:   _eval_predicate(['on', 'moka_pot_1', 'flat_stove_1_cook_region'])
             - full_success:    env.check_success()
           Also records exact first-occurrence step of each milestone, first gripper close/open step,
           max moka lift height (cm), min XY distance to stove cook region (cm), and failure-mode category.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Ensure work/ (containing libero10_srpo_opd_v2.py & openvla/) is on sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import libero10_srpo_opd_v2 as eng  # noqa: E402

DIM_NAMES = ["dX", "dY", "dZ", "RotX", "RotY", "RotZ", "Gripper"]
STAGE_NAMES = ["early", "mid", "late"]


def build_bin_decode_table(stats: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns:
      bin_vals: [7, 256] float64 decoded action values for bin index b=0..255 (token_id = LO + b)
      grip_is_open: [256] bool True iff libero_env_action maps bin b to open (-1.0), i.e. raw > 0.5
    """
    bins = np.linspace(-1.0, 1.0, 256)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0  # len 255
    tok_ids = np.arange(eng.LO, eng.HI, dtype=np.int64)  # 31744..31999 (256)
    disc = np.clip(32000 - tok_ids - 1, 0, len(bin_centers) - 1)
    norm = bin_centers[disc]  # [256]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    bin_vals = np.empty((7, 256), dtype=np.float64)
    for d in range(7):
        if mask[d]:
            bin_vals[d] = low[d] + 0.5 * (norm + 1.0) * (high[d] - low[d])
        else:
            bin_vals[d] = norm
    grip_is_open = bin_vals[6] > 0.5
    return bin_vals, grip_is_open


def build_640_bank(
    student_dir: str,
    teacher_dir: str,
    bank_path: Path,
    task_id: int = 2,
    val_inits: list[int] = None,
    trajs_per_init: int = 4,
    states_per_traj: int = 16,
    rollout_temp: float = 1.6,
    seed: int = 777,
):
    if val_inits is None:
        val_inits = list(range(30, 40))
    t0 = time.monotonic()
    print(f"[Bank] Building shared {len(val_inits)*trajs_per_init*states_per_traj}-state bank on Task {task_id}, inits={val_inits} ...", flush=True)

    student = eng.OpenVLAOFTModelWrapper(
        student_dir, is_student=False, allow_offload=False
    )
    student.to_gpu()
    rng = np.random.default_rng(seed)

    imgs_all = []
    init_ids = []
    traj_idxs = []
    traj_succs = []
    chunk_idxs = []
    traj_lens = []
    rel_pos_list = []
    stage_ids = []
    instruction = None
    traj_counter = 0
    n_succ_trajs = 0

    for iid in val_inits:
        trajs = eng.rollout_group(
            student, task_id, init_id=iid, group_id=iid, group_size=trajs_per_init,
            temp=rollout_temp, rng=rng, rollout_sub_batch=4,
        )
        for tr in trajs:
            instruction = tr.instruction
            M = len(tr.imgs)
            is_s = int(tr.reward >= 0.5)
            n_succ_trajs += is_s
            idxs = np.linspace(0, M - 1, states_per_traj).round().astype(int)
            for k in idxs:
                rp = float(k) / float(max(M - 1, 1))
                st = 0 if rp < (1.0 / 3.0) else (1 if rp < (2.0 / 3.0) else 2)
                imgs_all.append(tr.imgs[k])
                init_ids.append(iid)
                traj_idxs.append(traj_counter)
                traj_succs.append(is_s)
                chunk_idxs.append(int(k))
                traj_lens.append(M)
                rel_pos_list.append(rp)
                stage_ids.append(st)
            traj_counter += 1
        print(f"  init {iid}: {sum(int(t.reward>=0.5) for t in trajs)}/{trajs_per_init} succ (cum trajs={traj_counter}, states={len(imgs_all)})", flush=True)

    del student
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    print(f"[Bank] Collected {len(imgs_all)} states from {traj_counter} rollouts ({n_succ_trajs}/{traj_counter} succ). Scoring Frozen Teacher at T=1.6 & T=1.0 ...", flush=True)
    teacher = eng.OpenVLAOFTModelWrapper(
        teacher_dir, is_student=False, allow_offload=False
    )
    teacher.to_gpu()
    p_cpu = teacher.encode_prompt_cpu(instruction)
    N = len(imgs_all)
    dummy_toks = np.full((N, eng.NUM_CHUNKS, eng.ACTION_DIM), eng.LO, dtype=np.int64)
    _, _, tea_lp_1p6 = teacher.score_chunks_full(imgs_all, p_cpu, dummy_toks, temp=1.6, batch_size=16, return_logprobs_all=True)
    _, _, tea_lp_1p0 = teacher.score_chunks_full(imgs_all, p_cpu, dummy_toks, temp=1.0, batch_size=16, return_logprobs_all=True)
    stats_json = json.dumps({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in teacher.stats.items()})

    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    bank_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        bank_path,
        imgs=np.stack(imgs_all, axis=0).astype(np.uint8),
        init_ids=np.asarray(init_ids, dtype=np.int32),
        traj_idxs=np.asarray(traj_idxs, dtype=np.int32),
        traj_succs=np.asarray(traj_succs, dtype=np.int8),
        chunk_idxs=np.asarray(chunk_idxs, dtype=np.int32),
        traj_lens=np.asarray(traj_lens, dtype=np.int32),
        rel_pos=np.asarray(rel_pos_list, dtype=np.float32),
        stage_ids=np.asarray(stage_ids, dtype=np.int8),
        tea_lp_1p6=tea_lp_1p6.astype(np.float16),
        tea_lp_1p0=tea_lp_1p0.astype(np.float16),
        instruction=np.asarray(instruction),
        stats_json=np.asarray(stats_json),
        task_id=np.asarray(task_id, dtype=np.int32),
    )
    sz_mb = bank_path.stat().st_size / (1024 * 1024)
    print(f"[Bank] Saved {bank_path} ({sz_mb:.1f} MB) in {time.monotonic() - t0:.1f}s!", flush=True)


def score_model_logits_all(model: eng.OpenVLAOFTModelWrapper, imgs: list[np.ndarray], instruction: str, batch_size: int = 4) -> np.ndarray:
    """Returns raw float32 logits [N, 8, 7, 256] using fixed_batch_size=4 for zero BF16 drift."""
    torch = model.torch
    p_cpu = model.encode_prompt_cpu(instruction)
    N = len(imgs)
    out = np.empty((N, eng.NUM_CHUNKS, eng.ACTION_DIM, 256), dtype=np.float32)
    model.model.eval()
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            logits = model.forward_chunk_logits(imgs[s:e], p_cpu, fixed_batch_size=batch_size)
            out[s:e] = logits.float().cpu().numpy()
    return out


def compute_dim_metrics_subset(
    stu_logits: np.ndarray,   # [K, 8, 7, 256] float32
    tea_lp: np.ndarray,       # [K, 8, 7, 256] float32 (already at temp T)
    temp: float,
    bin_vals: np.ndarray,     # [7, 256] float64
    grip_is_open: np.ndarray, # [256] bool
) -> dict:
    # Numerically stable log_softmax on stu_logits / temp
    scaled = stu_logits / float(temp)
    m = scaled.max(axis=-1, keepdims=True)
    lse = m + np.log(np.exp(scaled - m).sum(axis=-1, keepdims=True))
    stu_lp = scaled - lse  # [K, 8, 7, 256]
    stu_p = np.exp(stu_lp)
    tea_p = np.exp(tea_lp)

    rkl_tok = (stu_p * (stu_lp - tea_lp)).sum(axis=-1)  # [K, 8, 7]
    fkl_tok = (tea_p * (tea_lp - stu_lp)).sum(axis=-1)  # [K, 8, 7]
    stu_ent_tok = -(stu_p * stu_lp).sum(axis=-1)
    tea_ent_tok = -(tea_p * tea_lp).sum(axis=-1)

    stu_am = stu_lp.argmax(axis=-1)  # [K, 8, 7]
    tea_am = tea_lp.argmax(axis=-1)  # [K, 8, 7]
    am_match = (stu_am == tea_am).astype(np.float64)

    per_dim = {}
    for d, name in enumerate(DIM_NAMES):
        bv = bin_vals[d]  # [256]
        s_val_am = bv[stu_am[:, :, d]]
        t_val_am = bv[tea_am[:, :, d]]
        s_val_exp = np.tensordot(stu_p[:, :, d, :], bv, axes=([-1], [0]))
        t_val_exp = np.tensordot(tea_p[:, :, d, :], bv, axes=([-1], [0]))
        entry = {
            "rkl": float(rkl_tok[:, :, d].mean()),
            "fkl": float(fkl_tok[:, :, d].mean()),
            "argmax_match": float(am_match[:, :, d].mean()),
            "decoded_am_mae": float(np.abs(s_val_am - t_val_am).mean()),
            "decoded_exp_mae": float(np.abs(s_val_exp - t_val_exp).mean()),
            "stu_ent": float(stu_ent_tok[:, :, d].mean()),
            "tea_ent": float(tea_ent_tok[:, :, d].mean()),
        }
        if d == 6:
            # Gripper binary open/close agreement & intra-chunk switch timing error
            s_open = grip_is_open[stu_am[:, :, 6]]  # [K, 8]
            t_open = grip_is_open[tea_am[:, :, 6]]  # [K, 8]
            s_p_open = stu_p[:, :, 6, grip_is_open].sum(axis=-1)  # [K, 8]
            t_p_open = tea_p[:, :, 6, grip_is_open].sum(axis=-1)  # [K, 8]
            entry["grip_bin_match"] = float((s_open == t_open).mean())
            entry["grip_open_prob_mae"] = float(np.abs(s_p_open - t_p_open).mean())
            # Also check chunks where teacher switches gripper within the 8 steps
            t_sw_chunks = np.where((t_open[:, 1:] != t_open[:, :-1]).any(axis=1))[0]
            s_sw_on_t = []
            timing_errs = []
            for ci in t_sw_chunks:
                t_idx = int(np.where(t_open[ci, 1:] != t_open[ci, :-1])[0][0]) + 1
                s_sw = np.where(s_open[ci, 1:] != s_open[ci, :-1])[0]
                if len(s_sw) > 0:
                    s_sw_on_t.append(1.0)
                    timing_errs.append(abs(int(s_sw[0]) + 1 - t_idx))
                else:
                    s_sw_on_t.append(0.0)
            entry["tea_switch_chunks"] = int(len(t_sw_chunks))
            entry["n_timing_errs"] = int(len(timing_errs))
            entry["stu_also_switch_rate"] = float(np.mean(s_sw_on_t)) if s_sw_on_t else None
            entry["intra_chunk_switch_step_err"] = float(np.mean(timing_errs)) if timing_errs else None
            # Separate match on teacher-closed vs teacher-open frames (strict null when 0 valid steps)
            t_closed_mask = ~t_open
            n_open = int(t_open.sum())
            n_closed = int(t_closed_mask.sum())
            entry["n_tea_open_steps"] = n_open
            entry["n_tea_closed_steps"] = n_closed
            entry["grip_match_when_tea_open"] = float((s_open[t_open] == t_open[t_open]).mean()) if n_open > 0 else None
            entry["grip_match_when_tea_closed"] = float((s_open[t_closed_mask] == t_open[t_closed_mask]).mean()) if n_closed > 0 else None
        per_dim[name] = entry

    return {
        "n_states": int(stu_logits.shape[0]),
        "overall_rkl": float(rkl_tok.mean()),
        "overall_fkl": float(fkl_tok.mean()),
        "overall_argmax_match": float(am_match.mean()),
        "overall_stu_ent": float(stu_ent_tok.mean()),
        "overall_tea_ent": float(tea_ent_tok.mean()),
        "per_dim": per_dim,
    }


def eval_bank_7dim(model: eng.OpenVLAOFTModelWrapper, bank: dict, bin_vals: np.ndarray, grip_is_open: np.ndarray) -> dict:
    imgs = list(bank["imgs"])
    instruction = str(bank["instruction"])
    stu_logits = score_model_logits_all(model, imgs, instruction, batch_size=4)

    succ_mask = bank["traj_succs"] == 1
    fail_mask = bank["traj_succs"] == 0
    stage_ids = bank["stage_ids"]

    subsets = {
        "all": np.ones(len(imgs), dtype=bool),
        "succ_trajs": succ_mask,
        "fail_trajs": fail_mask,
        "fail_early": fail_mask & (stage_ids == 0),
        "fail_mid": fail_mask & (stage_ids == 1),
        "fail_late": fail_mask & (stage_ids == 2),
        "succ_early": succ_mask & (stage_ids == 0),
        "succ_mid": succ_mask & (stage_ids == 1),
        "succ_late": succ_mask & (stage_ids == 2),
    }

    res = {}
    for temp_key, temp_val, tea_key in [("T1.6", 1.6, "tea_lp_1p6"), ("T1.0", 1.0, "tea_lp_1p0")]:
        tea_lp = bank[tea_key].astype(np.float32)
        res[temp_key] = {}
        for sname, smask in subsets.items():
            if int(smask.sum()) == 0:
                continue
            res[temp_key][sname] = compute_dim_metrics_subset(
                stu_logits[smask], tea_lp[smask], temp_val, bin_vals, grip_is_open
            )
    return res


def eval_subtasks_closed_loop(
    model: eng.OpenVLAOFTModelWrapper,
    task_id: int,
    val_inits: list[int],
    temp: float,
    reps: int = 1,
    seed: int = 12345,
    sub_batch: int = 4,
) -> dict:
    """Runs closed-loop episodes on val_inits x reps, tracking Task-2 milestones or universal predicates for any LIBERO-10 task."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    episodes = []

    if task_id != 2:
        for rep in range(reps):
            instruction, envs, obs_list = eng.make_libero10_envs(task_id, val_inits)
            p_cpu = model.encode_prompt_cpu(instruction)
            B = len(envs)
            done = [False] * B
            steps = [0] * B
            succ_step = [None] * B
            first_close_cmd_step = [None] * B
            prev_grip_cmd = [-1.0] * B
            grip_switches = [[] for _ in range(B)]
            final_goal_preds = [{} for _ in range(B)]
            first_goal_step = [{} for _ in range(B)]
            goal_order = [[] for _ in range(B)]
            goal_specs = []
            try:
                e0 = envs[0].env
                goal_specs = [(pred, "_".join(str(x) for x in pred)) for pred in getattr(e0, "parsed_problem", {}).get("goal_state", [])]
            except Exception:
                goal_specs = []
            try:
                while any(not d for d in done):
                    active = [i for i, d in enumerate(done) if not d]
                    batch_imgs = [eng.obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                    env_acts, _, _, _ = model.sample_chunk_batch(
                        batch_imgs, p_cpu, temp=temp, rng=rng, sub_batch=sub_batch,
                    )
                    for bi, i in enumerate(active):
                        act_seq = env_acts[bi]
                        for k in range(eng.NUM_CHUNKS):
                            if done[i] or steps[i] >= eng.MAX_STEPS:
                                done[i] = True
                                break
                            act_k = act_seq[k].tolist()
                            grip_cmd = float(act_k[6])
                            obs_list[i], _, env_done, _ = envs[i].step(act_k)
                            steps[i] += 1
                            s_now = steps[i]
                            if first_close_cmd_step[i] is None and grip_cmd > 0.0:
                                first_close_cmd_step[i] = s_now
                            if (grip_cmd > 0.0) != (prev_grip_cmd[i] > 0.0):
                                grip_switches[i].append([s_now, 1 if grip_cmd > 0.0 else -1])
                                prev_grip_cmd[i] = grip_cmd
                            if goal_specs:
                                try:
                                    ei = envs[i].env
                                    for pred, pname in goal_specs:
                                        if pname not in first_goal_step[i] and bool(ei._eval_predicate(pred)):
                                            first_goal_step[i][pname] = s_now
                                            goal_order[i].append(pname)
                                except Exception:
                                    pass
                            if envs[i].check_success():
                                succ_step[i] = s_now
                                done[i] = True
                                break
                            elif env_done or steps[i] >= eng.MAX_STEPS:
                                done[i] = True
                                break
                # Record final goal sub-predicates cleanly when available
                for i in range(B):
                    try:
                        e = envs[i].env
                        for pred, pname in goal_specs:
                            final_goal_preds[i][pname] = bool(e._eval_predicate(pred))
                    except Exception:
                        pass
            finally:
                for env in envs:
                    env.close()

            for i, iid in enumerate(val_inits):
                ok = succ_step[i] is not None
                n_gp_true = sum(1 for v in final_goal_preds[i].values() if v)
                n_gp_tot = len(final_goal_preds[i])
                fmode = "SUCCESS" if ok else (f"PARTIAL_{n_gp_true}of{n_gp_tot}" if n_gp_true > 0 else "FAIL_0_GOALS")
                ever_gp = {pname: (pname in first_goal_step[i]) for _, pname in goal_specs}
                broke_gp = {pname: (ever_gp[pname] and (not final_goal_preds[i].get(pname, False))) for _, pname in goal_specs}
                episodes.append({
                    "task_id": int(task_id), "rep": int(rep), "init_id": int(iid),
                    "eval_seed": int(seed), "temperature": float(temp),
                    "steps": int(steps[i]), "full_success": bool(ok),
                    "succ_step": succ_step[i], "first_close_cmd_step": first_close_cmd_step[i],
                    "n_grip_switches": len(grip_switches[i]), "grip_switches": grip_switches[i][:12],
                    "final_goal_preds": final_goal_preds[i],
                    "ever_goal_preds": ever_gp,
                    "first_goal_step": first_goal_step[i],
                    "broke_goal_preds": broke_gp,
                    "goal_order": goal_order[i],
                    "failure_mode": fmode,
                })

        n = len(episodes)
        fcounts = {}
        pred_rates = {}
        for ep in episodes:
            fcounts[ep["failure_mode"]] = fcounts.get(ep["failure_mode"], 0) + 1
            for pk, pv in ep["final_goal_preds"].items():
                pred_rates[pk] = pred_rates.get(pk, 0) + int(bool(pv))
        pred_rates = {k: v / n for k, v in sorted(pred_rates.items())}
        succ_steps = [ep["succ_step"] for ep in episodes if ep["succ_step"] is not None]
        return {
            "task_id": int(task_id), "temp": float(temp), "eval_seed": int(seed),
            "n_episodes": n, "wall_sec": round(time.monotonic() - t0, 1),
            "rates": {"full_success": sum(ep["full_success"] for ep in episodes) / n, **pred_rates},
            "avg_milestone_steps": {
                "full_success": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
                "mean_all_steps": round(float(np.mean([ep["steps"] for ep in episodes])), 1),
            },
            "failure_modes": fcounts,
            "episodes": episodes,
        }

    for rep in range(reps):
        instruction, envs, obs_list = eng.make_libero10_envs(task_id, val_inits)
        p_cpu = model.encode_prompt_cpu(instruction)
        B = len(envs)
        done = [False] * B
        steps = [0] * B

        # Initial moka height and stove cook region XY per env
        moka_body_ids = []
        moka_z0 = []
        stove_xy = []
        for env in envs:
            e = env.env
            moka = e.objects_dict["moka_pot_1"]
            bid = e.sim.model.body_name2id(moka.root_body)
            moka_body_ids.append(bid)
            moka_z0.append(float(e.sim.data.body_xpos[bid][2]))
            cook_pos = e.object_states_dict["flat_stove_1_cook_region"].get_geom_state()["pos"]
            stove_xy.append(np.asarray(cook_pos[:2], dtype=np.float64))

        # Per-episode milestone trackers
        stove_on_step = [None] * B
        grasp_step = [None] * B
        lift_step = [None] * B
        on_stove_step = [None] * B
        succ_step = [None] * B
        first_close_cmd_step = [None] * B
        first_reopen_after_grasp_step = [None] * B
        prev_grip_cmd = [-1.0] * B
        grip_switches = [[] for _ in range(B)]
        max_lift_dz = [0.0] * B
        min_stove_dist = [999.0] * B
        # Also track state at final step (in case moka was knocked off or stove turned off)
        final_stove_on = [False] * B
        final_moka_on = [False] * B

        try:
            while any(not d for d in done):
                active = [i for i, d in enumerate(done) if not d]
                batch_imgs = [eng.obs_to_rgb224(obs_list[i], jpeg_roundtrip=False) for i in active]
                env_acts, _, _, _ = model.sample_chunk_batch(
                    batch_imgs, p_cpu, temp=temp, rng=rng, sub_batch=sub_batch,
                )
                for bi, i in enumerate(active):
                    act_seq = env_acts[bi]
                    e = envs[i].env
                    moka_obj = e.objects_dict["moka_pot_1"]
                    bid = moka_body_ids[i]
                    for k in range(eng.NUM_CHUNKS):
                        if done[i] or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
                        act_k = act_seq[k].tolist()
                        # Gripper command: -1.0 is open, +1.0 is close
                        grip_cmd = float(act_k[6])
                        obs_list[i], _, env_done, _ = envs[i].step(act_k)
                        steps[i] += 1
                        s_now = steps[i]

                        if first_close_cmd_step[i] is None and grip_cmd > 0.0:
                            first_close_cmd_step[i] = s_now
                        if (grip_cmd > 0.0) != (prev_grip_cmd[i] > 0.0):
                            grip_switches[i].append([s_now, 1 if grip_cmd > 0.0 else -1])
                            prev_grip_cmd[i] = grip_cmd
                        if grasp_step[i] is not None and first_reopen_after_grasp_step[i] is None and grip_cmd < 0.0:
                            first_reopen_after_grasp_step[i] = s_now

                        moka_pos = e.sim.data.body_xpos[bid]
                        dz = float(moka_pos[2]) - moka_z0[i]
                        if dz > max_lift_dz[i]:
                            max_lift_dz[i] = dz
                        dist_xy = float(np.linalg.norm(moka_pos[:2] - stove_xy[i]))
                        if dist_xy < min_stove_dist[i]:
                            min_stove_dist[i] = dist_xy

                        is_stove_on = bool(e._eval_predicate(["turnon", "flat_stove_1"]))
                        is_moka_on = bool(e._eval_predicate(["on", "moka_pot_1", "flat_stove_1_cook_region"]))
                        is_grasped = bool(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=moka_obj))
                        is_lifted = dz >= 0.04

                        final_stove_on[i] = is_stove_on
                        final_moka_on[i] = is_moka_on

                        if is_stove_on and stove_on_step[i] is None:
                            stove_on_step[i] = s_now
                        if is_grasped and grasp_step[i] is None:
                            grasp_step[i] = s_now
                        if is_lifted and lift_step[i] is None:
                            lift_step[i] = s_now
                        if is_moka_on and on_stove_step[i] is None:
                            on_stove_step[i] = s_now

                        if envs[i].check_success():
                            succ_step[i] = s_now
                            done[i] = True
                            break
                        elif env_done or steps[i] >= eng.MAX_STEPS:
                            done[i] = True
                            break
        finally:
            for env in envs:
                env.close()

        for i, iid in enumerate(val_inits):
            st_on = stove_on_step[i] is not None
            gr = grasp_step[i] is not None
            lf = lift_step[i] is not None
            on_st = on_stove_step[i] is not None
            ok = succ_step[i] is not None
            if ok:
                fmode = "SUCCESS"
            elif on_st and not st_on:
                fmode = "PLACED_NO_STOVE"
            elif lf and not on_st:
                fmode = "LIFTED_FAIL_PLACE"
            elif gr and not lf:
                fmode = "GRASPED_FAIL_LIFT"
            elif st_on and not gr:
                fmode = "STOVE_ON_FAIL_GRASP"
            elif not st_on and not gr:
                fmode = "FAIL_STOVE_AND_GRASP"
            else:
                fmode = "OTHER_FAIL"
            episodes.append({
                "rep": rep, "init_id": iid, "steps": steps[i],
                "stove_on": st_on, "moka_grasped": gr, "moka_lifted": lf,
                "moka_on_stove": on_st, "full_success": ok,
                "final_stove_on": final_stove_on[i], "final_moka_on": final_moka_on[i],
                "stove_on_step": stove_on_step[i], "grasp_step": grasp_step[i],
                "lift_step": lift_step[i], "on_stove_step": on_stove_step[i], "succ_step": succ_step[i],
                "first_close_cmd_step": first_close_cmd_step[i],
                "first_reopen_after_grasp_step": first_reopen_after_grasp_step[i],
                "n_grip_switches": len(grip_switches[i]),
                "grip_switches": grip_switches[i][:12],
                "max_lift_cm": round(100.0 * max_lift_dz[i], 2),
                "min_stove_dist_cm": round(100.0 * min_stove_dist[i], 2),
                "failure_mode": fmode,
            })

    n = len(episodes)
    fcounts = {}
    for ep in episodes:
        fcounts[ep["failure_mode"]] = fcounts.get(ep["failure_mode"], 0) + 1

    def avg_step(key):
        vals = [ep[key] for ep in episodes if ep[key] is not None]
        return round(float(np.mean(vals)), 1) if vals else None

    return {
        "temp": temp,
        "n_episodes": n,
        "wall_sec": round(time.monotonic() - t0, 1),
        "rates": {
            "stove_turned_on": sum(ep["stove_on"] for ep in episodes) / n,
            "moka_grasped": sum(ep["moka_grasped"] for ep in episodes) / n,
            "moka_lifted": sum(ep["moka_lifted"] for ep in episodes) / n,
            "moka_on_stove": sum(ep["moka_on_stove"] for ep in episodes) / n,
            "full_success": sum(ep["full_success"] for ep in episodes) / n,
        },
        "avg_milestone_steps": {
            "first_close_cmd": avg_step("first_close_cmd_step"),
            "stove_on": avg_step("stove_on_step"),
            "grasp": avg_step("grasp_step"),
            "lift": avg_step("lift_step"),
            "on_stove": avg_step("on_stove_step"),
            "reopen_after_grasp": avg_step("first_reopen_after_grasp_step"),
            "full_success": avg_step("succ_step"),
        },
        "failure_modes": fcounts,
        "episodes": episodes,
    }


def load_wrapper(kind: str, path: str, student_dir: str, teacher_dir: str) -> eng.OpenVLAOFTModelWrapper:
    if kind == "base":
        w = eng.OpenVLAOFTModelWrapper(student_dir, is_student=False, allow_offload=False)
    elif kind == "teacher":
        w = eng.OpenVLAOFTModelWrapper(teacher_dir, is_student=False, allow_offload=False)
    elif kind == "lora":
        w = eng.OpenVLAOFTModelWrapper(
            student_dir, is_student=True, lora_rank=32, lora_alpha=16,
            lora_init_path=path, grad_ckpt=False, allow_offload=False,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    w.to_gpu()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--bank-path", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--task-id", type=int, default=2)
    ap.add_argument("--val-inits", default="30-39")
    ap.add_argument("--build-bank", action="store_true")
    ap.add_argument("--stoch-reps", type=int, default=3)
    ap.add_argument("--models", nargs="*", default=[])
    args = ap.parse_args()

    val_inits = eng.parse_int_list(args.val_inits)
    bank_path = Path(args.bank_path)
    if args.build_bank or not bank_path.exists():
        build_640_bank(
            args.student_dir, args.teacher_dir, bank_path,
            task_id=args.task_id, val_inits=val_inits,
        )

    if not args.models:
        return

    raw_bank = np.load(bank_path, allow_pickle=False)
    bank = {k: raw_bank[k] for k in raw_bank.files}
    stats = json.loads(str(bank["stats_json"]))
    bin_vals, grip_is_open = build_bin_decode_table(stats)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        report = json.loads(out_path.read_text())
    else:
        report = {
            "bank_path": str(bank_path),
            "n_states": int(len(bank["imgs"])),
            "n_succ_states": int((bank["traj_succs"] == 1).sum()),
            "n_fail_states": int((bank["traj_succs"] == 0).sum()),
            "val_inits": val_inits,
            "models": {},
        }

    import torch
    for spec in args.models:
        name, rest = spec.split("=", 1)
        kind, mpath = rest.split(":", 1)
        print(f"\n================ EVALUATING {name} ({kind}: {mpath}) ================", flush=True)
        t0 = time.monotonic()
        w = load_wrapper(kind, mpath, args.student_dir, args.teacher_dir)
        entry = {"kind": kind, "path": mpath}
        if kind != "teacher":
            entry["bank_7dim"] = eval_bank_7dim(w, bank, bin_vals, grip_is_open)
            o16 = entry["bank_7dim"]["T1.6"]["all"]
            print(f"  [640-Bank T=1.6 ALL] RKL={o16['overall_rkl']:.4f} FKL={o16['overall_fkl']:.4f} am={100*o16['overall_argmax_match']:.2f}%", flush=True)
            for dn in DIM_NAMES:
                dm = o16["per_dim"][dn]
                sw_e = dm.get("intra_chunk_switch_step_err")
                sw_s = "null" if sw_e is None else f"{sw_e:.2f}"
                extra = f" bin={100*dm['grip_bin_match']:.1f}% sw_err={sw_s}" if dn == "Gripper" else ""
                print(f"    {dn:7s}: RKL={dm['rkl']:.4f} am={100*dm['argmax_match']:.1f}% mae_am={dm['decoded_am_mae']:.4f} mae_exp={dm['decoded_exp_mae']:.4f} H_s={dm['stu_ent']:.2f} H_t={dm['tea_ent']:.2f}{extra}", flush=True)
        else:
            # Self-consistency check + teacher entropy profile across all 7 dims
            entry["bank_7dim"] = eval_bank_7dim(w, bank, bin_vals, grip_is_open)

        entry["subtask_T0.0"] = eval_subtasks_closed_loop(w, args.task_id, val_inits, temp=0.0, reps=1, seed=10042)
        entry["subtask_T1.6"] = eval_subtasks_closed_loop(w, args.task_id, val_inits, temp=1.6, reps=args.stoch_reps, seed=20042)
        for tk in ("subtask_T0.0", "subtask_T1.6"):
            rt = entry[tk]["rates"]
            if args.task_id == 2:
                print(
                    f"  [{tk} n={entry[tk]['n_episodes']}] "
                    f"stove={100*rt['stove_turned_on']:.1f}% grasp={100*rt['moka_grasped']:.1f}% "
                    f"lift={100*rt['moka_lifted']:.1f}% on_stove={100*rt['moka_on_stove']:.1f}% "
                    f"FULL={100*rt['full_success']:.1f}% | modes={entry[tk]['failure_modes']}",
                    flush=True,
                )
            else:
                sub_s = " ".join(f"{k}={100*v:.1f}%" for k, v in rt.items() if k != "full_success")
                print(
                    f"  [T{args.task_id} {tk} n={entry[tk]['n_episodes']}] "
                    f"FULL={100*rt['full_success']:.1f}% ({sub_s}) | modes={entry[tk]['failure_modes']}",
                    flush=True,
                )
        entry["total_wall_sec"] = round(time.monotonic() - t0, 1)
        report["models"][name] = entry
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False))

        del w
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nALL DIAGNOSTICS SAVED TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
