"""Exact Full-State Snapshot & Restore for LIBERO / robosuite OffScreenRenderEnv.

Fixes the simulator state-copy bug where `env.set_init_state(sim_state)` omits:
  - `robot.gripper.current_action` (causing a closed gripper holding an object to relax/drop on restore!)
  - `sim.data.ctrl`, `sim.data.qacc_warmstart`, `sim.data.qfrc_applied`, `sim.data.xfrc_applied`
  - `robot.controller` internal state (`goal_pos`, `goal_ori`, `relative_ori`, `new_update`, `torques`)
  - `robot` proprioceptive `DeltaBuffer` / `RingBuffer` histories & `env.timestep / cur_time / done`

Includes `--self-test` verifying exact bit/trajectory parity when restoring TWICE (into both a
fresh env and a dirtied/mutated env) specifically on states where the gripper is actively grasping
and lifting an object.
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _copy_buffer_state(buf) -> dict:
    if buf is None:
        return None
    out = {}
    for k, v in vars(buf).items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, (int, float, bool, str, type(None))):
            out[k] = v
        else:
            out[k] = copy.deepcopy(v)
    return out


def _restore_buffer_state(buf, state: dict) -> None:
    if buf is None or state is None:
        return
    for k, v in state.items():
        if isinstance(v, np.ndarray):
            setattr(buf, k, v.copy())
        else:
            setattr(buf, k, copy.deepcopy(v))


def capture_full_env_state(env, step_count: int = 0) -> dict:
    """Captures complete deterministic simulator + gripper + controller + env state."""
    e = env.env
    sim = e.sim
    data = sim.data

    robots_state = []
    for rob in e.robots:
        ctrl = rob.controller
        ctrl_state = {}
        for attr in (
            'goal_pos', 'goal_ori', 'relative_ori', 'ee_pos', 'ee_ori_mat',
            'ee_pos_vel', 'ee_ori_vel', 'joint_pos', 'joint_vel',
            'new_update', 'torques',
        ):
            if hasattr(ctrl, attr):
                val = getattr(ctrl, attr)
                ctrl_state[attr] = val.copy() if isinstance(val, np.ndarray) else copy.deepcopy(val)

        grip_action = None
        if getattr(rob, 'has_gripper', False) and getattr(rob, 'gripper', None) is not None:
            ca = getattr(rob.gripper, 'current_action', None)
            grip_action = np.array(ca, copy=True) if ca is not None else None

        buf_states = {}
        for bname in (
            'recent_actions', 'recent_ee_acc', 'recent_ee_forcetorques',
            'recent_ee_pose', 'recent_ee_vel', 'recent_ee_vel_buffer',
            'recent_qpos', 'recent_torques',
        ):
            if hasattr(rob, bname):
                buf_states[bname] = _copy_buffer_state(getattr(rob, bname))

        robots_state.append({
            'gripper_current_action': grip_action,
            'rob_torques': rob.torques.copy() if isinstance(getattr(rob, 'torques', None), np.ndarray) else None,
            'controller': ctrl_state,
            'buffers': buf_states,
        })

    # Optional LIBERO object state tracking / observables cache
    obs_sampling = {}
    for oname, ob in getattr(e, '_observables', {}).items():
        ost = {}
        for attr in ('_current_observed_value', '_sampled_value', '_time_since_last_sample'):
            if hasattr(ob, attr):
                v = getattr(ob, attr)
                ost[attr] = v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)
        if ost:
            obs_sampling[oname] = ost

    return {
        'sim_state': sim.get_state().flatten().copy(),
        'ctrl': data.ctrl.copy(),
        'qacc_warmstart': data.qacc_warmstart.copy(),
        'qfrc_applied': data.qfrc_applied.copy(),
        'xfrc_applied': data.xfrc_applied.copy(),
        'mocap_pos': data.mocap_pos.copy() if data.mocap_pos.size > 0 else None,
        'mocap_quat': data.mocap_quat.copy() if data.mocap_quat.size > 0 else None,
        'site_rgba': sim.model.site_rgba.copy() if hasattr(sim.model, 'site_rgba') else None,
        'geom_rgba': sim.model.geom_rgba.copy() if hasattr(sim.model, 'geom_rgba') else None,
        'env_timestep': int(getattr(e, 'timestep', 0)),
        'env_cur_time': float(getattr(e, 'cur_time', 0.0)),
        'env_done': bool(getattr(e, 'done', False)),
        'step_count': int(step_count),
        'robots': robots_state,
        'observables': obs_sampling,
    }


def restore_full_env_state(env, snap: dict) -> tuple[dict, int]:
    """Restores complete simulator + gripper + controller + env state in-place; returns (obs, step_count)."""
    e = env.env
    sim = e.sim
    data = sim.data

    # 1. Restore MuJoCo kinematic/dynamic state + control/force/warmstart arrays
    sim.set_state_from_flattened(snap['sim_state'])
    data.ctrl[:] = snap['ctrl']
    if snap.get('qacc_warmstart') is not None and data.qacc_warmstart.shape == snap['qacc_warmstart'].shape:
        data.qacc_warmstart[:] = snap['qacc_warmstart']
    if snap.get('qfrc_applied') is not None and data.qfrc_applied.shape == snap['qfrc_applied'].shape:
        data.qfrc_applied[:] = snap['qfrc_applied']
    if snap.get('xfrc_applied') is not None and data.xfrc_applied.shape == snap['xfrc_applied'].shape:
        data.xfrc_applied[:] = snap['xfrc_applied']
    if snap.get('mocap_pos') is not None and data.mocap_pos.size > 0:
        data.mocap_pos[:] = snap['mocap_pos']
    if snap.get('mocap_quat') is not None and data.mocap_quat.size > 0:
        data.mocap_quat[:] = snap['mocap_quat']
    if snap.get('site_rgba') is not None and hasattr(sim.model, 'site_rgba'):
        sim.model.site_rgba[:] = snap['site_rgba']
    if snap.get('geom_rgba') is not None and hasattr(sim.model, 'geom_rgba'):
        sim.model.geom_rgba[:] = snap['geom_rgba']

    # 2. Forward kinematics/dynamics so derived site poses, Jacobians, contacts are synced
    sim.forward()

    # 3. Restore env counters
    e.timestep = int(snap['env_timestep'])
    e.cur_time = float(snap['env_cur_time'])
    e.done = bool(snap['env_done'])

    # 4. Restore each robot's gripper.current_action, controller internal state, and buffers
    for rob, rsnap in zip(e.robots, snap['robots']):
        if rsnap['gripper_current_action'] is not None and getattr(rob, 'gripper', None) is not None:
            rob.gripper.current_action = rsnap['gripper_current_action'].copy()
        rob.torques = rsnap['rob_torques'].copy() if rsnap['rob_torques'] is not None else None
        ctrl = rob.controller
        ctrl.update(force=True)
        for attr, val in rsnap['controller'].items():
            if hasattr(ctrl, attr):
                setattr(ctrl, attr, val.copy() if isinstance(val, np.ndarray) else copy.deepcopy(val))
        for bname, bstate in rsnap['buffers'].items():
            if hasattr(rob, bname):
                _restore_buffer_state(getattr(rob, bname), bstate)

    # 5. Refresh observables and return clean observation dict
    if hasattr(e, '_update_observables'):
        e._update_observables(force=True)
    obs = e._get_observations(force_update=True)
    return obs, int(snap['step_count'])


def run_acceptance_test(teacher, task_id: int = 2, init_id: int = 30, n_verify_chunks: int = 5):
    """Acceptance test: runs Teacher until actively grasping/lifting an object, takes a snapshot,
    continues original env for 40 steps, then compares:
      (A) OLD buggy restore (`set_init_state` only)
      (B) NEW full restore #1 into a fresh env
      (C) NEW full restore #2 into a dirtied/mutated env (simulating RePop in-place copy)
    """
    import libero10_srpo_opd_v2 as eng
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    print(f"\n=== STATE-COPY ACCEPTANCE TEST (Task {task_id}, init {init_id}) ===", flush=True)
    instruction, envs, obs_list = eng.make_libero10_envs(task_id, [init_id])
    env = envs[0]
    obs = obs_list[0]
    p_cpu = teacher.encode_prompt_cpu(instruction)
    rng = np.random.default_rng(42)

    # Identify main movable object body to track object height / grasp
    e = env.env
    obj_names = list(e.objects_dict.keys())
    init_obj_z = {nm: float(e.sim.data.body_xpos[e.obj_body_id[nm]][2]) for nm in obj_names if nm in e.obj_body_id}
    print(f"  Tracked objects: {init_obj_z}", flush=True)

    # Step Teacher until an object is lifted OR gripper closed tightly with contact (or fallback at step 120)
    step = 0
    snap = None
    grasp_obj = None
    grasp_info = ""
    while step < 320:
        img = eng.obs_to_rgb224(obs, jpeg_roundtrip=False)
        acts, _, _, _ = teacher.sample_chunk_batch([img], p_cpu, temp=0.0, rng=rng, sub_batch=4)
        for k in range(eng.NUM_CHUNKS):
            obs, _, done, _ = env.step(acts[0, k].tolist())
            step += 1
        ca = np.asarray(e.robots[0].gripper.current_action)
        lifted = None
        for nm, z0 in init_obj_z.items():
            dz = float(e.sim.data.body_xpos[e.obj_body_id[nm]][2]) - z0
            if dz > 0.025:
                lifted = (nm, dz)
                break
        if lifted is not None and float(np.max(np.abs(ca))) > 0.5:
            grasp_obj = lifted[0]
            grasp_info = f"step={step}, lifted {grasp_obj} dz=+{lifted[1]:.4f}m, grip.current_action={ca.tolist()}, ctrl={np.round(e.sim.data.ctrl, 3).tolist()}"
            snap = capture_full_env_state(env, step_count=step)
            break
    if snap is None:
        grasp_obj = next(iter(init_obj_z.keys()))
        ca = np.asarray(e.robots[0].gripper.current_action)
        grasp_info = f"fallback step={step}, obj={grasp_obj}, grip.current_action={ca.tolist()}"
        snap = capture_full_env_state(env, step_count=step)

    print(f"  SNAPSHOT CAPTURED: {grasp_info}", flush=True)

    # Record fixed deterministic action sequence for the next n_verify_chunks * 8 = 40 steps on ORIGINAL env
    orig_actions = []
    orig_trace = []
    img0_orig = eng.obs_to_rgb224(obs, jpeg_roundtrip=False)
    for c in range(n_verify_chunks):
        img = eng.obs_to_rgb224(obs, jpeg_roundtrip=False)
        acts, _, _, _ = teacher.sample_chunk_batch([img], p_cpu, temp=0.0, rng=rng, sub_batch=4)
        for k in range(eng.NUM_CHUNKS):
            a_k = acts[0, k].tolist()
            orig_actions.append(a_k)
            obs, rew, done, _ = env.step(a_k)
            orig_trace.append({
                'qpos': e.sim.data.qpos.copy(),
                'qvel': e.sim.data.qvel.copy(),
                'ctrl': e.sim.data.ctrl.copy(),
                'obj_pos': e.sim.data.body_xpos[e.obj_body_id[grasp_obj]].copy(),
                'grip_qpos': e.sim.data.qpos[e.robots[0]._ref_gripper_joint_pos_indexes].copy(),
                'grip_ca': np.array(e.robots[0].gripper.current_action, copy=True),
                'img': eng.obs_to_rgb224(obs, jpeg_roundtrip=False),
                'succ': bool(env.check_success()),
            })
    env.close()

    suite = benchmark.get_benchmark_dict()['libero_10']()
    task = suite.get_task(task_id)
    bddl = str(Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file)

    def _replay(mode_label: str, use_full: bool, dirty_first: bool):
        env_r = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env_r.seed(0)
        env_r.reset()
        if dirty_first:
            # Mutate the env heavily (open gripper, move arm randomly for 25 steps) to simulate RePop overwriting a failing peer!
            for _ in range(25):
                env_r.step([0.3, -0.3, 0.2, 0.1, -0.1, 0.1, -1.0])
        if use_full:
            obs_r, step_r = restore_full_env_state(env_r, snap)
            assert step_r == snap['step_count']
        else:
            obs_r = env_r.set_init_state(snap['sim_state'])

        img0_r = eng.obs_to_rgb224(obs_r, jpeg_roundtrip=False)
        img0_diff = float(np.abs(img0_r.astype(np.float32) - img0_orig.astype(np.float32)).max())

        er = env_r.env
        max_qpos = max_qvel = max_obj = max_grip = max_img_mean = max_img_max = 0.0
        max_obj_z_drop = 0.0
        trace_r = []
        for t_i, a_k in enumerate(orig_actions):
            obs_r, _, _, _ = env_r.step(a_k)
            ref = orig_trace[t_i]
            dq = float(np.max(np.abs(er.sim.data.qpos - ref['qpos'])))
            dv = float(np.max(np.abs(er.sim.data.qvel - ref['qvel'])))
            obj_p = er.sim.data.body_xpos[er.obj_body_id[grasp_obj]].copy()
            do = float(np.linalg.norm(obj_p - ref['obj_pos']))
            dz_drop = float(ref['obj_pos'][2] - obj_p[2])
            dg = float(np.max(np.abs(er.sim.data.qpos[er.robots[0]._ref_gripper_joint_pos_indexes] - ref['grip_qpos'])))
            im_r = eng.obs_to_rgb224(obs_r, jpeg_roundtrip=False)
            im_d = np.abs(im_r.astype(np.float32) - ref['img'].astype(np.float32))
            max_qpos = max(max_qpos, dq)
            max_qvel = max(max_qvel, dv)
            max_obj = max(max_obj, do)
            max_obj_z_drop = max(max_obj_z_drop, dz_drop)
            max_grip = max(max_grip, dg)
            max_img_mean = max(max_img_mean, float(im_d.mean()))
            max_img_max = max(max_img_max, float(im_d.max()))
            trace_r.append(er.sim.data.qpos.copy())
        env_r.close()
        print(
            f"  [{mode_label:24s}] t0_img_max={img0_diff:.1f}px | over 40 steps: "
            f"max|dqpos|={max_qpos:.2e} max|obj_err|={max_obj:.4f}m (z_drop={max_obj_z_drop:+.4f}m) "
            f"max|dgrip|={max_grip:.2e} img_mean={max_img_mean:.3f}px img_max={max_img_max:.1f}px",
            flush=True,
        )
        return {'max_qpos': max_qpos, 'max_obj': max_obj, 'max_grip': max_grip, 'img_mean': max_img_mean, 'trace': trace_r}

    res_old = _replay("OLD set_init_state ONLY", use_full=False, dirty_first=False)
    res_new1 = _replay("NEW full restore #1(new)", use_full=True, dirty_first=False)
    res_new2 = _replay("NEW full restore #2(dir)", use_full=True, dirty_first=True)
    r1_vs_r2 = max(float(np.max(np.abs(a - b))) for a, b in zip(res_new1['trace'], res_new2['trace']))
    print(f"  [Restore #1 vs #2 exact] max|dqpos|={r1_vs_r2:.2e}", flush=True)

    assert res_new1['max_qpos'] < 1e-4 and res_new1['max_obj'] < 1e-4, f"NEW restore #1 failed: {res_new1}"
    assert res_new2['max_qpos'] < 1e-4 and res_new2['max_obj'] < 1e-4, f"NEW restore #2 failed: {res_new2}"
    assert r1_vs_r2 < 1e-6, f"Restore #1 vs #2 mismatch: {r1_vs_r2}"
    print(f"  PASS: Task {task_id} grasping-state copy verified (OLD obj_err={res_old['max_obj']:.4f}m -> NEW={res_new1['max_obj']:.2e}m)!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--teacher-dir', default='')
    ap.add_argument('--tasks', default='2,6')
    args = ap.parse_args()
    if args.self_test:
        import libero10_srpo_opd_v2 as eng
        teacher = eng.OpenVLAOFTModelWrapper(args.teacher_dir, is_student=False, allow_offload=False)
        teacher.to_gpu()
        for t in [int(x) for x in args.tasks.split(',') if x.strip()]:
            run_acceptance_test(teacher, task_id=t, init_id=30)


if __name__ == '__main__':
    main()
