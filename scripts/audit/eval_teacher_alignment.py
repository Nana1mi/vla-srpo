#!/usr/bin/env python3
"""Phase 0-D & Phase 0-E Controlled Closed-Loop Teacher/Student Alignment Evaluator.

Supports exact single-variable ablations across:
  - Image preprocessing: ours_crop09 | ours_nocrop_lanczos | rlinf_nocrop_bicubic | simplevla_jpeg_crop09 | simplevla_tf_lanczos_crop09
  - Attention causality: bidi | causal
  - Sequence padding: none | rlinf_left128
  - STOP_INDEX(2) token: strip | keep
  - Prompt trailing space: space ("\\nOut: ") | nospace ("\\nOut:")
  - LIBERO settling: wait_steps (10 vs 15), dummy_gripper (-1.0 vs 0.0), max_steps (520 vs 512)
  - Decoding temperature: 0.0 (Greedy), 1.0, 1.6 (top_p=1.0, top_k=-1)
  - Action decode mode: rlinf | ours
  - Strict safety guard: REFUSES any init_id in protected test range [40..49].
"""
import argparse
import gc
import io
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
from PIL import Image
from torchvision.transforms import InterpolationMode
from transformers import AutoTokenizer

LO, HI = 31744, 32000
VOCAB_SIZE = 32000
ACTION_DIM = 7
NUM_CHUNKS = 8
N_ACT = ACTION_DIM * NUM_CHUNKS
STOP_INDEX = 2


def parse_int_list(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def decode_actions(toks: np.ndarray, stats: dict, decode_mode: str) -> np.ndarray:
    bins = np.linspace(-1.0, 1.0, 256)
    bc = (bins[:-1] + bins[1:]) / 2.0
    disc = np.clip(VOCAB_SIZE - toks - 1, 0, len(bc) - 1)
    norm = bc[disc]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    if decode_mode == "rlinf":
        unnorm = np.where(mask, 0.5 * (norm + 1.0) * (high - low + 1e-8) + low, norm)
        env_act = unnorm.copy()
        env_act[..., -1] = np.sign(2.0 * env_act[..., -1] - 1.0) * -1.0
    elif decode_mode == "ours":
        unnorm = np.where(mask, low + 0.5 * (norm + 1.0) * (high - low), norm)
        env_act = unnorm.copy()
        env_act[..., 6] = np.where(env_act[..., 6] > 0.5, -1.0, 1.0)
    else:
        raise ValueError(decode_mode)
    return env_act


class ConfigurableOFTPolicy:
    def __init__(self, model_dir: Path, openvla_code_root: str, device: torch.device):
        t0 = time.monotonic()
        for p in (openvla_code_root, str(model_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        try:
            from openvla.modeling_prismatic import OpenVLAConfig, OpenVLAForActionPrediction
        except ImportError:
            from configuration_prismatic import OpenVLAConfig
            from modeling_prismatic import OpenVLAForActionPrediction
        OpenVLAForActionPrediction._supports_sdpa = True

        self.model_dir = model_dir
        self.device = device
        cfg = OpenVLAConfig.from_pretrained(model_dir)
        ds_path = model_dir / "dataset_statistics.json"
        if ds_path.is_file():
            cfg.norm_stats.update(json.loads(ds_path.read_text()))
        cfg._attn_implementation = "sdpa"

        self.model, self.load_info = OpenVLAForActionPrediction.from_pretrained(
            model_dir,
            config=cfg,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
            low_cpu_mem_usage=False,
        )
        bad_unexp = [k for k in self.load_info["unexpected_keys"] if not k.startswith("value_head.")]
        assert not self.load_info["missing_keys"] and not self.load_info["mismatched_keys"] and not bad_unexp, (
            f"Unexpected load info: {self.load_info}"
        )
        self.model.eval().requires_grad_(False).to(device)
        self.unnorm_key = "libero_10_no_noops" if "libero_10_no_noops" in self.model.norm_stats else "libero_10"
        self.stats = self.model.get_action_stats(self.unnorm_key)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")

        pre = json.loads((model_dir / "preprocessor_config.json").read_text())
        self.norm_params = pre["tvf_normalize_params"]
        self.resize_params = pre["tvf_resize_params"]
        self.crop_params = pre["tvf_crop_params"]
        self.norm_mean = torch.tensor(
            [d["mean"] for d in self.norm_params], device=device, dtype=torch.float32
        ).view(1, 2, 3, 1, 1)
        self.norm_std = torch.tensor(
            [d["std"] for d in self.norm_params], device=device, dtype=torch.float32
        ).view(1, 2, 3, 1, 1)
        lin = torch.linspace(-(0.9 ** 0.5), 0.9 ** 0.5, 224, device=device)
        self.grid = torch.stack(torch.meshgrid(lin, lin, indexing="xy"), -1)[None]
        print(
            f"[Policy] Loaded {model_dir.name} in {time.monotonic()-t0:.1f}s "
            f"(unnorm_key={self.unnorm_key}, value_head_unexp={len(self.load_info['unexpected_keys'])})",
            flush=True,
        )

    def set_causal(self, is_causal: bool):
        for layer in self.model.language_model.model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.is_causal = is_causal

    def preprocess_batch(self, raw_rgbs: list[np.ndarray], mode: str) -> torch.Tensor:
        B = len(raw_rgbs)
        if mode == "rlinf_nocrop_bicubic":
            arr = np.stack([np.ascontiguousarray(r) for r in raw_rgbs], axis=0)
            img = torch.as_tensor(arr, device=self.device).permute(0, 3, 1, 2)  # [B,3,256,256] uint8
            imgs_t = []
            for idx in range(2):
                rp = self.resize_params[idx]
                interp = InterpolationMode.BICUBIC if rp["interpolation"] == 3 else InterpolationMode.BILINEAR
                x = TVF.resize(img, size=rp["size"], interpolation=interp, antialias=rp.get("antialias", True))
                x = TVF.center_crop(x, output_size=self.crop_params[idx]["output_size"])
                x = x.float() / 255.0
                x = TVF.normalize(x, mean=self.norm_params[idx]["mean"], std=self.norm_params[idx]["std"])
                imgs_t.append(x)
            return torch.cat(imgs_t, dim=1).bfloat16()

        if mode == "ours_crop09":
            ims = [np.asarray(Image.fromarray(r).resize((224, 224), Image.Resampling.LANCZOS)) for r in raw_rgbs]
            x = torch.as_tensor(np.stack(ims), device=self.device).float().permute(0, 3, 1, 2)
            crop = F.grid_sample(x, self.grid.expand(B, -1, -1, -1), align_corners=True).round() / 255.0
            return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

        if mode == "ours_nocrop_lanczos":
            ims = [np.asarray(Image.fromarray(r).resize((224, 224), Image.Resampling.LANCZOS)) for r in raw_rgbs]
            x = torch.as_tensor(np.stack(ims), device=self.device).float().permute(0, 3, 1, 2) / 255.0
            return ((x[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

        if mode == "simplevla_jpeg_crop09":
            ims = []
            for r in raw_rgbs:
                buf = io.BytesIO()
                Image.fromarray(r).save(buf, "JPEG", quality=95)
                buf.seek(0)
                ims.append(np.asarray(Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS)))
            x = torch.as_tensor(np.stack(ims), device=self.device).float().permute(0, 3, 1, 2)
            crop = F.grid_sample(x, self.grid.expand(B, -1, -1, -1), align_corners=True).round().clamp(0, 255) / 255.0
            return ((crop[:, None] - self.norm_mean) / self.norm_std).flatten(1, 2).bfloat16()

        raise ValueError(f"Unknown preproc mode: {mode}")

    def encode_prompt(self, instruction: str, padding: str, prompt_space: str):
        suffix = "\nOut: " if prompt_space == "space" else "\nOut:"
        text = f"In: What action should the robot take to {instruction.lower()}?{suffix}"
        if padding == "rlinf_left128":
            enc = self.tokenizer(text, return_tensors="pt", padding="max_length", max_length=128)
            ids = enc["input_ids"].clone()
            mask = enc["attention_mask"].clone()
            first_nz = torch.argmax(mask, dim=1).unsqueeze(1)
            assert int(ids.gather(1, first_nz).item()) == self.tokenizer.bos_token_id
            assert int(ids[0, -1].item()) == 29871
            ids.scatter_(1, first_nz, self.tokenizer.pad_token_id)
            mask.scatter_(1, first_nz, 0)
            ids[:, 0] = self.tokenizer.bos_token_id
            mask[:, 0] = 1
            return ids.to(self.device, dtype=torch.long), mask.to(self.device, dtype=torch.long)
        elif padding == "none":
            ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device, dtype=torch.long)
            if int(ids[0, -1].item()) != 29871:
                ids = torch.cat([ids, ids.new_tensor([[29871]])], dim=1)
            mask = torch.ones_like(ids, dtype=torch.long)
            return ids, mask
        raise ValueError(padding)

    @torch.inference_mode()
    def act_chunk_batch(
        self,
        raw_rgbs: list[np.ndarray],
        p_ids_1: torch.Tensor,
        p_mask_1: torch.Tensor,
        cfg: dict,
        rng: np.random.Generator,
    ) -> np.ndarray:
        B = len(raw_rgbs)
        pix = self.preprocess_batch(raw_rgbs, cfg["preproc"])
        p_ids = p_ids_1.expand(B, -1)
        p_mask = p_mask_1.expand(B, -1)
        n_prompt_tokens = p_ids.shape[-1] - 1

        ph = torch.ones((B, N_ACT), device=self.device, dtype=p_ids.dtype)
        stop = torch.full((B, 1), STOP_INDEX, device=self.device, dtype=p_ids.dtype)
        full_ids = torch.cat([p_ids, ph, stop], dim=1)
        full_mask = torch.cat([p_mask, torch.ones((B, N_ACT + 1), device=self.device, dtype=p_mask.dtype)], dim=1)

        keep_stop = cfg["stop_token"] == "keep"
        if not keep_stop:
            full_ids = full_ids[:, :-1]
            full_mask = full_mask[:, :-1]

        lm = self.model.language_model
        text_emb = lm.model.embed_tokens(full_ids)
        act_mask = torch.zeros_like(full_ids, dtype=torch.bool)
        if keep_stop:
            act_mask[:, -(N_ACT + 1) : -1] = True
        else:
            act_mask[:, -N_ACT:] = True
        text_emb = text_emb * (~act_mask.unsqueeze(-1))

        vision_emb = self.model.projector(self.model.vision_backbone(pix))
        n_patches = vision_emb.shape[1]
        mm_emb = torch.cat([text_emb[:, :1], vision_emb, text_emb[:, 1:]], dim=1)
        patch_mask = torch.ones((B, n_patches), device=self.device, dtype=full_mask.dtype)
        mm_mask_2d = torch.cat([full_mask[:, :1], patch_mask, full_mask[:, 1:]], dim=1)
        pos_ids = (mm_mask_2d.cumsum(dim=1) - 1).clamp_min(0)
        S = mm_emb.shape[1]

        import transformers as _tf
        _tf_ver = tuple(int(x) for x in _tf.__version__.split(".")[:2])
        if _tf_ver < (4, 43):
            if cfg["attn"] == "causal":
                self.set_causal(True)
                attn_4d = torch.tril(torch.ones((S, S), device=self.device, dtype=mm_emb.dtype))[None, None].expand(B, 1, S, S).clone()
                attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], 0.0)
            else:
                self.set_causal(False)
                attn_4d = torch.ones((B, 1, S, S), device=self.device, dtype=mm_emb.dtype)
                attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], 0.0)
        else:
            min_val = torch.finfo(mm_emb.dtype).min
            if cfg["attn"] == "causal":
                self.set_causal(True)
                tri = torch.triu(torch.full((S, S), min_val, device=self.device, dtype=mm_emb.dtype), diagonal=1)
                attn_4d = tri[None, None, :, :].expand(B, 1, S, S).clone()
                attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], min_val)
            else:
                self.set_causal(False)
                attn_4d = torch.zeros((B, 1, S, S), device=self.device, dtype=mm_emb.dtype)
                attn_4d = attn_4d.masked_fill((mm_mask_2d == 0)[:, None, None, :], min_val)

        out = lm.model(
            inputs_embeds=mm_emb,
            attention_mask=attn_4d,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        )
        start = n_patches + n_prompt_tokens
        act_hidden = out.last_hidden_state[:, start : start + N_ACT, :]
        logits = lm.lm_head(act_hidden).float()[:, :, LO:HI].view(B, NUM_CHUNKS, ACTION_DIM, 256)

        temp = float(cfg["temp"])
        if temp == 0.0:
            idx = logits.argmax(dim=-1)
        else:
            probs = (logits / temp).softmax(dim=-1).reshape(-1, 256)
            u = torch.as_tensor(rng.random(probs.shape[0]), device=self.device, dtype=torch.float32)[:, None]
            idx = (probs.cumsum(-1) < u).sum(-1).clamp_max(255).view(B, NUM_CHUNKS, ACTION_DIM)
        toks = (idx + LO).cpu().numpy()
        return decode_actions(toks.reshape(-1, ACTION_DIM), self.stats, cfg["decode_mode"]).reshape(
            B, NUM_CHUNKS, ACTION_DIM
        )


def _mp_env_worker(conn, bddl: str, wait_steps: int, dummy: list[float], max_steps: int):
    """Dedicated CPU/EGL MuJoCo worker process (no torch CUDA context)."""
    from libero.libero.envs import OffScreenRenderEnv

    env = None
    try:
        while True:
            cmd = conn.recv()
            if cmd is None:
                break
            op = cmd[0]
            if op == "reset":
                init_state = cmd[1]
                if env is not None:
                    env.close()
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                env.seed(0)
                env.reset()
                o = env.set_init_state(init_state)
                for _ in range(wait_steps):
                    o, _, _, _ = env.step(dummy)
                conn.send(o["agentview_image"][::-1, ::-1].copy())
            elif op == "step_chunk":
                act_chunk, cur_steps = cmd[1], cmd[2]
                done = False
                ok = 0
                fail_reason = ""
                steps = cur_steps
                o = None
                for k in range(len(act_chunk)):
                    o, _, d_env, _ = env.step(act_chunk[k].tolist())
                    steps += 1
                    if env.check_success():
                        ok = 1
                        done = True
                        fail_reason = "success"
                        break
                    elif steps >= max_steps:
                        done = True
                        fail_reason = "timeout"
                        break
                    elif d_env:
                        done = True
                        fail_reason = "env_done_fail"
                        break
                rgb = None if done else o["agentview_image"][::-1, ::-1].copy()
                conn.send((rgb, ok, done, steps, fail_reason))
    finally:
        if env is not None:
            env.close()
        conn.close()


def run_eval_config(
    policy: ConfigurableOFTPolicy,
    run_cfg: dict,
    tasks: list[int],
    init_ids: list[int],
    batch_size: int,
    out_jsonl: Path,
    use_mp: bool = False,
    resume: bool = False,
) -> dict:
    # STRICT TEST SET GUARD
    forbidden = [iid for iid in init_ids if 40 <= iid <= 49]
    assert not forbidden, f"FORBIDDEN: Protected test inits [40..49] requested: {forbidden}"

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    _orig_load = torch.load
    def _compat_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return _orig_load(*a, **kw)

    t_start = time.monotonic()
    records = []
    done_keys = set()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if resume and out_jsonl.is_file():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            if r.get("run_name") == run_cfg["name"]:
                records.append(r)
                done_keys.add((int(r["task_id"]), int(r["init_id"])))
        if done_keys:
            print(f"  [RESUME] {run_cfg['name']}: loaded {len(done_keys)} existing episodes from {out_jsonl.name}", flush=True)
    ctx = mp.get_context("spawn") if use_mp else None

    mode = "a" if (resume and done_keys) else "w"
    with out_jsonl.open(mode, encoding="utf-8") as fout:
        for tid in tasks:
            todo_inits = [iid for iid in init_ids if (tid, iid) not in done_keys]
            if not todo_inits:
                tr = [r for r in records if int(r["task_id"]) == tid]
                t_ok = sum(int(r["ok"]) for r in tr)
                print(f"  [{run_cfg['name']}] T{tid}: RESUMED {t_ok}/{len(tr)} ({100.0*t_ok/max(1,len(tr)):.1f}%)", flush=True)
                continue
            task = suite.get_task(tid)
            torch.load = _compat_load
            try:
                all_inits = suite.get_task_init_states(tid)
            finally:
                torch.load = _orig_load
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            p_ids, p_mask = policy.encode_prompt(task.language, run_cfg["padding"], run_cfg["prompt_space"])
            rng = np.random.default_rng(int(run_cfg["seed"]) + tid * 1000)
            t_task = time.monotonic()
            task_recs = [r for r in records if int(r["task_id"]) == tid]
            dummy = [0.0] * 6 + [float(run_cfg["dummy_gripper"])]
            max_steps = int(run_cfg["max_steps"])
            wait_steps = int(run_cfg["wait_steps"])

            if use_mp:
                n_w = min(batch_size, len(init_ids))
                procs, conns = [], []
                for _ in range(n_w):
                    p_conn, c_conn = ctx.Pipe()
                    p = ctx.Process(target=_mp_env_worker, args=(c_conn, bddl, wait_steps, dummy, max_steps))
                    p.start()
                    c_conn.close()
                    procs.append(p)
                    conns.append(p_conn)
                try:
                    for start_i in range(0, len(init_ids), batch_size):
                        chunk_inits = init_ids[start_i : start_i + batch_size]
                        B = len(chunk_inits)
                        t_batch = time.monotonic()
                        for i, iid in enumerate(chunk_inits):
                            conns[i].send(("reset", all_inits[iid]))
                        rgbs = [conns[i].recv() for i in range(B)]
                        done = [False] * B
                        ok = [0] * B
                        steps = [0] * B
                        fail_reason = [""] * B

                        while not all(done):
                            active = [i for i in range(B) if not done[i]]
                            raw_rgbs = [rgbs[i] for i in active]
                            act_chunks = policy.act_chunk_batch(raw_rgbs, p_ids, p_mask, run_cfg, rng)
                            for loc_i, env_i in enumerate(active):
                                conns[env_i].send(("step_chunk", act_chunks[loc_i], steps[env_i]))
                            for env_i in active:
                                rgb_new, ok_i, done_i, steps_i, fr_i = conns[env_i].recv()
                                rgbs[env_i] = rgb_new
                                ok[env_i] = ok_i
                                done[env_i] = done_i
                                steps[env_i] = steps_i
                                if done_i:
                                    fail_reason[env_i] = fr_i

                        b_wall = time.monotonic() - t_batch
                        for i, iid in enumerate(chunk_inits):
                            rec = {
                                "run_name": run_cfg["name"],
                                "model": policy.model_dir.name,
                                "task_id": tid,
                                "task_name": task.name,
                                "init_id": iid,
                                "ok": int(ok[i]),
                                "steps": int(steps[i]),
                                "fail_reason": fail_reason[i],
                                "batch_wall_sec": round(b_wall, 2),
                            }
                            task_recs.append(rec)
                            records.append(rec)
                            fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                finally:
                    for c in conns:
                        try:
                            c.send(None)
                        except Exception:
                            pass
                        c.close()
                    for p in procs:
                        p.join(timeout=15)
                        if p.is_alive():
                            p.terminate()
            else:
                for start_i in range(0, len(todo_inits), batch_size):
                    chunk_inits = todo_inits[start_i : start_i + batch_size]
                    envs, obs_list = [], []
                    for iid in chunk_inits:
                        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                        env.seed(0)
                        env.reset()
                        o = env.set_init_state(all_inits[iid])
                        for _ in range(wait_steps):
                            o, _, _, _ = env.step(dummy)
                        envs.append(env)
                        obs_list.append(o)

                    B = len(envs)
                    done = [False] * B
                    ok = [0] * B
                    steps = [0] * B
                    fail_reason = [""] * B
                    t_batch = time.monotonic()

                    try:
                        while not all(done):
                            active = [i for i in range(B) if not done[i]]
                            raw_rgbs = [obs_list[i]["agentview_image"][::-1, ::-1].copy() for i in active]
                            act_chunks = policy.act_chunk_batch(raw_rgbs, p_ids, p_mask, run_cfg, rng)
                            for loc_i, env_i in enumerate(active):
                                for k in range(NUM_CHUNKS):
                                    if done[env_i]:
                                        break
                                    o, _, d_env, _ = envs[env_i].step(act_chunks[loc_i, k].tolist())
                                    obs_list[env_i] = o
                                    steps[env_i] += 1
                                    if envs[env_i].check_success():
                                        ok[env_i] = 1
                                        done[env_i] = True
                                        fail_reason[env_i] = "success"
                                    elif steps[env_i] >= max_steps:
                                        done[env_i] = True
                                        fail_reason[env_i] = "timeout"
                                    elif d_env:
                                        done[env_i] = True
                                        fail_reason[env_i] = "env_done_fail"
                    finally:
                        for e in envs:
                            try:
                                e.close()
                            except Exception:
                                pass
                        del envs, obs_list
                        gc.collect()

                    b_wall = time.monotonic() - t_batch
                    for i, iid in enumerate(chunk_inits):
                        rec = {
                            "run_name": run_cfg["name"],
                            "model": policy.model_dir.name,
                            "task_id": tid,
                            "task_name": task.name,
                            "init_id": iid,
                            "ok": int(ok[i]),
                            "steps": int(steps[i]),
                            "fail_reason": fail_reason[i],
                            "batch_wall_sec": round(b_wall, 2),
                        }
                        task_recs.append(rec)
                        records.append(rec)
                        fout.write(json.dumps(rec) + "\n")
                    fout.flush()

            t_ok = sum(r["ok"] for r in task_recs)
            print(
                f"  [{run_cfg['name']}] T{tid}: {t_ok}/{len(task_recs)} ({100.0*t_ok/len(task_recs):.1f}%) "
                f"avg_steps={np.mean([r['steps'] for r in task_recs]):.1f} ({time.monotonic()-t_task:.1f}s)",
                flush=True,
            )

    per_task = {}
    for tid in tasks:
        tr = [r for r in records if r["task_id"] == tid]
        per_task[f"T{tid}"] = {
            "ok": int(sum(r["ok"] for r in tr)),
            "n": len(tr),
            "sr": float(np.mean([r["ok"] for r in tr])),
            "mean_steps": float(np.mean([r["steps"] for r in tr])),
            "mean_succ_steps": float(np.mean([r["steps"] for r in tr if r["ok"]])) if any(r["ok"] for r in tr) else None,
            "by_init": {str(r["init_id"]): {"ok": r["ok"], "steps": r["steps"], "reason": r["fail_reason"]} for r in tr},
        }
    total_ok = int(sum(r["ok"] for r in records))
    total_n = len(records)
    summary = {
        "run_name": run_cfg["name"],
        "model_dir": str(policy.model_dir),
        "config": run_cfg,
        "tasks": tasks,
        "init_ids": init_ids,
        "total_ok": total_ok,
        "total_n": total_n,
        "overall_sr": float(total_ok / max(1, total_n)),
        "macro_sr": float(np.mean([per_task[f"T{tid}"]["sr"] for tid in tasks])),
        "wall_sec": round(time.monotonic() - t_start, 1),
        "per_task": per_task,
    }
    print(
        f"==> DONE [{run_cfg['name']}] {total_ok}/{total_n} = {100.0*summary['overall_sr']:.2f}% "
        f"(wall={summary['wall_sec']:.1f}s)",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--openvla-code-root", default="/home/sunjz/srpo_oft/work")
    ap.add_argument("--config-json", required=True, help="JSON file with list of run_cfg dicts")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--inits", default="0-4")
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--summary-name", required=True)
    ap.add_argument("--mp-envs", action="store_true", help="Run parallel MuJoCo env subprocesses per batch")
    ap.add_argument("--resume", action="store_true", help="Resume skipping already logged (task_id, init_id) pairs")
    args = ap.parse_args()

    tasks = parse_int_list(args.tasks)
    init_ids = parse_int_list(args.inits)
    forbidden = [iid for iid in init_ids if 40 <= iid <= 49]
    assert not forbidden, f"FORBIDDEN test inits [40..49]: {forbidden}"

    run_cfgs = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    (out_dir / "episode_logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)

    policy = ConfigurableOFTPolicy(Path(args.model_dir), args.openvla_code_root, torch.device("cuda"))
    results = []
    for rc in run_cfgs:
        print(f"\n=== STARTING {rc['name']} | {rc} ===", flush=True)
        out_jsonl = out_dir / "episode_logs" / f"{rc['name']}.jsonl"
        res = run_eval_config(policy, rc, tasks, init_ids, args.batch_size, out_jsonl, use_mp=args.mp_envs, resume=args.resume)
        results.append(res)
        # Incremental save after every config!
        (out_dir / f"{args.summary_name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
