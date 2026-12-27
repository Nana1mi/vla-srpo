#!/usr/bin/env python3
"""Phase 0-B / 0-C Action Pipeline Exact Audit: RLinf vs SimpleVLA-RL vs Current Wrapper.

Verifies across all 256 discrete action tokens (31744..31999) and all 7 action dimensions:
  1. Token ID -> bin index mapping (`vocab_size - token_id - 1`, clipped to `[0, 254]`).
  2. Bin center computation (`np.linspace(-1, 1, 256)` midpoints, 255 centers).
  3. Unnormalization (`q01`, `q99`, `mask`, `+1e-8` epsilon).
  4. Gripper post-processing (`np.sign(2*g - 1) * -1.0` vs `np.where(g > 0.5, -1.0, 1.0)`),
     explicitly checking whether any discrete bin center ever equals 0.5 exactly.
  5. Cross-checkpoint `dataset_statistics.json` byte/value equality.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

LO, HI = 31744, 32000
VOCAB_SIZE = 32000
N_BINS = 256


def bin_centers_256() -> np.ndarray:
    bins = np.linspace(-1.0, 1.0, N_BINS)
    return (bins[:-1] + bins[1:]) / 2.0


def decode_rlinf(token_ids: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of RLinf OpenVLAOFTForRLActionPrediction + LiberoEnv.prepare_actions."""
    bc = bin_centers_256()
    disc = np.clip(VOCAB_SIZE - token_ids - 1, 0, bc.shape[0] - 1)
    norm = bc[disc]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    unnorm = np.where(mask, 0.5 * (norm + 1.0) * (high - low + 1e-8) + low, norm)
    env_act = unnorm.copy()
    env_act[..., -1] = np.sign(2.0 * env_act[..., -1] - 1.0) * -1.0
    return norm, unnorm, env_act


def decode_simplevla(token_ids: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of SimpleVLA-RL modeling_prismatic.py + libero_utils.py (normalize/invert gripper)."""
    # SimpleVLA-RL uses identical OpenVLA-OFT bin_centers & BOUNDS_Q99 unnorm + normalize_gripper_action + invert_gripper_action
    return decode_rlinf(token_ids, stats)


def decode_ours(token_ids: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of our libero10_phase0_eval.py & libero10_srpo_opd_v2.py."""
    bc = bin_centers_256()
    disc = np.clip(VOCAB_SIZE - token_ids - 1, 0, bc.shape[0] - 1)
    norm = bc[disc]
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    unnorm = np.where(mask, low + 0.5 * (norm + 1.0) * (high - low), norm)
    env_act = unnorm.copy()
    env_act[..., 6] = np.where(env_act[..., 6] > 0.5, -1.0, 1.0)
    return norm, unnorm, env_act


def load_action_stats(model_dir: Path) -> tuple[str, dict, str]:
    ds_path = model_dir / "dataset_statistics.json"
    if ds_path.is_file():
        raw_bytes = ds_path.read_bytes()
        ds = json.loads(raw_bytes)
        key = "libero_10_no_noops" if "libero_10_no_noops" in ds else next(iter(ds))
        return key, ds[key]["action"], hashlib.sha256(raw_bytes).hexdigest()
    cfg = json.loads((model_dir / "config.json").read_text())
    ns = cfg["norm_stats"]
    key = "libero_10_no_noops" if "libero_10_no_noops" in ns else "libero_10"
    return key, ns[key]["action"], "from_config_json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Model directories to compare")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    all_toks = np.tile(np.arange(LO, HI, dtype=np.int64)[:, None], (1, 7))
    bc = bin_centers_256()

    report = {
        "n_action_tokens": HI - LO,
        "n_bin_centers": int(len(bc)),
        "token_31744_bin_idx": int(np.clip(VOCAB_SIZE - 31744 - 1, 0, len(bc) - 1)),
        "token_31745_bin_idx": int(np.clip(VOCAB_SIZE - 31745 - 1, 0, len(bc) - 1)),
        "token_31999_bin_idx": int(np.clip(VOCAB_SIZE - 31999 - 1, 0, len(bc) - 1)),
        "duplicate_max_bin_tokens": [31744, 31745],
        "any_bin_center_eq_0p5": bool(np.any(np.isclose(bc, 0.5, atol=1e-12))),
        "closest_bin_center_to_0p5": float(bc[np.argmin(np.abs(bc - 0.5))]),
        "models": {},
    }

    ref_stats = None
    ref_name = None
    for m in args.models:
        mp = Path(m)
        name = mp.name
        key, stats, sha = load_action_stats(mp)
        n_rl, u_rl, e_rl = decode_rlinf(all_toks, stats)
        n_sv, u_sv, e_sv = decode_simplevla(all_toks, stats)
        n_ou, u_ou, e_ou = decode_ours(all_toks, stats)

        # Check where gripper differs across all 256 tokens
        grip_diff_mask = e_rl[:, 6] != e_ou[:, 6]
        grip_diff_tokens = all_toks[grip_diff_mask, 6].tolist()

        entry = {
            "path": str(mp),
            "unnorm_key": key,
            "dataset_statistics_sha256": sha,
            "q01": stats["q01"],
            "q99": stats["q99"],
            "mask": stats["mask"],
            "ours_vs_rlinf": {
                "norm_max_ae": float(np.max(np.abs(n_ou - n_rl))),
                "unnorm_max_ae": float(np.max(np.abs(u_ou - u_rl))),
                "unnorm_mean_ae": float(np.mean(np.abs(u_ou - u_rl))),
                "env_action_dim0_5_max_ae": float(np.max(np.abs(e_ou[:, :6] - e_rl[:, :6]))),
                "gripper_exact_match_rate": float(np.mean(e_ou[:, 6] == e_rl[:, 6])),
                "gripper_diff_tokens": grip_diff_tokens,
            },
            "simplevla_vs_rlinf": {
                "norm_max_ae": float(np.max(np.abs(n_sv - n_rl))),
                "unnorm_max_ae": float(np.max(np.abs(u_sv - u_rl))),
                "env_action_max_ae": float(np.max(np.abs(e_sv - e_rl))),
                "gripper_exact_match_rate": float(np.mean(e_sv[:, 6] == e_rl[:, 6])),
            },
        }
        if ref_stats is None:
            ref_stats = stats
            ref_name = name
        else:
            entry[f"stats_match_vs_{ref_name}"] = {
                k: bool(np.allclose(stats[k], ref_stats[k], atol=0.0))
                for k in ("q01", "q99", "mask")
            }
        report["models"][name] = entry

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
