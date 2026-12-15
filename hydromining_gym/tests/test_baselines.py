"""Standalone unit tests for programmatic mining baselines."""

import numpy as np

from work.baselines import AdaptiveScan, FixedScan, fixed_candidates, load_baseline_config, scan_grid
from work.fast_env import FastMiningEnv


def test_load_baseline_config_and_candidates():
    cfg = load_baseline_config()
    candidates = fixed_candidates(cfg)
    assert len(candidates) > 0
    for item in candidates:
        assert item["row_pitch_m"] > 0
        assert item["passes"] >= 1
        assert item["spray_s"] > 0


def test_fixed_and_adaptive_scan_actions():
    cfg = load_baseline_config()
    env = FastMiningEnv()
    obs, _ = env.reset(seed=7, options={"wall_seed": 99999})

    pts = scan_grid(env, cfg["horizontal_pitch_m"], cfg["adaptive"]["row_pitch_m"], cfg["guard_standoff_m"])
    assert pts.ndim == 2 and pts.shape[1] == 2 and len(pts) > 0

    fixed = FixedScan(env, cfg, fixed_candidates(cfg)[0])
    act_fixed = fixed.act(obs)
    assert env.action_space.contains(np.asarray(act_fixed, dtype=np.float32))

    adaptive = AdaptiveScan(env, cfg)
    act_adaptive = adaptive.act(obs)
    assert env.action_space.contains(np.asarray(act_adaptive, dtype=np.float32))
