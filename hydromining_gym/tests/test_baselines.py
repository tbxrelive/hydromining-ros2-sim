"""Sanity tests for step-5 controllers independent of the production wall pool."""

from types import SimpleNamespace

import numpy as np
import pytest

from work.baselines import AdaptiveScan, FixedScan, fixed_candidates, load_baseline_config
from work.fast_env import FastMiningEnv


def mock_env():
    axis = (np.arange(5) - 2) * 0.01
    return SimpleNamespace(
        config={"move_limit_m": 0.02, "max_spray_s": 0.5, "observation": {"depth_scale_m": 0.08}},
        task_config={"metrics": {"d_min_m": 0.04}},
        wall=SimpleNamespace(field=SimpleNamespace(u=axis, v=axis, spacing=0.01)),
        roi=(slice(None), slice(None)), protected=np.zeros((5, 5), dtype=bool),
        landing_uv=np.array([-0.02, -0.02]),
        area_center=np.array([-0.02, -0.02]),
    )


def test_fixed_scan_has_constant_pulse_and_terminates():
    env, config = mock_env(), load_baseline_config()
    p = FixedScan(env, config, {"passes": 1, "spray_s": 0.12, "row_pitch_m": 0.02})
    blasts = []
    while True:
        try:
            action = p.act({})
        except StopIteration:
            break
        assert np.max(np.abs(action)) <= 1
        if action[2] > -1:
            assert (action[2] + 1) * 0.25 == pytest.approx(0.12)
            blasts.append(p.command.copy())
    assert np.allclose(np.stack(blasts),
                       [[x, y] for y, xs in ((-0.02, (-0.02, 0, 0.02)),
                                              (0, (0.02, 0, -0.02)),
                                              (0.02, (-0.02, 0, 0.02))) for x in xs])
    assert len(fixed_candidates(config)) == 75


def test_adaptive_repeats_only_when_depth_still_missing():
    env, config = mock_env(), load_baseline_config()
    p = AdaptiveScan(env, config)
    local = np.zeros((5, 15, 15), dtype=np.float32)
    obs = {"local": local}
    local[0] = 0.0
    pulse1 = p.act(obs)
    local[0] = 0.005 / p.depth_scale
    pulse2 = p.act(obs)
    assert -1 < pulse2[2] < pulse1[2]
    local[0] = 0.014 / p.depth_scale
    reached = p.act(obs)
    assert reached[2] == -1 and reached[:2].any()


def test_explicit_budget_survives_formal_default():
    assert FastMiningEnv(budget_s=19).budget_s == 19
    assert FastMiningEnv(use_formal_budget=False).budget_s == 30.0
def test_stage07_wave_order_and_resume_actions():
    from tools.diagnosis_training import stage07_action, stage07_jobs
    from work.train_rl import full_config

    config = full_config()
    order = ["ppo", "sac", "tqc", "td3", "ddpg"]
    assert stage07_jobs(config) == [(algo, seed) for seed in (1, 2, 3) for algo in order]
    assert stage07_jobs(config, ["ddpg", "ppo"], [3, 1]) == [
        ("ppo", 1), ("ddpg", 1), ("ppo", 3), ("ddpg", 3)]
    assert stage07_action({"status": "done", "checkpoint_steps": 2000}) == "skip"
    assert stage07_action({"status": "failed", "checkpoint_steps": 1000}) == "resume"
    assert stage07_action({"status": "pending", "checkpoint_steps": 0}) == "start"


def test_stage07_collect_partial_and_multi_seed(tmp_path):
    from tools.diagnosis_training import stage07_collect, stage07_job_files
    from work.train_rl import EVAL_KEYS, atomic_json, full_config, read_csv, write_csv

    config = full_config(tmp_path, rehearsal=True)

    def fixture(algo, seed, step, score):
        manifest, logs = stage07_job_files(tmp_path, algo, seed)
        atomic_json(manifest, {"step": step, "wall_seconds": 20})
        rows = [dict(step=step, wall_seed=wall, mined_rate=0.6, overcut_rate=0.1,
                     score=score, total_s=12, spray_s=8, movement_s=4, episode_steps=10,
                     episode_return=4, stop_reason="no_progress") for wall in config["validation_seeds"]]
        write_csv(logs / "validation.csv", EVAL_KEYS, rows)

    fixture("ppo", 1, 2000, 0.2)
    fixture("td3", 1, 1000, 0.1)
    stage07_collect(tmp_path, config, 2000)
    tables = tmp_path / "tables"
    status = read_csv(tables / "status.csv")
    assert len(status) == 15
    assert {r["algorithm"]: r["status"] for r in status if r["training_seed"] == "1"} == {
        "PPO": "done", "SAC": "pending", "TQC": "pending", "TD3": "pending", "DDPG": "pending"}
    table = {r["algorithm"]: r for r in read_csv(tables / "algo_table.csv")}
    assert table["PPO"]["score_sd"] == "" and table["TD3"]["n_seeds"] == "0"
    assert table["B2"]["n_validation_walls"] == str(len(config["validation_seeds"]))
    fixture("ppo", 2, 2000, 0.6)
    stage07_collect(tmp_path, config, 2000)
    table = {r["algorithm"]: r for r in read_csv(tables / "algo_table.csv")}
    assert float(table["PPO"]["score_mean"]) == pytest.approx(0.4)
    assert float(table["PPO"]["score_sd"]) == pytest.approx(0.4 / 2**0.5)
    summary = read_csv(tables / "validation_summary.csv")
    assert {r["algorithm"]: r["n_seeds"] for r in summary} == {"PPO": "2", "TD3": "1"}
    for suffix in ("png", "pdf"):
        assert (tmp_path / "figs" / f"algo_curves.{suffix}").stat().st_size
    assert not list(tmp_path.rglob("*.tmp"))


def test_stage07_rejects_nonisolated_rehearsal():
    from work.train_rl import ROOT, full_config, load_config

    formal = ROOT / load_config("full")["results_dir"]
    with pytest.raises(ValueError, match="独立输出目录"):
        full_config(formal, rehearsal=True)
    with pytest.raises(ValueError, match="独立输出目录"):
        full_config(formal / "trial", rehearsal=True)
def test_stage07_queue_continues_after_child_exit(tmp_path, monkeypatch):
    from tools import diagnosis_training as diagnosis
    from work.train_rl import EVAL_KEYS, atomic_json, full_config, read_csv, write_csv

    config = full_config(tmp_path, rehearsal=True)
    target = 2000
    calls = []
    monkeypatch.setattr(diagnosis, "plot", lambda *args, **kwargs: None)

    class Child:
        def __init__(self, args, **kwargs):
            self.algo = args[args.index("--algo") + 1]
            self.stdout = iter(["diagnostic output\n"])
            calls.append(self.algo)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def wait(self):
            if self.algo == "ppo":
                return 9
            manifest, logs = diagnosis.stage07_job_files(tmp_path, self.algo, 1)
            atomic_json(manifest, {"step": target, "wall_seconds": 3})
            rows = [dict(step=target, wall_seed=wall, mined_rate=0, overcut_rate=0,
                         score=0, total_s=0, spray_s=0, movement_s=0, episode_steps=1,
                         episode_return=0, stop_reason="no_progress") for wall in config["validation_seeds"]]
            write_csv(logs / "validation.csv", EVAL_KEYS, rows)
            return 0

    monkeypatch.setattr(diagnosis.subprocess, "Popen", Child)
    assert not diagnosis.stage07_run(tmp_path, config, target, ["td3", "ppo"], [1], rehearsal=True)
    assert calls == ["ppo", "td3"]
    rows = {r["algorithm"]: r for r in read_csv(tmp_path / "tables/status.csv") if r["training_seed"] == "1"}
    assert rows["PPO"]["status"] == "failed" and rows["PPO"]["exit_code"] == "9"
    assert rows["TD3"]["status"] == "done"
    assert (tmp_path / "logs/full_ppo_seed1.txt").read_text(encoding="utf-8") == "diagnostic output\n"
