"""快速训练环境第 4 步的接口、计时和物理复用测试。"""

import sys
import subprocess

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest
import yaml

from eval.metrics import legacy_rates
from wall.kernel import Kernel
from waterjet.jet import spray_point
from work.fast_env import FastMiningEnv


@pytest.fixture(scope="module")
def make_env(tmp_path_factory):
    """Keep regression tests independent of the large production pool."""
    directory = tmp_path_factory.mktemp("fast-wall-pool")
    prototype = FastMiningEnv()
    config = prototype.config | {"wall_pool_dir": str(directory / "pool")}
    task = prototype.task_config
    task["seeds"]["train"] = [1000, 1000]
    task_path = directory / "task.yaml"
    task_path.write_text(yaml.safe_dump(task, allow_unicode=True), encoding="utf-8")

    def factory(area="small", **kwargs):
        custom = kwargs.pop("config", {})
        return FastMiningEnv(area, config=config | custom, task_path=task_path, **kwargs)

    pool = factory().wall_pool
    pool.build(1000)
    pool.build(211)
    return factory


def test_gymnasium_interface(make_env):
    check_env(make_env(), skip_render_check=True)


def test_import_does_not_load_mujoco():
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys; import work.fast_env; assert 'mujoco' not in sys.modules"],
                   check=True)


def test_movement_and_spray_are_independently_billed(make_env):
    env = make_env(budget_s=0.3)
    env.reset(seed=14, options={"wall_seed": 211})
    _, _, done, truncated, first = env.step([1.0, 0, 0])
    move_s = env.config["move_limit_m"] / env.speed_m_s
    assert not done and not truncated
    assert first["movement_s"] == pytest.approx(move_s)
    assert first["spray_s"] == pytest.approx(0.125)
    assert first["step_time_s"] == pytest.approx(move_s + 0.125)
    _, _, done, truncated, second = env.step([1.0, 0, -1.0])
    assert done and not truncated
    assert second["spray_s"] == 0.0
    assert second["elapsed_s"] == pytest.approx(0.3)
    assert env.wall.sim_time_s == pytest.approx(second["elapsed_s"])
    assert env.travel_m == pytest.approx((0.3 - 0.125) * env.speed_m_s)


def test_spray_deadzone_and_noop_step_limit(make_env):
    env = make_env(config={"max_episode_steps": 1})
    env.reset(seed=15)
    _, _, done, truncated, info = env.step([0.0, 0.0, -0.95])
    assert info["step_time_s"] == 0.0
    assert (done, truncated, info["outcome"]) == (False, True, "step_limit")


@pytest.mark.parametrize("area, shape, bands", [
    ("small", (30, 10), 1), ("long", (120, 10), 1), ("whole", (120, 100), 10),
])
def test_area_layout(area, shape, bands, make_env):
    env = make_env(area)
    obs, info = env.reset(seed=21)
    assert env.wall.field.h[env.roi].shape == shape
    assert 1 <= info["band"] <= env.area["bands"] == bands
    assert obs["local"].shape == (5, 15, 15)
    assert env.observation_space.contains(obs)


def test_fast_ideal_spray_matches_original_spray_entry_point(make_env):
    config = {"landing_sigma_m": 0.0, "depth_sigma_m": 0.0}
    env = make_env(config=config)
    original = make_env(config=config)
    for instance in (env, original):
        instance.reset(seed=21, options={"wall_seed": 211})
        instance.wall.cfg["jet"]["occlusion"] = False
    _, _, _, _, info = env.step([0.0, 0.0, 0.0])
    wall = original.wall
    pos = wall.frame.to_world(np.r_[env.landing_uv, env.config["standoff_m"]])
    spray_point(wall, pos, -wall.frame.normal, env.config["pressure_mpa"], info["spray_s"])
    np.testing.assert_allclose(env.wall.field.h, wall.field.h, atol=1e-12, rtol=0)
    assert np.any(env.wall.field.h > 0)
    for name in ("fc", "layer_id", "cleat_density", "cleat_cos2", "cleat_sin2", "block_id",
                 "block_state", "material_id", "reflectance", "specular", "moisture", "active"):
        np.testing.assert_array_equal(getattr(env.wall.field, name), getattr(wall.field, name))
    assert info["metrics"]["legacy"] == legacy_rates(wall.field.h[env.roi], env.task_config)


@pytest.mark.parametrize("area", ["small", "whole"])
def test_protected_retreat_outside_spray_center_only_penalizes(area, make_env, monkeypatch):
    env = make_env(area)
    env.reset(seed=14)
    i, j = np.argwhere(env.protected)[0]
    original = env.wall.apply_jet

    def with_guard_retreat(jet, dt, **options):
        info = original(jet, dt, **options)
        if jet is not None:
            env.wall.field.h[i, j] = 0.001
        return info

    monkeypatch.setattr(env.wall, "apply_jet", with_guard_retreat)
    _, reward, done, truncated, info = env.step([0.0, 0.0, 0.0])
    assert not done and not truncated and info["outcome"] == "running"
    rule = info["metrics"]["rule_d"]
    assert rule["protected_overcut_rate"] > 0.0
    parts = info["reward_components"]
    assert reward == pytest.approx(sum(parts.values()))
    assert parts["over"] == pytest.approx(-env.reward_config["scale"]
                                         * env.reward_config["over_w"] * rule["overcut_rate"])
    assert parts["fill"] > 0.0


def test_only_an_open_water_center_in_the_protection_terminates(make_env, monkeypatch):
    env = make_env("whole")
    env.reset(seed=14)
    i, j = np.argwhere(env.protected)[0]
    point = np.array([env.wall.field.u[i], env.wall.field.v[j]])
    monkeypatch.setattr(env, "_spray_center", lambda: point)
    _, _, done, _, _ = env.step([0.0, 0.0, -1.0])
    assert not done
    _, _, done, truncated, info = env.step([0.0, 0.0, 0.0])
    assert done and not truncated and info["outcome"] == "protected"
    assert info["spray_s"] == 0.0


def test_no_progress_uses_consecutive_steps_without_extra_work_time(make_env):
    env = make_env(no_progress_steps=3)
    env.reset(seed=14)
    for _ in range(2):
        _, _, done, truncated, _ = env.step([0.0, 0.0, -1.0])
        assert not done and not truncated
    _, _, done, truncated, info = env.step([0.0, 0.0, -1.0])
    assert done and not truncated and info["outcome"] == "no_progress"
    assert env.elapsed_s == 0.0


def test_cushion_fast_path_matches_existing_midpoint_formula():
    env = FastMiningEnv()
    kernel = Kernel(env.wall_config["kernel"])
    depth = np.array([0.001, 0.010, 0.026, 0.042, 0.08])
    rate = np.array([0.02, 0.10, 0.05, 0.04, 0.0])
    dt = 0.2
    steps = int(np.ceil(dt / kernel.cfg["max_step_s"]))
    dose = rate * (dt / steps)
    opt_m = kernel.cfg["cushion_opt_mm"] / 1000
    kappa = kernel.cfg["cushion_kappa"]
    reference = depth.copy()
    for _ in range(steps):
        water = kappa * np.maximum(reference - opt_m, 0)
        midpoint = reference + 0.5 * dose * kernel.cushion_factor(water)
        reference += dose * kernel.cushion_factor(kappa * np.maximum(midpoint - opt_m, 0))
    np.testing.assert_allclose(kernel.advance(depth, rate, dt), reference, atol=1e-14, rtol=0)


def test_stationary_spray_on_overcut_cells_terminates(make_env):
    env = make_env(no_progress_steps=3, config={"landing_sigma_m": 0.0})
    env.reset(seed=14)
    depth = env.wall.field.h[env.roi]
    depth[:] = env.upper[env.roi] + env.config["progress_min_delta_m"]
    for count in range(1, env.no_progress_steps + 1):
        before = depth.copy()
        _, _, terminated, truncated, info = env.step([0.0, 0.0, 0.0])
        assert np.any(depth > before + env.config["progress_min_delta_m"])
        assert info["steps_without_progress"] == count
        assert not truncated
        assert terminated == (count == env.no_progress_steps)
    assert info["outcome"] == "no_progress"


def test_normal_spray_resets_no_progress_counter(make_env):
    env = make_env(no_progress_steps=3, config={"landing_sigma_m": 0.0})
    env.reset(seed=14)
    env.step([0.0, 0.0, -1.0])
    assert env.steps_without_progress == 1
    _, _, terminated, truncated, info = env.step([0.0, 0.0, 0.0])
    assert info["steps_without_progress"] == 0
    assert not terminated and not truncated
