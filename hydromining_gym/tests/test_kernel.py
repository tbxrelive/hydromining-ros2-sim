"""第 1 步连续冲蚀模型的行为测试。"""

import numpy as np
import pytest

from tools.calibrate_kernel import load_config, point_trials, sweep_center
from wall import CoalWall
from wall.kernel import Kernel, eq64_depth_mm
from waterjet.jet import spray_point


@pytest.fixture
def config():
    return load_config()


def test_factors_and_threshold(config):
    cfg, _ = config
    k = Kernel(cfg)
    r0, valid = k.dry_rate(0.003, 20.0, 0.18, 11.0)
    assert valid
    expected_range_factor = 1.0 / (1.0 + (0.18 / cfg["range_core_m"]) ** cfg["range_exponent"])
    assert r0 == pytest.approx(cfg["rate_m_per_s"] * expected_range_factor)
    np.testing.assert_allclose(k.range_factor([0.0, cfg["range_core_m"]]), [1.0, 0.5])
    assert k.dry_rate(0.0015, 20.0, 0.18, 11.0)[0] == pytest.approx(r0 / 2.0)
    assert k.dry_rate(0.003, 20.0, 0.19, 11.0)[0] < r0
    rates, valid = k.dry_rate(0.003, [0.0, 2.0, 20.0], 0.18, 11.0)
    np.testing.assert_array_equal(valid, [False, False, True])
    np.testing.assert_array_equal(rates[:2], 0.0)


def test_eq64_distance_is_in_nozzle_diameters():
    base, ok = eq64_depth_mm(3.0, 20.0, 1.2 / 0.003, 8.0)
    assert ok
    near, ok = eq64_depth_mm(3.0, 20.0, 0.4 / 0.003, 8.0)
    assert ok
    assert near > base
    outside, ok = eq64_depth_mm(2.0, 20.0, 400.0, 8.0)
    assert not ok and np.isnan(outside)


def test_sweep_reference_is_time_step_converged(config):
    cfg, protocol = config
    args = (protocol, 3.0, 20.0, 180.0, 1.1, 0.3)
    coarse = sweep_center(Kernel(cfg), *args)
    fine = sweep_center(Kernel(cfg | {"max_step_s": cfg["max_step_s"] / 2.0}), *args)
    assert 15.0 <= fine <= 35.0
    assert abs(coarse - fine) < 0.3


def test_cushion_slows_stationary_erosion(config):
    cfg, protocol = config
    _, depth, dry, one, cross, moves = point_trials(Kernel(cfg), protocol)
    assert np.all(np.diff(depth) > 0.0)
    assert depth[-1] < dry[-1]
    assert np.diff(depth)[-1] < 0.25 * np.diff(depth)[0]
    assert len(moves) == 2
    assert 1.2 <= cross / one <= 1.5


def test_wall_uses_rate_model_through_spray_point(config):
    cfg, _ = config
    wall = CoalWall({
        "frame": {"origin": [0.0, 0.0, 0.0], "dip_deg": 0.0},
        "field": {"width": 0.05, "height": 0.19, "spacing": 0.01, "thickness": 0.1},
        "kernel": cfg | {"scatter_std": 0.0},
        "nozzle": {"d_mm": 3.0}, "jet": {"occlusion": False}, "lab": {},
    })
    wall.field.h0.fill(0.0)
    wall.field.fc.fill(11.0)
    center = (2, 9)
    origin = wall.frame.to_world(np.array([0.0, 0.0, 0.18]))
    direction = wall.frame.dir_to_world(np.array([0.0, 0.0, -1.0]))
    dt = cfg["max_step_s"]
    assert spray_point(wall, origin, direction, 20.0, dt)["hit"]
    rate, _ = wall.kernel.dry_rate(0.003, 20.0, 0.18, 11.0)
    assert wall.field.h[center] == pytest.approx(rate * dt)
    before = wall.field.h.copy()
    spray_point(wall, origin, direction, 2.0, dt)
    np.testing.assert_array_equal(wall.field.h, before)
    assert wall.stats["removed_m3"] == pytest.approx(before.sum() * wall.field.cell_area)

    wall.field.h.fill(0.0)
    wall.field.thickness = 0.0001
    spray_point(wall, origin, direction, 20.0, dt)
    assert wall.field.h[center] == pytest.approx(wall.field.thickness)
    assert wall.stats["clamped_cells"] > 0
