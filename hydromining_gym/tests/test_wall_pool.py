"""磁盘煤壁池的数值一致性与隔离测试。"""

from copy import deepcopy
from dataclasses import fields

import numpy as np
import pytest

from wall.coal_wall import CoalWall
from work.fast_env import FastMiningEnv
from work.wall_pool import WallPool


def assert_grid_equal(expected, actual):
    for item in fields(expected):
        a, b = getattr(expected, item.name), getattr(actual, item.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
        else:
            assert a == b


@pytest.mark.parametrize("volume_enabled", [False, True])
def test_wall_snapshot_equals_live_generation(tmp_path, volume_enabled):
    config = deepcopy(FastMiningEnv().wall_config)
    config["lab"]["volume"]["enabled"] = volume_enabled
    pool = WallPool(tmp_path, config)
    size, arrays = pool.build(1000, verify=True)
    assert size > 0 and arrays > 0
    actual = pool.load(1000)
    expected = CoalWall(config, seed=1000)
    assert_grid_equal(expected.field, actual.field)
    np.testing.assert_array_equal(expected._scatter, actual._scatter)
    assert expected.detach.thickness_by_block_m == actual.detach.thickness_by_block_m
    assert expected.stats == actual.stats
    if volume_enabled:
        assert_grid_equal(expected.volume, actual.volume)
        assert actual.sampler.vol is actual.volume
        assert actual.volume.u is actual.field.u
    else:
        assert actual.volume is None and actual.sampler is None


def test_reset_loads_from_disk_and_makes_isolated_instances(tmp_path, monkeypatch):
    config = FastMiningEnv().config | {"wall_pool_dir": str(tmp_path)}
    env = FastMiningEnv(config=config)
    env.wall_pool.build(1000, verify=True)

    def unexpected_reset(*args, **kwargs):
        pytest.fail("缓存命中的 reset 重新触发了煤壁生成。")

    monkeypatch.setattr(CoalWall, "reset", unexpected_reset)
    env.reset(seed=1000, options={"wall_seed": 1000})
    first = env.wall
    first.field.h[0, 0] = 0.25
    first.field.fc[0, 0] = -1
    first.volume.removed[0, 0, 0] = True
    first.detach.detached.add(10)
    first.detach.thickness_by_block_m.clear()
    first.detach_log.append({"changed": True})
    first.stats["removed_m3"] = 42.0

    env.reset(seed=1000, options={"wall_seed": 1000})
    second = env.wall
    assert not np.shares_memory(first.field.h, second.field.h)
    assert not np.shares_memory(first.volume.fc, second.volume.fc)
    assert second.field.h[0, 0] == 0
    assert second.field.fc[0, 0] != -1
    assert not second.volume.removed[0, 0, 0]
    assert second.detach.detached == set()
    assert second.detach.thickness_by_block_m
    assert not second.detach_log
    assert second.stats["removed_m3"] == 0


def test_configuration_change_isolates_pool_and_missing_training_seed_fails(tmp_path):
    config = FastMiningEnv().config | {"wall_pool_dir": str(tmp_path)}
    env = FastMiningEnv(config=config)
    different = deepcopy(env.wall_config)
    different["field"]["thickness"] += 0.01
    assert WallPool(tmp_path, different).directory != env.wall_pool.directory
    with pytest.raises(FileNotFoundError, match="tools.build_wall_pool"):
        env.reset(seed=1000, options={"wall_seed": 1000})
    assert not env.wall_pool.path(1000).exists()
