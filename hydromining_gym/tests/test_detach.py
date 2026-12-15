"""第 2 步块体脱落、计量和体素同步的验收测试。"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from wall.coal_wall import CoalWall
from wall.detach import BlockDetachment, sample_block_thickness

CONFIG = Path(__file__).resolve().parents[1] / "configs/wall_lab.yaml"


@pytest.fixture
def config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def make_matched_wall(config, volume_enabled, accounting="mined", seed=2000):
    """给表面与体模型设置同一割理划分，从而只比较脱落更新方式。"""
    cfg = deepcopy(config["wall"])
    cfg["field"].update(width=0.2, height=0.2, thickness=0.3)
    cfg["lab"].pop("cavity")
    cfg["lab"]["cleats"] = []
    cfg["lab"]["volume"].update(enabled=volume_enabled, nw=30)
    cfg["detach_accounting"] = accounting
    wall = CoalWall(cfg, seed=seed)
    f = wall.field
    f.h0.fill(0.0)
    labels = np.full_like(f.block_id, -1)
    labels[1:10, 1:11] = 3
    labels[11:19, 1:11] = 7
    if volume_enabled:
        wall.volume.block_id[:] = labels[..., None]
        wall.volume.fc.fill(11.0)
        wall.sampler.update(wall)
    else:
        f.block_id[:] = labels
        f.fc.fill(11.0)
    wall.detach = BlockDetachment.from_blocks(cfg["detach"], labels, seed)
    return wall


def make_jet(wall, cells=None):
    if cells is None:
        cells = np.zeros_like(wall.field.h, dtype=bool)
        cells[2, 2] = True
    return SimpleNamespace(hit=True, p_mpa=20.0, d_m=0.003, cos_inc=1.0,
                           mask=cells, standoff=np.full_like(wall.field.h, 0.18),
                           weight=cells.astype(float))


def prepare_trigger(wall):
    f = wall.field
    f.h[1:4, 1:11] = 0.015
    f.h[11:13, 1:11] = 0.013
    wall.apply_jet(None, 0.25)
    return wall.apply_jet(make_jet(wall), 0.002)


def test_same_retreat_and_logs_with_and_without_volume(config):
    planar = make_matched_wall(config, False)
    volumetric = make_matched_wall(config, True)
    in_planar = prepare_trigger(planar)
    in_volume = prepare_trigger(volumetric)

    assert in_planar["detached"] == in_volume["detached"] == [3, 7]
    assert planar.detach_log == volumetric.detach_log
    np.testing.assert_array_equal(planar.field.h, volumetric.field.h)
    expected_voxels = np.zeros_like(volumetric.volume.removed)
    for event in volumetric.detach_log:
        i, j = np.array(event["cells"]).T
        before, after = (np.array(event[key]) for key in ("depth_before_m", "depth_after_m"))
        np.testing.assert_allclose(before + event["thickness_m"], after, atol=0.001, rtol=0.0)
        np.testing.assert_array_equal(volumetric.field.h[i, j], after)
        assert event["time_s"] == pytest.approx(0.252)
        assert volumetric.field.active[i, j].all()
        assert np.all(volumetric.field.fc[i, j] > 0.0)
        assert np.all(volumetric.field.fresh_surface[i, j] == 1.0)
        for row, col, h1, h2 in zip(i, j, before, after):
            spacing = volumetric.volume.spacing
            expected_voxels[row, col, int(h1 / spacing):int(h2 / spacing)] = True
    np.testing.assert_array_equal(volumetric.volume.removed, expected_voxels)
    assert in_volume["removed_m3"] == pytest.approx(volumetric.field.h.sum()
                                                    * volumetric.field.cell_area
                                                    - (30 * 0.015 + 20 * 0.013)
                                                    * volumetric.field.cell_area)
    repeated = volumetric.apply_jet(make_jet(volumetric), 0.002)
    assert repeated["detached"] == []
    assert repeated["detached_m3"] == 0.0
    assert len(volumetric.detach_log) == 2


def test_thickness_sample_matches_config_and_is_stable(config):
    validation = config["detach_validation"]
    ids = np.arange(validation["sample_count"])
    bounds = config["wall"]["detach"]["thickness_range_m"]
    seed = validation["sample_seed"]
    samples = sample_block_thickness(ids, seed, bounds)
    assert samples == sample_block_thickness(ids[::-1], seed, bounds)
    assert samples[7] == sample_block_thickness([7], seed, bounds)[7]
    assert samples[7] != sample_block_thickness([7], seed + 1, bounds)[7]
    h = np.array(list(samples.values()))
    assert bounds[0] <= h.min() <= h.max() <= bounds[1]
    assert 0.038 <= h.mean() <= 0.042


def test_generated_wall_preassigns_all_blocks_and_reset_repeats(config):
    cfg = deepcopy(config["wall"])
    cfg["field"].update(width=0.24, height=0.24, thickness=0.3)
    cfg["lab"]["volume"]["nw"] = 30
    cfg["detach"]["min_block_cells"] = 1
    wall = CoalWall(cfg, seed=2001)
    blocks = {int(bid) for bid in np.unique(wall.volume.block_id) if bid >= 0}
    assert blocks
    assert set(wall.detach.thickness_by_block_m) == blocks
    wall.field.h.fill(0.014)
    assert wall.apply_jet(make_jet(wall), 0.002)["detached"]
    first = deepcopy(wall.detach_log)
    assert len(first) > 0
    wall.reset()
    assert not wall.detach_log
    assert wall.sim_time_s == 0.0
    wall.field.h.fill(0.014)
    wall.apply_jet(make_jet(wall), 0.002)
    assert wall.detach_log == first


def test_switch_reclassifies_only_the_detached_volume(config):
    mined = make_matched_wall(config, False, accounting="mined")
    overcut = make_matched_wall(config, False, accounting="overcut")
    a, b = prepare_trigger(mined), prepare_trigger(overcut)
    assert mined.detach_log == overcut.detach_log
    np.testing.assert_array_equal(mined.field.h, overcut.field.h)
    assert a["detached_m3"] == pytest.approx(b["detached_m3"])
    assert a["removed_m3"] == pytest.approx(a["eroded_m3"] + a["detached_m3"])
    assert b["removed_m3"] == pytest.approx(b["eroded_m3"])
    assert a["overcut_m3"] == 0.0
    assert b["overcut_m3"] == pytest.approx(b["detached_m3"])
    for wall, info in ((mined, a), (overcut, b)):
        for key in ("removed_m3", "eroded_m3", "detached_m3", "overcut_m3"):
            assert wall.stats[key] == pytest.approx(info[key])


@pytest.mark.parametrize("volume_enabled", [False, True])
def test_wall_back_clips_depth_and_volume(config, volume_enabled):
    wall = make_matched_wall(config, volume_enabled)
    wall.field.h[4, 1] = wall.field.depth_to_back[4, 1] - 0.008
    prepare_trigger(wall)
    event = wall.detach_log[0]
    index = event["cells"].index([4, 1])
    assert event["depth_after_m"][index] == pytest.approx(wall.field.depth_to_back[4, 1])
    assert event["depth_after_m"][index] - event["depth_before_m"][index] == pytest.approx(0.008)
    assert event["thickness_m"] >= 0.02
    assert not wall.field.active[4, 1]
    assert wall.field.fresh_surface[4, 1] == 0.0


def test_legacy_fixed_thickness_config_still_loads():
    detach = BlockDetachment.from_blocks({"jump_m": 0.04}, [0, 1], 2000)
    assert detach.thickness_by_block_m == {0: 0.04, 1: 0.04}
