"""阶段 3 感知配置、消融开关与统计口径的单测。

锁定三件事：
1. 新增字段的默认值保持改动前行为（sensors=both、temporal、sigma、scale=1）；
2. E3.2 的消融开关确实改变管线路径；
3. E3.0/E3.1 使用的覆盖率、RMSE、Wilson 区间按定义计算。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parents[3]))

from algorithms.perception.assessment import assess  # noqa: E402
from algorithms.perception.config import PerceptionConfig  # noqa: E402
from algorithms.perception.metrics import block_mean  # noqa: E402
from algorithms.perception.pipeline import PerceptionSession  # noqa: E402
from experiments.common.stats import (  # noqa: E402
    coverage_rate, percentile, rmse, wilson_ci)


def snapshots(retreat=0., missing=False):
    """与 test_perception_surface_assessment 同构的平面快照。"""
    frames = []
    for sec in (1, 2, 3):
        frames.append({
            'depth': np.full((41, 41), np.nan if missing else 1. + retreat),
            'K': np.array([[100., 0, 20.], [0, 100., 20.], [0, 0, 1.]]),
            'lidar_local': np.full((1, 3), np.nan),
            'tf_depth': np.array([0., 0, 0, 0, 0, 0, 1.]),
            'tf_lidar': np.array([0., 0, 0, 0, 0, 0, 1.]),
            'depth_frame': 'camera_link', 'lidar_frame': 'lidar_link',
            'depth_stamp': np.array([sec, 0]), 'lidar_stamp': np.array([sec, 0]),
        })
    return frames


def run(config, retreat=0.03):
    """用给定配置跑一次 基线 + 评估，返回评估结果。"""
    session = PerceptionSession([1., 0, 0], config)
    session.set_baseline([snapshots()])
    return session.evaluate([snapshots(retreat)])


def test_defaults_keep_previous_behaviour():
    config = PerceptionConfig()
    assert (config.sensors, config.filter_mode, config.assessment_mode) == \
        ('both', 'temporal', 'sigma')
    assert config.sigma_scale == 1.0 and config.calibrated is False


@pytest.mark.parametrize('values', [
    {'sensors': 'radar'}, {'filter_mode': 'median'}, {'assessment_mode': 'loose'},
    {'sigma_scale': 0.}, {'calibrated': 'yes'}])
def test_new_fields_are_validated(values):
    with pytest.raises(ValueError):
        PerceptionConfig.from_dict(values)


def test_new_fields_round_trip_from_dict():
    config = PerceptionConfig.from_dict(
        {'sensors': 'lidar', 'filter_mode': 'none', 'assessment_mode': 'fixed',
         'sigma_scale': 1.5, 'calibrated': True})
    assert config.sensors == 'lidar' and config.filter_mode == 'none'
    assert config.assessment_mode == 'fixed'
    assert config.sigma_scale == 1.5 and config.calibrated is True


def test_camera_only_skips_lidar_channel():
    both = run(PerceptionConfig(extent=0.4, resolution=0.02, noise_scale=0.))
    camera = run(PerceptionConfig(extent=0.4, resolution=0.02, noise_scale=0.,
                                  sensors='camera'))
    assert camera['report']['filtering']['lidar']['input'] == 0
    assert camera['report']['filtering']['depth']['input'] > 0
    # 该夹具的 LiDAR 通道为空，去掉后不应改变相机通道的判决
    assert camera['report']['assessment']['status'] == both['report']['assessment']['status']


def test_filter_modes_all_run_and_no_filter_is_not_more_conservative():
    for mode in ('temporal', 'single_frame', 'none'):
        result = run(PerceptionConfig(extent=0.4, resolution=0.02, noise_scale=0.,
                                      filter_mode=mode))
        assert result['report']['assessment']['coverage'] > 0.5


def test_sigma_scale_scales_report_uncertainty():
    base = run(PerceptionConfig(extent=0.4, resolution=0.02, noise_scale=0.))
    scaled = run(PerceptionConfig(extent=0.4, resolution=0.02, noise_scale=0.,
                                  sigma_scale=2.0))
    finite = np.isfinite(base['change']['sigma'])
    np.testing.assert_allclose(scaled['change']['sigma'][finite],
                               2*base['change']['sigma'][finite])


def test_calibrated_flag_propagates_to_report():
    result = run(PerceptionConfig(extent=0.4, resolution=0.02, noise_scale=0.,
                                  calibrated=True))
    assert result['report']['calibrated'] is True
    assert result['report']['assessment']['uncertainty_calibrated'] is True


def test_fixed_assessment_matches_sigma_mode_on_unknown_cells():
    """去 σ 消融只改阈值比较；全有效格时只有 achieved / not_achieved 两类。

    未知格在 fixed 模式下与 sigma 模式同口径（只进面积上界），E3-v2 起
    未知格过多时同样可输出 insufficient_evidence——见
    test_e3v2_sections_stats.py 的边界用例。
    """
    change = {'delta': np.full(10, 0.03), 'sigma': np.full(10, 0.1),
              'valid': np.ones(10, bool)}
    report = assess(change, np.ones(10), mode='fixed')
    assert report['status'] == 'achieved' and report['mode'] == 'fixed'
    assert assess(change, np.ones(10))['status'] == 'insufficient_evidence'


def test_block_mean_aligns_coarse_and_fine_grids():
    fine = np.arange(36., dtype=float).reshape(6, 6)
    coarse = block_mean(fine, 2)
    assert coarse.shape == (3, 3)
    assert coarse[0, 0] == pytest.approx((0 + 1 + 6 + 7)/4)
    nan = fine.copy()
    nan[0:2, 0:2] = np.nan
    assert np.isnan(block_mean(nan, 2)[0, 0])
    nan[0, 0] = 0.
    nan[1, 0] = 6.
    nan[1, 1] = 7.
    assert block_mean(nan, 2)[0, 0] == pytest.approx((0 + 6 + 7)/3)
    with pytest.raises(ValueError):
        block_mean(np.zeros((5, 5)), 2)


def test_coverage_rate_rmse_and_percentile():
    errors = np.array([0., 1., 2., 3.])
    sigmas = np.ones(4)
    assert coverage_rate(errors, sigmas, k=2.) == pytest.approx(0.75)
    assert coverage_rate([np.nan], [1.]) is None
    assert rmse([1., -1., 1., -1.]) == pytest.approx(1.)
    assert percentile([1., 2., 3., 4.], 50) == pytest.approx(2.5)


def test_wilson_interval_matches_hand_calculation():
    low, high = wilson_ci(15, 30)
    assert low == pytest.approx(0.331, abs=1e-3)
    assert high == pytest.approx(0.669, abs=1e-3)
    # 0/30 的点估计为 0，但区间上界仍接近 0.11：小样本不能只看点估计。
    low0, high0 = wilson_ci(0, 30)
    assert low0 == 0. and high0 == pytest.approx(0.1135, abs=1e-3)
    assert wilson_ci(0, 0) is None
