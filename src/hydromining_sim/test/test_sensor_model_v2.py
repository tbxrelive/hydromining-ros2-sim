"""传感器模型 v2 与动态水雾的单测（E3-v2 修订计划 3.1/3.2 节）。

重点锁定三件事：
1. 默认参数下与旧模型逐位一致（旧路径不能被新特性污染）；
2. 新特性的物理性质（单调、可复现、只有相机受光照影响）；
3. 参数与 YAML 一致，且每个传感器恰好 4 个 g() 权重（E3.0 要拟合）。
"""
from dataclasses import fields
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from algorithms.perception import sensor_model as sm  # noqa: E402
from algorithms.perception.environment import degrade_snapshot, sensor_rng  # noqa: E402


def intrinsics():
    focal = 100.
    return np.array([[focal, 0., 15.5], [0., focal, 11.5], [0., 0., 1.]])


def snapshots(**kwargs):
    depth = np.full((24, 32), .8)
    lidar = np.stack([np.full(50, .8), np.linspace(-.1, .1, 50),
                      np.linspace(-.05, .05, 50)], axis=1)
    return degrade_snapshot(depth, intrinsics(), lidar, np.inf, 1.0,
                            sensor_rng(0, 'check', 'depth'),
                            sensor_rng(0, 'check', 'lidar'), **kwargs)


def test_default_path_is_bit_identical():
    """显式默认值 = 省略；雾幅值 0 = 无水雾。"""
    base = snapshots()
    explicit = snapshots(lighting='normal', lidar_false_return_gain=1.0)
    for key in ('depth', 'lidar_local', 'depth_labels', 'lidar_labels'):
        np.testing.assert_array_equal(base[key], explicit[key])
    mist = sm.WaterMist(impact=(.8, 0., 0.), normal=(-1., 0., 0.), seed=1)
    zero = snapshots(mist=mist, mist_amplitude=0.0)
    np.testing.assert_array_equal(base['depth'], zero['depth'])
    np.testing.assert_array_equal(base['lidar_local'], zero['lidar_local'])


def test_dim_lighting_only_affects_camera():
    normal = snapshots()
    dim = snapshots(lighting='dim')
    np.testing.assert_array_equal(normal['lidar_local'], dim['lidar_local'])
    np.testing.assert_array_equal(normal['lidar_labels'], dim['lidar_labels'])
    assert not np.array_equal(normal['depth'], dim['depth'], equal_nan=True)
    assert dim['depth_sigma_gain'] > normal['depth_sigma_gain']
    assert dim['lidar_sigma_gain'] == pytest.approx(normal['lidar_sigma_gain'])


def test_sigma_gain_is_monotonic_and_has_four_parameters():
    base = {'drop_rate': 0., 'near_false_rate': 0., 'brightness': 1.,
            'contrast': 1., 'spray_factor': 0.}
    params = sm.DEGRADATION_PARAMS['camera']
    drop = []
    for value in (0., .1, .2):
        features = dict(base, drop_rate=value)
        drop.append(sm.effective_sigma_gain(features, params))
    assert drop == sorted(drop)
    false = [sm.effective_sigma_gain(dict(base, near_false_rate=v), params)
             for v in (0., .1, .2)]
    assert false == sorted(false)
    dark = [sm.effective_sigma_gain(dict(base, brightness=b), params)
            for b in (1., .5, .0)]
    assert dark == sorted(dark)
    spray = [sm.effective_sigma_gain(dict(base, spray_factor=s), params)
             for s in (0., .5, 1.)]
    assert spray == sorted(spray)
    assert len(fields(sm.DegradationParams)) == 4
    assert sm.DEGRADATION_PARAMS['lidar'].w_light == 0.0


def test_mist_amplitude_build_decay_and_continuity():
    mist = sm.WaterMist(impact=(.8, 0., 0.), normal=(-1., 0., 0.), seed=0)
    build = mist.amplitude(10.0)
    assert 0. < build < 1.
    assert mist.amplitude(10.0, 0.0) == pytest.approx(build)  # 停喷瞬间连续
    assert mist.amplitude(10.0, 1e6) < 1e-3
    assert mist.amplitude(0.0) == 0.


def test_optical_depth_monotonic_and_matches_quadrature():
    origins = np.array([[0., 0., 1.]])
    directions = np.array([[0., 0., -1.]])
    ranges = np.array([2.])
    center = np.zeros(3)
    axes = np.eye(3)
    stds = np.array([.3, .3, .15])
    analytic = sm.gaussian_line_integral(origins, directions, ranges,
                                         center, axes, stds)[0]

    def integrand(distance):
        point = origins[0] + distance*directions[0]
        return float(np.exp(-.5*np.sum(((point-center)/stds)**2)))

    numeric = quad(integrand, 0., 2.)[0]
    assert analytic == pytest.approx(numeric, rel=1e-9)
    mist = sm.WaterMist(impact=(0., 0., 0.), normal=(0., 0., 1.), seed=0)
    low = mist.optical_depth(origins, directions, np.array([1.5]), amplitude=0.)
    high = mist.optical_depth(origins, directions, np.array([1.5]), amplitude=1.)
    assert high[0] > low[0] >= 0.


def test_water_mist_frames_are_reproducible_and_seeded():
    origins = np.array([[0., 0., 1.]])
    directions = np.array([[0., 0., -1.]])
    ranges = np.array([1.5])

    first = sm.WaterMist(impact=(0., 0., 0.), normal=(0., 0., 1.), seed=3)
    first.set_frame(2)
    value = first.optical_depth(origins, directions, ranges, amplitude=1.)[0]
    first.set_frame(0)
    first.set_frame(2)  # 乱序访问后回到同一帧
    again = first.optical_depth(origins, directions, ranges, amplitude=1.)[0]
    assert again == pytest.approx(value)
    other = sm.WaterMist(impact=(0., 0., 0.), normal=(0., 0., 1.), seed=4)
    other.set_frame(2)
    different = other.optical_depth(origins, directions, ranges, amplitude=1.)[0]
    assert abs(different-value) > 1e-9


def test_mid70_scan_pattern_density_fov_and_determinism():
    directions = sm.mid70_directions(duration_s=.5)
    assert directions.shape == (50000, 3)
    angles = np.degrees(np.arccos(np.clip(directions[:, 0], -1., 1.)))
    assert angles.max() <= 35.2 + 1e-6
    half = 35.2/2
    centered = float(np.mean(angles <= half))
    uniform = ((1-np.cos(np.radians(half))) /
               (1-np.cos(np.radians(35.2))))
    assert centered > uniform  # 中心密度高于均匀立体角分布
    np.testing.assert_array_equal(directions, sm.mid70_directions(duration_s=.5))


def test_frame_degradation_features_ignore_invalid_rays():
    labels = np.array([sm.VALID, sm.VALID, sm.DROPPED, sm.FALSE_RETURN,
                       sm.FALSE_RETURN, sm.INVALID])
    ranges = np.array([1., 1., 1., .2, .8, 1.])
    features = sm.frame_degradation_features(labels, ranges, brightness=.5,
                                             contrast=1., spray_active=True)
    assert features['drop_rate'] == pytest.approx(1/5)
    assert features['near_false_rate'] == pytest.approx(1/5)
    assert features['spray_factor'] == 1.
    stopped = sm.frame_degradation_features(labels, ranges, t_off=0.,
                                            tau_decay=8.)
    assert stopped['spray_factor'] == 1.  # 停喷瞬间与喷射中连续
    decayed = sm.frame_degradation_features(labels, ranges, t_off=24.,
                                            tau_decay=8.)
    assert decayed['spray_factor'] == pytest.approx(np.exp(-3.))


def test_yaml_matches_code_defaults():
    cfg = sm.load_v2_config()
    assert cfg['lidar_scan']['fov_deg'] == pytest.approx(70.4)
    assert cfg['lidar_scan']['sigma_m'] == pytest.approx(.03)
    assert cfg['lidar_scan']['false_return_gain'] == pytest.approx(.3)
    assert cfg['water_mist']['beta_peak'] == pytest.approx(.1)
    assert cfg['water_mist']['tau_decay'] == pytest.approx(8.0)
    assert set(cfg['lighting']) == {'normal', 'dim'}
    assert cfg['lighting']['dim']['noise_gain'] == pytest.approx(3.2)
    assert cfg['degradation_gain']['lidar']['w_light'] == 0
    assert cfg['levels']['high']['visibility_m'] == pytest.approx(8.0)
