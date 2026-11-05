"""退化感知 σ 接入管线的单测（E3-v2 补正 5.D 第 6 条）。

锁定四件事：
1. sigma_source=fixed 时，一个工况的逐格输出与旧代码（改动前 build_map 的
   参考实现）逐位一致；另用全零权重的 degradation 路径交叉验证；
2. 特征计算不访问仿真标签（无标签快照可运行，元数据缺失取中性默认）；
3. g() 对每个退化特征单调不减（丢点率、近距回波率、昏暗、喷雾）；
4. 昏暗时相机 σ 变大、LiDAR σ 不变（lidar_w_light=0）。
另覆盖模型方差语义（代理 C 诊断 2）：noise_aware 不把测量噪声当模型不确定性，
legacy 为默认、保证 fixed 逐位一致。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))

from algorithms.perception.alignment import aligned_sensor  # noqa: E402
from algorithms.perception.change_detection import compare_surfaces  # noqa: E402
from algorithms.perception.config import PerceptionConfig  # noqa: E402
from algorithms.perception.degradation import (  # noqa: E402
    degradation_params, observable_features, sigma_gains, view_expected_masks)
from algorithms.perception.height_map import HeightMap  # noqa: E402
from algorithms.perception.interference_filter import (  # noqa: E402
    foreground_mask, single_frame_filter, temporal_filter)
from algorithms.perception.pipeline import PerceptionSession  # noqa: E402
from algorithms.perception.sensor_model import (  # noqa: E402
    DEGRADATION_PARAMS, effective_sigma_gain)
from algorithms.perception.wall_frame import WallFrame  # noqa: E402

# 测试用基础配置：小网格、默认 σ 公式（noise_scale=1）。
BASE = {'extent': 0.4, 'resolution': 0.02}


def frames(retreat=0., drop_center=False, drop_corner=False, near=False,
           meta=None, n_frames=3):
    """静止视点的无标签快照序列（只有管线公开键，不含任何仿真标签）。

    相机在原点看向 +X 的平面墙（depth=1+retreat）；LiDAR 同视点少量点。
    drop_center / drop_corner 分别在任务区内 / 外丢一像素；near 加一个
    近距回波（0.3 m，< NEAR_FALSE_RANGE_M）。
    """
    out = []
    for sec in range(1, n_frames + 1):
        depth = np.full((41, 41), 1. + retreat)
        if drop_center:
            depth[20, 20] = np.nan
        if drop_corner:
            depth[0, 0] = np.nan
        if near:
            depth[20, 25] = 0.3
        lidar = np.stack([np.full(20, 1. + retreat), np.linspace(-.2, .2, 20),
                          np.linspace(-.2, .2, 20)], axis=1)
        lidar[7] = np.nan  # 无回波行
        snapshot = {
            'depth': depth,
            'K': np.array([[100., 0, 20.], [0, 100., 20.], [0, 0, 1.]]),
            'lidar_local': lidar,
            'tf_depth': np.array([0., 0, 0, 0, 0, 0, 1.]),
            'tf_lidar': np.array([0., 0, 0, 0, 0, 0, 1.]),
            'depth_frame': 'camera_link', 'lidar_frame': 'lidar_link',
            'depth_stamp': np.array([sec, 0]), 'lidar_stamp': np.array([sec, 0]),
        }
        if meta is not None:
            snapshot['meta'] = dict(meta)
        out.append(snapshot)
    return out


def legacy_build_map(config, groups, frame, reference=None):
    """改动前 pipeline.build_map 的逐行副本（固定权重 σ），逐位参考实现。

    仅用于比对；sigma_source=degradation 的新分支不在此复制（彼时旧代码
    就是 fixed 路径）。E3-v2.1 之后若改 build_map，请同步此参考实现。
    """
    if config.sensors == 'camera':
        sensors = ('depth',)
    elif config.sensors == 'lidar':
        sensors = ('lidar',)
    else:
        sensors = ('depth', 'lidar')
    surface = HeightMap(frame, config.extent, config.resolution, config.systematic_sigma)
    for snapshots in groups:
        for sensor in sensors:
            aligned = [aligned_sensor(s, sensor, config.noise_scale) for s in snapshots]
            ranges = []
            for snapshot, (world, _, _) in zip(snapshots, aligned):
                ranges.append(np.linalg.norm(
                    world - snapshot[f'tf_{sensor}'][:3], axis=-1))
            sigmas = np.stack([a[2] for a in aligned])
            stacked = np.stack(ranges)
            if config.filter_mode == 'temporal':
                filtered, _ = temporal_filter(
                    stacked, sigmas, min(config.temporal_support, len(snapshots)),
                    config.temporal_k, config.temporal_noise_floor)
            elif config.filter_mode == 'single_frame':
                filtered, _ = single_frame_filter(
                    stacked, sigmas, config.temporal_k, config.temporal_noise_floor)
            else:
                filtered = stacked
            for index, (world, directions, sigma) in enumerate(aligned):
                keep = np.isfinite(filtered[index])
                if reference is not None:
                    local = frame.to_local(world)
                    old_height = reference.reference_at(world)
                    projected_sigma = sigma * np.abs(directions @ frame.axes[:, 2])
                    foreground = foreground_mask(
                        local[..., 2], old_height,
                        np.sqrt(projected_sigma ** 2 + config.systematic_sigma ** 2),
                        config.foreground_gap, config.temporal_k)
                    keep &= ~foreground
                surface.integrate(world[keep], directions[keep], sigma[keep])
    return surface


def assert_state_equal(left, right, context=''):
    """高度图状态逐格逐位一致（NaN 视为相等）。"""
    for key in ('height', 'sigma', 'count', 'points', 'coverage', 'normal',
                'ambiguous'):
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if a.dtype.kind == 'f':
            assert np.array_equal(a, b, equal_nan=True), f'{context}:{key}'
        else:
            assert np.array_equal(a, b), f'{context}:{key}'


def assert_change_equal(left, right, context=''):
    """change 逐格逐位一致。"""
    for key in ('delta', 'sigma', 'valid', 'significant'):
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if a.dtype.kind == 'f':
            assert np.array_equal(a, b, equal_nan=True), f'{context}:{key}'
        else:
            assert np.array_equal(a, b), f'{context}:{key}'


def test_fixed_matches_legacy_bitwise():
    """sigma_source=fixed：一个工况的逐格输出与旧代码参考实现逐位一致。"""
    config = PerceptionConfig(**BASE)
    session = PerceptionSession([1., 0, 0], config)
    session.set_baseline([frames()])
    current = [frames(retreat=.03, drop_center=True, drop_corner=True, near=True)]
    before = session.baseline_.state(config.minimum_observations, config.maximum_sigma)
    new_surface, _ = session.build_map(current, session.frame_, session.baseline_)
    legacy = legacy_build_map(config, current, session.frame_, session.baseline_)
    assert_state_equal(legacy.state(config.minimum_observations, config.maximum_sigma),
                       new_surface.state(config.minimum_observations,
                                         config.maximum_sigma), 'build_map')
    after_new = new_surface.state(config.minimum_observations, config.maximum_sigma)
    after_legacy = legacy.state(config.minimum_observations, config.maximum_sigma)
    assert_change_equal(
        compare_surfaces(before, after_legacy, config.resolution ** 2,
                         config.registration_sigma, config.confidence_k),
        compare_surfaces(before, after_new, config.resolution ** 2,
                         config.registration_sigma, config.confidence_k), 'change')
    # 端到端（evaluate 内部走同一 build_map）也与旧参考一致。
    result = session.evaluate(current)
    assert_change_equal(
        compare_surfaces(before, after_legacy, config.resolution ** 2,
                         config.registration_sigma, config.confidence_k),
        result['change'], 'evaluate')


def test_zero_weight_degradation_matches_fixed_bitwise():
    """全零权重时 g≡1，degradation 路径与 fixed 逐位一致（滤波与融合同 σ）。"""
    zero = dict(sigma_source='degradation',
                camera_w_drop=0., camera_w_false=0., camera_w_light=0.,
                camera_w_spray=0., lidar_w_drop=0., lidar_w_false=0.,
                lidar_w_light=0., lidar_w_spray=0.)
    config_fixed = PerceptionConfig(**BASE)
    config_zero = PerceptionConfig(**BASE, **zero)
    current = [frames(retreat=.03, drop_center=True, near=True,
                      meta={'brightness': .2, 'contrast': .8,
                            'spray_active': True, 't_off': np.inf})]
    fixed = PerceptionSession([1., 0, 0], config_fixed)
    fixed.set_baseline([frames()])
    degenerated = PerceptionSession([1., 0, 0], config_zero)
    degenerated.set_baseline([frames(meta={'brightness': .2, 'contrast': .8,
                                           'spray_active': True, 't_off': np.inf})])
    assert_state_equal(
        fixed.baseline_.state(config_fixed.minimum_observations,
                              config_fixed.maximum_sigma),
        degenerated.baseline_.state(config_zero.minimum_observations,
                                    config_zero.maximum_sigma), 'baseline')
    assert_change_equal(fixed.evaluate(current)['change'],
                        degenerated.evaluate(current)['change'], 'evaluate')


def test_features_do_not_need_labels():
    """特征与管线在没有仿真标签的快照上可运行；元数据缺失取中性默认。"""
    snapshot = frames(drop_center=True, near=True)[0]
    assert not any('label' in key or 'feature' in key for key in snapshot)
    frame = WallFrame.from_normal(np.array([1., 0, 0]), np.array([-1., 0, 0]))
    aligned = [aligned_sensor(s, 'depth', 1.0) for s in frames()]
    expected = view_expected_masks([a[0] for a in aligned], frame, 0.1)
    # 无元数据 → 中性默认；异常快照也能算出有限特征（不触碰标签）。
    features = observable_features(snapshot, 'depth', expected[0])
    assert set(features) == {'drop_rate', 'near_false_rate', 'brightness',
                            'contrast', 'spray_factor'}
    assert all(np.isfinite(value) for value in features.values())
    assert features['brightness'] == features['contrast'] == 1.0
    assert features['spray_factor'] == 0.0
    # 干净快照下丢点率与近距回波率均为 0。
    clean = observable_features(frames()[0], 'depth', expected[0])
    assert clean == {'drop_rate': 0.0, 'near_false_rate': 0.0,
                     'brightness': 1.0, 'contrast': 1.0, 'spray_factor': 0.0}
    # 端到端：degradation 配置在无标签快照上完整跑通基线 + 评估。
    config = PerceptionConfig(**BASE, sigma_source='degradation')
    session = PerceptionSession([1., 0, 0], config)
    session.set_baseline([frames()])
    report = session.evaluate([frames(retreat=.03, drop_center=True)])
    assert report['report']['assessment']['status'] in (
        'achieved', 'not_achieved', 'insufficient_evidence')


def test_drop_rate_counts_only_task_expected_rays():
    """丢点率分母 = 任务区内预期有回波的射线；任务区外的 NaN 不计。"""
    frame = WallFrame.from_normal(np.array([1., 0, 0]), np.array([-1., 0, 0]))
    # 预期掩码来自干净序列（上一帧有回波），当前帧出现丢点/近距回波。
    clean = frames()
    aligned = [aligned_sensor(s, 'depth', 1.0) for s in clean]
    expected = view_expected_masks([a[0] for a in aligned], frame, 0.1)
    features = observable_features(
        frames(drop_center=True, drop_corner=True)[0], 'depth', expected[0])
    # 中心像素（任务区内）计 1 个丢点；角落像素（任务区外）不计。
    assert features['drop_rate'] == pytest.approx(1.0 / int(expected[0].sum()))
    assert 0. < features['drop_rate'] < 0.05
    # 近距回波率同分母（不区分真假）。
    near_features = observable_features(frames(near=True)[0], 'depth', expected[0])
    assert near_features['near_false_rate'] == pytest.approx(
        1.0 / int(expected[0].sum()))


def test_gain_monotone_in_each_feature():
    """g() 对每个退化特征单调不减（权重非负保证，经 observable_features 组合）。"""
    base_meta = {'brightness': 1.0, 'contrast': 1.0,
                 'spray_active': False, 't_off': np.inf}
    frame = WallFrame.from_normal(np.array([1., 0, 0]), np.array([-1., 0, 0]))
    aligned = [aligned_sensor(s, 'depth', 1.0) for s in frames()]
    expected = view_expected_masks([a[0] for a in aligned], frame, 0.1)
    params = degradation_params(PerceptionConfig(**BASE), 'depth')

    def gain(snapshot, meta):
        return effective_sigma_gain(
            observable_features(snapshot, 'depth', expected[0], meta=meta), params)

    # 丢点率单调：逐个像素丢点。
    gains = []
    for count in range(4):
        depth = np.full((41, 41), 1.0)
        depth.reshape(-1)[21 * 41 + 20:21 * 41 + 20 + count] = np.nan
        snapshot = dict(frames()[0], depth=depth)
        gains.append(gain(snapshot, base_meta))
    assert all(a <= b for a, b in zip(gains, gains[1:]))
    # 近距回波率单调：逐个像素加近距回波。
    gains = []
    for count in range(4):
        depth = np.full((41, 41), 1.0)
        depth.reshape(-1)[20 * 41 + 20:20 * 41 + 20 + count] = 0.3
        snapshot = dict(frames()[0], depth=depth)
        gains.append(gain(snapshot, base_meta))
    assert all(a <= b for a, b in zip(gains, gains[1:]))
    # 昏暗单调：亮度/对比度下降，g 不减。
    gains = [gain(frames()[0], {**base_meta, 'brightness': b, 'contrast': c})
             for b, c in ((1., 1.), (.5, 1.), (.1, 1.), (.1, .5))]
    assert all(a <= b for a, b in zip(gains, gains[1:]))
    # 喷雾单调：喷射中 ≥ 刚停喷 ≥ 停喷更久 ≥ 从未喷射。
    gains = [gain(frames()[0], {**base_meta, **meta})
             for meta in ({'spray_active': True, 't_off': np.inf},
                          {'spray_active': False, 't_off': 0.},
                          {'spray_active': False, 't_off': 4.},
                          {'spray_active': False, 't_off': np.inf})]
    assert all(a >= b for a, b in zip(gains, gains[1:]))


def test_dim_lighting_raises_camera_sigma_only():
    """昏暗时相机 σ 变大、LiDAR σ 不变（lidar_w_light=0）。"""
    config = PerceptionConfig(**BASE)
    frame = WallFrame.from_normal(np.array([1., 0, 0]), np.array([-1., 0, 0]))
    sequence = frames()
    aligned = [aligned_sensor(s, 'depth', 1.0) for s in sequence]
    expected = view_expected_masks([a[0] for a in aligned], frame, 0.1)
    normal = {'brightness': 1.0, 'contrast': 1.0,
              'spray_active': False, 't_off': np.inf}
    dim = {'brightness': 0.1, 'contrast': 1.0,
           'spray_active': False, 't_off': np.inf}
    camera_normal = sigma_gains(sequence, 'depth', aligned, frame, 0.1,
                                degradation_params(config, 'depth'))
    camera_dim = sigma_gains([dict(s, meta=dim) for s in sequence], 'depth',
                             aligned, frame, 0.1,
                             degradation_params(config, 'depth'))
    assert np.all(camera_dim > camera_normal)
    lidar_aligned = [aligned_sensor(s, 'lidar', 1.0) for s in sequence]
    lidar_expected = view_expected_masks([a[0] for a in lidar_aligned], frame, 0.1)
    assert lidar_expected  # 掩码口径对 LiDAR 同样成立
    lidar_normal = sigma_gains(sequence, 'lidar', lidar_aligned, frame, 0.1,
                               degradation_params(config, 'lidar'))
    lidar_dim = sigma_gains([dict(s, meta=dim) for s in sequence], 'lidar',
                            lidar_aligned, frame, 0.1,
                            degradation_params(config, 'lidar'))
    assert np.array_equal(lidar_dim, lidar_normal)


def test_model_variance_mode_semantics():
    """noise_aware 剔除测量噪声（代理 C 诊断 2）；legacy 保持旧语义。

    纯测量噪声的格：legacy 把残差方差（≈噪声）记成模型不确定性，noise_aware
    只记超出测量方差的部分，此处恒为 0。legacy 默认逐位不变由
    test_fixed_matches_legacy_bitwise 覆盖。
    """
    frame = WallFrame.from_normal(np.array([1., 0, 0]), np.array([-1., 0, 0]))
    rng = np.random.default_rng(0)
    claimed_sigma = 0.01      # 管线给出的测量 σ（方差 1e-4）
    height_scatter = 0.001    # 真实几何散布远小于测量噪声
    legacy = HeightMap(frame, 0.2, 0.02, model_variance_mode='legacy')
    aware = HeightMap(frame, 0.2, 0.02, model_variance_mode='noise_aware')
    for _ in range(3):
        uv = rng.uniform(-0.08, 0.08, size=(2000, 2))
        heights = rng.normal(0., height_scatter, 2000)
        world = (frame.origin + uv[:, :1] * frame.axes[:, 0]
                 + uv[:, 1:2] * frame.axes[:, 1] + heights[:, None] * frame.axes[:, 2])
        directions = np.tile(-frame.axes[:, 2], (2000, 1))
        sigma = np.full(2000, claimed_sigma)
        legacy.integrate(world, directions, sigma)
        aware.integrate(world, directions, sigma)
    # legacy：噪声被记成模型不确定性（>0）；noise_aware：超出量为负 → 0。
    assert legacy.model_variance_.max() > 1e-8
    assert aware.model_variance_.max() == 0.0
    assert np.all(aware.model_variance_ <= legacy.model_variance_)
    # 语义修正只降 σ（有效格不再对丢点率反向敏感），不改高度与计数。
    legacy_state = legacy.state(2, 0.04)
    aware_state = aware.state(2, 0.04)
    both = np.isfinite(legacy_state['sigma']) & np.isfinite(aware_state['sigma'])
    assert both.any()
    assert np.all(aware_state['sigma'][both] <= legacy_state['sigma'][both] + 1e-15)
    for key in ('height', 'count', 'points'):
        assert np.array_equal(legacy_state[key], aware_state[key],
                              equal_nan=True), key


def test_config_defaults_and_validation():
    """sigma_source 默认 fixed（D3 逐位一致的前提）；权重默认取 YAML 初值。"""
    config = PerceptionConfig()
    assert config.sigma_source == 'fixed'
    assert config.model_variance_mode == 'legacy'
    for sensor, key in (('camera', 'camera'), ('lidar', 'lidar')):
        defaults = DEGRADATION_PARAMS[key]
        for name in ('w_drop', 'w_false', 'w_light', 'w_spray'):
            assert getattr(config, f'{key}_{name}') == getattr(defaults, name)
    with pytest.raises(ValueError):
        PerceptionConfig(**BASE, sigma_source='adaptive')
    with pytest.raises(ValueError):
        PerceptionConfig(**BASE, camera_w_drop=-0.1)
    with pytest.raises(ValueError):
        PerceptionConfig.from_dict({**BASE, 'sigma_source': 'degradation',
                                    'camera_w_spray': -0.5})
    with pytest.raises(ValueError):
        PerceptionConfig.from_dict({**BASE, 'sigma_source': 'adaptive'})
    with pytest.raises(ValueError):
        PerceptionConfig(**BASE, model_variance_mode='subtract')
    assert PerceptionConfig.from_dict(
        {**BASE, 'sigma_source': 'degradation'}).sigma_source == 'degradation'


def test_v21_near_above_wiring(tmp_path):
    """v2.1 断面接线回归（G1 收尾修复）：七类装配与 hard/near_above 语义。

    - v2.1 模式（section_dir 与 cache_dir 不同）：hard 只认 section_dir 的新
      难判负轨迹（缺失时记 missing，不回落旧 hard）；near_above 回落旧 hard
      缓存（决策 D6：旧 hard 改名 near_above）。
    - 默认路径（section_dir=None）：labels 仍为 SECTION_LABELS 六类，行为不变。
    """
    sys.path.insert(0, str(Path(__file__).parents[3]))
    from experiments.common import perception_eval as pe

    shape = (2, 2, 2)
    base = np.zeros(shape, np.float32)
    phi_legacy = [base, base + 1., base + 2.]
    phi_old_hard = base + 10.
    phi_new_hard_last = base + 20.
    cache_dir = tmp_path / 'cache'
    section_dir = tmp_path / 'sections_v2.1'
    split, name = 'test', 'sc_test_000'
    (cache_dir / split).mkdir(parents=True)
    (section_dir / split).mkdir(parents=True)
    # 旧三断面缓存（legacy npz，格式同 load_scenario_sections 的读取约定）
    np.savez(cache_dir / split / f'{name}.npz', n=3,
             counts=np.array([0., 10., 20.]),
             **{f'phi_{i}': phi for i, phi in enumerate(phi_legacy)})
    # 旧 hard 轨迹（v2.1 语义中它是 near_above 的来源）
    pe.save_section_cache(
        pe.section_cache_path(name, split, cache_dir, 'hard'), 'hard',
        {'phis': [phi_old_hard], 'counts': [21.], 'truth_fractions': [.95],
         'through_cut': False, 'shots': 1})
    # 旧续跑轨迹（shots）：below/above 来源
    pe.save_section_cache(
        pe.section_cache_path(name, split, cache_dir, 'shots'), 'shots',
        {'phis': [base + 3., base + 4.], 'counts': [20., 21.],
         'truth_fractions': [.86, .92], 'through_cut': False, 'shots': 1})
    # 新难判负轨迹（v2.1）：装配取 phis[-1]（选中快照追加在末尾的缓存契约）
    pe.save_section_cache(
        pe.section_cache_path(name, split, section_dir, 'hard'), 'hard',
        {'phis': [base + 15., phi_new_hard_last], 'counts': [3., 4.],
         'truth_fractions': [.8, .85], 'through_cut': False, 'shots': 2})

    # 1) v2.1 模式：七类齐全；hard 取新轨迹末快照，near_above 回落旧 hard。
    ordered, missing = pe.load_scenario_sections(
        cache_dir, split, name, shape, section_dir=section_dir)
    labels = [label for label, _, _ in ordered]
    assert labels == list(pe.SECTION_LABELS_V21)
    assert not missing
    by_label = {label: phi for label, phi, _ in ordered}
    assert np.array_equal(by_label['hard'], phi_new_hard_last)
    assert np.array_equal(by_label['near_above'], phi_old_hard)

    # 2) 新 hard 缺失：hard 记 missing 且不回落旧 hard；near_above 仍回落。
    (section_dir / split / f'{name}.hard.npz').unlink()
    ordered, missing = pe.load_scenario_sections(
        cache_dir, split, name, shape, section_dir=section_dir)
    labels = [label for label, _, _ in ordered]
    assert 'hard' not in labels and 'hard' in missing
    assert 'near_above' in labels
    by_label = {label: phi for label, phi, _ in ordered}
    assert np.array_equal(by_label['near_above'], phi_old_hard)

    # 3) 默认路径（section_dir=None）：仍为六类，hard 是旧 hard，行为不变。
    ordered, missing = pe.load_scenario_sections(cache_dir, split, name, shape)
    labels = [label for label, _, _ in ordered]
    assert labels == list(pe.SECTION_LABELS)
    by_label = {label: phi for label, phi, _ in ordered}
    assert np.array_equal(by_label['hard'], phi_old_hard)

    # 4) 新 hard 轨迹存在但 selected_index=-1（条件凑不上、未选中一发）：
    #    按缺失处理，不能把末发几何当成难判负断面（val 20/30 的成因）。
    with open(section_dir / split / f'{name}.hard.npz', 'wb') as handle:
        np.savez_compressed(
            handle, format_version=2, kind='hard', n=2,
            counts=np.array([3., 4.]), truth_fractions=np.array([.8, .85]),
            through_cut=False, shots=2, selected_index=-1,
            near_fractions=np.array([.1, .1]), target_factor=.92,
            phi_0=base + 15., phi_1=base + 20.)
    ordered, missing = pe.load_scenario_sections(
        cache_dir, split, name, shape, section_dir=section_dir)
    labels = [label for label, _, _ in ordered]
    assert 'hard' not in labels and 'hard' in missing
    assert 'near_above' in labels
