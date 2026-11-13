"""E4 主动观测规划（ch4_nbv/common.py）单测：全合成数据，不跑仿真。

覆盖：判决增益单调性、运动时间不可达处理、停止判据边界、快照缓存读写与
损坏重建、真值/感知判决口径一致（同公式同 k=1.96）、小型策略回合冒烟
（stub 会话，验证记录口径与预算约束）。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parents[3]))

from algorithms.perception.assessment import assess  # noqa: E402
from algorithms.perception.config import PerceptionConfig  # noqa: E402
from algorithms.perception.wall_frame import WallFrame  # noqa: E402
from experiments.ch4_nbv import common  # noqa: E402


def _config():
    return PerceptionConfig.from_dict({
        'diameter': .4, 'required_depth': .05, 'required_fraction': .9,
        **common.E4_PERCEPTION})


def _frame():
    return WallFrame.from_normal(np.array([1.15, 0., .35]),
                                 np.array([-.866, 0., .5]))


def _change(shape, delta, sigma, valid):
    return {'delta': np.full(shape, delta, float),
            'sigma': np.full(shape, sigma, float),
            'valid': np.full(shape, valid, bool)}


def test_decision_gain_nonnegative_and_monotone():
    """增益 ≥ 0；可见掩码超集增益不减；不可见视点增益为 0。"""
    config, frame = _config(), _frame()
    area = common.area_weights(frame, config)
    shape = area.shape
    # δ 略低于阈值（z=−0.5）：σ 收窄使 |z| 增大、歧义下降 → 正增益。
    # （δ 恰在阈值上时 z=0 与 σ 无关，增益恒为 0，这是公式性质，不在本测断言。）
    change = _change(shape, .045, .01, True)
    full = np.ones(shape, bool)
    half = np.zeros(shape, bool)
    half[:shape[0]//2] = True
    positions = {'up_0p8': np.array([1.15, 0., 1.2]),
                 'down_0p8': np.array([1.15, 0., -.2])}
    visibility = {'up_0p8': full, 'down_0p8': half}
    scores = common.decision_gain_scores(change, frame, positions, visibility,
                                         config, area)
    assert scores['up_0p8']['gain'] > 0
    assert scores['up_0p8']['gain'] >= scores['down_0p8']['gain'] >= 0
    empty = common.decision_gain_scores(
        change, frame, positions, {'up_0p8': np.zeros(shape, bool),
                                   'down_0p8': np.zeros(shape, bool)},
        config, area)
    assert empty['up_0p8']['gain'] == 0.


def test_decision_gain_threshold_ambiguity():
    """远离阈值（歧义≈0）的格增益≈0；未知格的可靠新观测给正增益。"""
    config, frame = _config(), _frame()
    area = common.area_weights(frame, config)
    shape = area.shape
    far = _change(shape, .5, .001, True)      # z 很大：歧义≈0
    positions = {'up_0p8': np.array([1.15, 0., 1.2])}
    visibility = {'up_0p8': np.ones(shape, bool)}
    scores = common.decision_gain_scores(far, frame, positions, visibility,
                                         config, area)
    assert scores['up_0p8']['gain'] < 1e-6
    unknown = _change(shape, np.nan, np.nan, False)
    scores = common.decision_gain_scores(unknown, frame, positions, visibility,
                                         config, area, unknown_residual=.5)
    # 未知格歧义 1 → 0.5；可靠与否由预测 σ_v 与 maximum_sigma 比较。
    assert scores['up_0p8']['gain'] > 0
    assert scores['up_0p8']['reliable_new'] >= 0


def test_motion_model():
    """同视点 0 秒；不可达给大代价；关节模式对称且随距离增长。"""
    specs = {
        'a': {'reachable': True, 'joints': [0., 0.],
              'tf_depth': np.r_[np.zeros(3), np.array([0., 0., 0., 1.])]},
        'b': {'reachable': True, 'joints': [1., 0.],
              'tf_depth': np.r_[np.array([1., 0., 0.]), np.array([0., 0., 0., 1.])]},
        'c': {'reachable': False, 'joints': None,
              'tf_depth': np.r_[np.zeros(3), np.array([0., 0., 0., 1.])]},
    }
    motion = common.MotionModel(specs)
    assert motion.time('a', 'a') == 0.
    assert motion.time('a', 'c') == common.UNREACHABLE_COST_S
    assert motion.time('c', 'a') == common.UNREACHABLE_COST_S
    assert motion.time('a', 'b') == pytest.approx(motion.time('b', 'a'))
    assert motion.time('a', 'b') == pytest.approx(1./1.5 + 1.0)
    assert motion.time(None, 'a') == pytest.approx(1.0)
    euclidean = common.MotionModel(specs, mode='euclidean')
    assert euclidean.time('a', 'b') == pytest.approx(1./0.5 + 1.0)
    assert euclidean.time('a', 'c') == common.UNREACHABLE_COST_S
    with pytest.raises(ValueError):
        common.MotionModel(specs, mode='teleport')


def test_sequential_stop_boundaries():
    """停止判据：达标即停、增益阈值边界、两侧都跨不过才 cannot_cross。"""
    reason = common.sequential_stop_reason('achieved', 1., 0.02, 1., 1., .9)
    assert reason == 'achieved'
    assert common.sequential_stop_reason('not_achieved', .0199, 0.02, 1., 1., .9) \
        == 'low_gain'
    assert common.sequential_stop_reason('not_achieved', .02, 0.02, 1., 1., .9) is None
    # 乐观下界够不到 achieved、悲观上界又 ≥ required：两侧都跨不过。
    assert common.sequential_stop_reason(
        'not_achieved', .5, 0.02, .5, .95, .9) == 'cannot_cross'
    # 乐观下界 ≥ required：还能翻成 achieved，不停。
    assert common.sequential_stop_reason(
        'not_achieved', .5, 0.02, .9, .95, .9) is None
    # 悲观上界 < required：还能翻成 not_achieved，不停。
    assert common.sequential_stop_reason(
        'insufficient_evidence', .5, 0.02, .5, .8, .9) is None


def test_crossability_bounds():
    """跨越界：可靠新观测进乐观下界、从悲观上界剔除。"""
    config, frame = _config(), _frame()
    area = common.area_weights(frame, config)
    shape = area.shape
    change = _change(shape, np.nan, np.nan, False)   # 全未知
    sigma_v = np.full(shape, .005)                   # 预测可靠
    visible = np.ones(shape, bool)
    optimistic, pessimistic = common.crossability_bounds(
        change, area, visible, config, sigma_v)
    assert optimistic == pytest.approx(1.)
    assert pessimistic == pytest.approx(0.)
    optimistic, pessimistic = common.crossability_bounds(
        change, area, np.zeros(shape, bool), config, sigma_v)
    assert optimistic == pytest.approx(0.)
    assert pessimistic == pytest.approx(1.)


def test_cache_roundtrip_and_corruption(tmp_path):
    """缓存写读一致；损坏文件返回 None（调用方重建）。"""
    entries = {}
    for view in ('front_0p8', 'up_0p8'):
        snapshots = []
        for frame_index in range(3):
            snapshots.append({
                'depth': np.full((4, 5), .8 + .01*frame_index, np.float32),
                'lidar_local': np.zeros((6, 3), np.float32),
                'K': np.eye(3), 'tf_depth': np.arange(7.),
                'tf_lidar': np.arange(7.),
                'image_shape': (4, 5),
                'depth_stamp': np.array([frame_index, 0], np.int64),
                'lidar_stamp': np.array([frame_index, 0], np.int64),
                'meta': {'brightness': .5, 'contrast': .2,
                         'spray_active': False, 't_off': np.inf},
            })
        entries[view] = snapshots
    visibility = {'front_0p8': np.ones((4, 5), bool)}
    path = tmp_path/'x.npz'
    common.save_snapshots(path, entries, truth_pristine=np.zeros((8, 8)),
                          truth_current=np.ones((8, 8)), visibility=visibility)
    loaded = common.load_snapshots(path)
    assert loaded is not None
    assert set(loaded['entries']) == set(entries)
    assert loaded['entries']['front_0p8'][2]['depth'][0, 0] == pytest.approx(.82)
    assert loaded['entries']['front_0p8'][0]['meta']['brightness'] == .5
    assert loaded['visibility']['front_0p8'].all()
    assert loaded['truth_current'].shape == (8, 8)
    path.write_bytes(b'corrupted')
    assert common.load_snapshots(path) is None
    assert common.load_snapshots(tmp_path/'missing.npz') is None


def test_truth_assess_same_口径():
    """真值判决与感知 assess 同公式同 k=1.96（σ=0），阈值/比例口径一致。"""
    config, frame = _config(), _frame()
    pristine = np.zeros((100, 100))
    current = np.full((100, 100), -.06)          # 退缩 6 cm：全达标
    truth = common.truth_assess(pristine, current, frame, config)
    assert truth['status'] == 'achieved'
    assert truth['fraction'] == pytest.approx(1.)
    direct = assess({'delta': truth['delta'], 'sigma': np.zeros_like(truth['delta']),
                     'valid': np.ones_like(truth['delta'], bool)},
                    truth['area'], config.required_depth, config.required_fraction,
                    common.TRUTH_K)
    assert direct['status'] == truth['status']
    assert direct['fraction_lower'] == pytest.approx(truth['fraction'])
    # 一半 4 cm（阈下）：上界 < required → not_achieved。
    current = np.full((100, 100), -.04)
    current[:50] = -.06
    truth = common.truth_assess(pristine, current, frame, config)
    assert truth['status'] == 'not_achieved'
    assert 0. < truth['fraction'] < config.required_fraction


class _StubSession:
    """duck-typed 会话：观测越多判决越确定（合成数据，不跑建图）。"""

    def __init__(self):
        self.groups = []

    def evaluate(self, groups):
        self.groups = [list(g) for g in groups]
        return self._result()

    def observe(self, groups):
        self.groups += [list(g) for g in groups]
        return self._result()

    def _result(self):
        status = 'insufficient_evidence' if len(self.groups) < 2 else 'not_achieved'
        shape = (50, 50)
        change = _change(shape, .04, .005, True)
        state = {'sigma': np.full(shape, .01), 'coverage': np.full(shape, 2),
                 'height': np.zeros(shape)}
        return {'report': {'assessment': {'status': status}},
                'change': change, 'current': state}


def _episode_setup():
    config, frame = _config(), _frame()
    area = common.area_weights(frame, config)
    view_positions = {
        'front_0p8': np.array([1.15, 0., 1.15]),
        'up_0p8': np.array([1.15, 0., 1.25]),
        'down_0p8': np.array([1.15, 0., 1.05]),
        'left_0p8': np.array([1.25, 0., 1.15]),
    }
    specs = {name: {'reachable': True, 'joints': [float(i), 0.],
                    'tf_depth': np.r_[position, np.array([0., 0., 0., 1.])]}
             for i, (name, position) in enumerate(view_positions.items())}
    visibility = {name: np.ones(area.shape, bool) for name in view_positions}
    snapshots = {name: [{'depth': None}] for name in view_positions}
    return config, frame, area, view_positions, specs, visibility, snapshots


def test_run_episode_fixed_and_random():
    """回合记录口径：预算遵守、判决轨迹、views_to_correct 与删失。"""
    config, frame, area, positions, specs, visibility, snapshots = _episode_setup()
    motion = common.MotionModel(specs)
    candidates = ['up_0p8', 'down_0p8', 'left_0p8']
    kwargs = dict(truth_status='not_achieved', config=config, area=area, frame=frame,
                  view_positions=positions, visibility=visibility, motion=motion,
                  candidates=candidates, budget=2)
    fixed = common.run_episode(common.make_policy('fixed'), _StubSession(), snapshots,
                               **kwargs)
    assert fixed['views'] == ['front_0p8']
    assert fixed['stop_reason'] == 'fixed_single_view'
    assert fixed['verdict'] == 'insufficient_evidence'
    assert fixed['censored'] and fixed['views_to_correct'] == 3   # budget+1 删失
    assert not fixed['correct'] and not fixed['false_achieved']
    assert fixed['insufficient']

    random_policy = common.make_policy('random', seed=7)
    episode = common.run_episode(random_policy, _StubSession(), snapshots, **kwargs)
    assert episode['n_views'] == 3 and episode['extra_views'] == 2
    assert len(episode['verdict_trace']) == 3
    assert set(episode['views'][1:]) <= set(candidates)
    assert episode['stop_reason'] == 'budget'
    assert episode['verdict'] == 'not_achieved'
    assert episode['correct'] and episode['views_to_correct'] == 2
    assert episode['motion_time_s'] > 0
    for key in ('policy', 'scenario', 'section', 'level', 'lighting', 'noise_gear'):
        assert key in episode or key in ('scenario', 'section', 'level',
                                         'lighting', 'noise_gear')


def test_run_episode_meta_and_record_keys():
    """记录键齐全（manifest/summary 复算所需字段都在）。"""
    config, frame, area, positions, specs, visibility, snapshots = _episode_setup()
    motion = common.MotionModel(specs)
    record = common.run_episode(
        common.make_policy('full'), _StubSession(), snapshots,
        truth_status='not_achieved', config=config, area=area, frame=frame,
        view_positions=positions, visibility=visibility, motion=motion,
        candidates=['up_0p8', 'down_0p8'], budget=2,
        meta={'scenario': 'sc_test_000', 'section': 's0', 'level': 'none',
              'lighting': 'normal', 'noise_gear': 1.0, 'family': 'single',
              'split': 'test', 'wall': 20, 'experiment': 'E4.test'})
    for key in ('policy', 'views', 'n_views', 'extra_views', 'motion_time_s',
                'wall_time_s', 'verdict', 'truth', 'verdict_trace', 'stop_reason',
                'correct', 'false_achieved', 'insufficient', 'views_to_correct',
                'censored', 'budget', 'scenario', 'section', 'level', 'lighting',
                'noise_gear'):
        assert key in record
    assert json.dumps(record, default=float)   # 可序列化


def test_estimate_noise_factor():
    """退化因子：σ 观测/模型比的中位数，截断 [0.25, 8]。"""
    config, frame = _config(), _frame()
    shape = (50, 50)
    reference = np.array([1.15, 0., 1.15])
    model = common.predict_view_sigma(frame, reference, config, 1.0)
    state = {'sigma': model*3., 'coverage': np.full(shape, 2)}
    factor = common.estimate_noise_factor(state, frame, config, reference)
    assert factor == pytest.approx(3., rel=.2)
    state = {'sigma': model*100., 'coverage': np.full(shape, 2)}
    assert common.estimate_noise_factor(state, frame, config, reference) == 8.
    state = {'sigma': model*.01, 'coverage': np.full(shape, 2)}
    assert common.estimate_noise_factor(state, frame, config, reference) == .25


def test_policy_presets():
    """预设映射覆盖消融臂；oracle 停止条件只认真值一致。"""
    for name in ('fixed', 'random', 'volume_ig', 'volume_ig_motion', 'decision_gain',
                 'decision_gain_motion', 'full', 'full_no_stop', 'full_no_degradation',
                 'full_no_motion', 'full_no_decision', 'oracle_upper'):
        assert common.make_policy(name) is not None
    full = common.make_policy('full')
    assert full.mode == 'decision' and full.motion_norm and full.degradation \
        and full.sequential_stop
    no_stop = common.make_policy('full_no_stop')
    assert not no_stop.sequential_stop
    assert common.make_policy('full_no_decision').mode == 'volume'
    assert common.make_policy('oracle_upper').stop_when_correct
    with pytest.raises(ValueError):
        common.make_policy('unknown_arm')
