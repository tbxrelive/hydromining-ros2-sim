"""E3-v2 断面构造与统计口径的单测（修订计划第 4、5 节）。

覆盖：区间边界、断面挑选与装配、轨迹缓存读写与损坏处理、补足工况确定性、
公共格集误差、聚类区间、确认率、McNemar/聚类置换、保形校准边界，
以及"去 σ"消融对未知格的单变量修正。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parents[3]))

from algorithms.perception.assessment import assess  # noqa: E402
from experiments.ch3_perception.e3_v2_analysis import classify  # noqa: E402
from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common.stats import (  # noqa: E402
    cluster_bootstrap_ci, cluster_permutation_test, clustered_rate,
    common_cell_metrics, confirmation_rate, conformal_margin,
    confusion_matrix_3class, mcnemar_test)


def test_interval_boundaries():
    """below 为半开区间、above 为闭区间。"""
    assert pe.interval_hit('below', .80) and pe.interval_hit('below', .8999)
    assert not pe.interval_hit('below', .90)
    assert pe.interval_hit('above', .90) and pe.interval_hit('above', .95)
    assert not pe.interval_hit('above', .9501)


def test_select_interval_sections():
    """below 取最大（最接近 0.90 未达标）、above 取最小（刚好达标）。"""
    picked = pe.select_interval_sections([0., .5, .85, .88, .91, .94, .99])
    assert picked == {'below': 3, 'above': 4}
    assert pe.select_interval_sections([0., .99]) == {'below': None, 'above': None}


def test_assemble_sections_marks_missing():
    phi = np.zeros((2, 2, 2))
    legacy = [phi, phi + 1., phi + 2.]
    shots = {'phis': [phi + 3., phi + 4.], 'counts': [20., 21.],
             'truth_fractions': [.86, .92]}
    hard = {'phis': [phi + 5.], 'counts': [21.], 'truth_fractions': [.5]}
    sections, missing = pe.assemble_sections(legacy, shots, hard, [0., 10., 20.])
    assert set(sections) == set(pe.SECTION_LABELS) and not missing
    assert sections['below']['phi'] is shots['phis'][0]
    assert sections['above']['phi'] is shots['phis'][1]
    assert sections['hard']['truth_fraction'] == .5
    sections, missing = pe.assemble_sections([phi], None, None, None)
    assert set(sections) == {'s0'}
    assert {'s50', 's100', 'below', 'above', 'hard'} <= set(missing)


def test_section_cache_roundtrip_and_corruption(tmp_path):
    phi = np.zeros((3, 3, 3), np.float32)
    trajectory = {'phis': [phi, phi + 1.], 'counts': [0., 1.],
                  'truth_fractions': [.1, .2], 'through_cut': False, 'shots': 1}
    path = pe.section_cache_path('sc_test_999', 'test', tmp_path, 'shots')
    pe.save_section_cache(path, 'shots', trajectory)
    loaded = pe.load_section_cache(path, 'shots', phi.shape)
    assert loaded['shots'] == 1 and len(loaded['phis']) == 2
    assert pe.load_section_cache(path, 'hard', phi.shape) is None
    assert pe.load_section_cache(path, 'shots', (4, 4, 4)) is None
    path.write_bytes(b'not a zip file')
    assert pe.load_section_cache(path, 'shots', phi.shape) is None


def test_plan_supplement_and_supplement_determinism():
    plan = pe.plan_supplement({'s0': 30, 's50': 30, 's100': 30,
                               'below': 10, 'above': 28, 'hard': 30})
    assert plan['shortfall']['below'] == 20
    assert plan['shortfall']['above'] == 2
    assert plan['needed'] == 12 and plan['capped']  # 上限 12
    first = pe.supplement_scenarios(4, 0)
    second = pe.supplement_scenarios(4, 0)
    assert [scenario.name for scenario, _ in first] == \
        [scenario.name for scenario, _ in second]
    library_names = {scenario.name for split in ('val', 'test')
                     for scenario in pe.split_scenarios(split)}
    assert all(name not in library_names for name, _ in first)
    walls = {'val': set(pe.split_seeds('val')), 'test': set(pe.split_seeds('test'))}
    for order, (_, wall) in enumerate(first):
        assert wall in walls[('val', 'test')[order % 2]]


def test_common_cell_metrics_uses_intersection():
    errors_a = np.array([1., -1., 2., 4.])
    errors_b = np.array([1., -1., 2., 4.])
    mask_a = np.array([True, True, True, False])
    result = common_cell_metrics({'a': (errors_a, mask_a),
                                  'b': (errors_b, np.ones(4, bool))})
    assert result['common_cells'] == 3
    assert result['a']['p95_m'] == pytest.approx(
        float(np.percentile(np.abs(errors_a[:3]), 95)))
    assert result['a']['own_cells'] == 3 and result['b']['own_cells'] == 4


def test_cluster_interval_confirmation_and_tests():
    values = np.array([1., 1.1, 2., 2.1])
    clusters = np.array(['a', 'a', 'b', 'b'])
    low, high = cluster_bootstrap_ci(values, clusters, resamples=200)
    assert low <= 1.55 <= high
    rate = clustered_rate([1, 0, 0, 1], clusters, resamples=100)
    assert rate['hits'] == 2 and rate['n_clusters'] == 2 and rate['cluster_hits'] == 2
    assert rate['cluster_wilson_ci'][0] > 0
    report = confirmation_rate(['achieved', 'not_achieved'], ['achieved', 'achieved'])
    assert report['rate'] == pytest.approx(.5)
    assert confirmation_rate(['achieved'], ['not_achieved'])['rate'] is None
    paired = mcnemar_test([1, 0, 0], [0, 1, 0])
    assert paired['b'] == 1 and paired['c'] == 1
    assert mcnemar_test([1, 0], [1, 0])['p_value'] == 1.
    permutation = cluster_permutation_test([1., 2.], [1., 2.], ['a', 'b'],
                                           resamples=100)
    assert permutation['p_value'] == 1.


def test_conformal_margin_feasibility_boundary():
    feasible = conformal_margin(list(np.linspace(-.2, .2, 19)), alpha=.05)
    assert feasible['feasible'] and np.isfinite(feasible['margin_c'])
    infeasible = conformal_margin(list(np.linspace(-.2, .2, 18)), alpha=.05)
    assert not infeasible['feasible'] and infeasible['margin_c'] == float('inf')


def test_conformal_margin_effective_threshold_and_strict_rule():
    """n=19 可行、门槛 = 0.90 + c；最大验证分数本身（分数 = c）不判达标（D5）。"""
    scores = [i/16 for i in range(-18, 1)]  # 19 个工况，最大恰为 0
    result = conformal_margin(scores, alpha=.05)
    assert result['feasible'] and result['k'] == 19
    assert result['margin_c'] == pytest.approx(0.)
    assert result['effective_threshold'] == pytest.approx(.9)
    top = {'fraction_lower': .9, 'fraction_upper': 1.}  # 分数 = c 的断面
    assert classify(top, result['margin_c']) == 'insufficient_evidence'
    assert classify({'fraction_lower': .95, 'fraction_upper': 1.},
                    result['margin_c']) == 'achieved'


def test_classify_three_class_rules():
    """三分类规则与 c⁺ 裁剪（D4 主口径、原始 c 敏感性；D5 严格大于）。"""
    top = {'fraction_lower': .95, 'fraction_upper': 1.}
    assert classify(top, -.02) == 'achieved'              # c⁺ = 0，0.05 > 0
    assert classify(top, .06) == 'insufficient_evidence'  # 0.05 ≤ 0.06
    assert classify({'fraction_lower': .1, 'fraction_upper': .8},
                    0.) == 'not_achieved'
    assert classify({'fraction_lower': .1, 'fraction_upper': .95},
                    0.) == 'insufficient_evidence'
    near = {'fraction_lower': .895, 'fraction_upper': 1.}
    assert classify(near, -.02, clip_negative=False) == 'achieved'
    assert classify(near, -.02) == 'insufficient_evidence'


def test_confusion_matrix_3class_counts_and_intervals():
    """三分类混淆矩阵：行数/占比/工况级 Wilson 区间；非法标签报错。"""
    truths = ['achieved', 'achieved', 'not_achieved', 'not_achieved', 'not_achieved']
    verdicts = ['achieved', 'insufficient_evidence', 'insufficient_evidence',
                'not_achieved', 'achieved']
    clusters = ['a', 'a', 'a', 'b', 'b']
    result = confusion_matrix_3class(truths, verdicts, clusters)
    assert result['rows'] == 5
    cell = result['matrix']['achieved']['achieved']
    assert cell['rows'] == 1 and cell['rate'] == pytest.approx(.2)
    assert cell['n_clusters'] == 2 and cell['cluster_wilson_ci'] is not None
    assert result['matrix']['achieved']['not_achieved']['rows'] == 0
    with pytest.raises(ValueError):
        confusion_matrix_3class(['achieved'], ['maybe'], ['a'])
    with pytest.raises(ValueError):
        confusion_matrix_3class(['unknown'], ['achieved'], ['a'])


def test_fixed_mode_counts_unknown_cells_in_upper_bound():
    """去 σ 消融只改阈值比较；未知格与 sigma 模式同口径只进上界。"""
    change = {'delta': np.array([.06, .06, np.nan, np.nan]),
              'sigma': np.ones(4), 'valid': np.array([True, True, False, False])}
    report = assess(change, np.ones(4), .05, .9, 1.645, mode='fixed')
    assert report['fraction_lower'] == pytest.approx(.5)
    assert report['fraction_upper'] == pytest.approx(1.)
    assert report['status'] == 'insufficient_evidence'


# ---- 代理 E：新难判负样本（补正计划 5.E，修正 F2） ----
# 以下用例只覆盖 e3_pre_sections_generate 的纯函数与缓存契约，不跑仿真。
# 与代理 A 同文件约定：本节只在文件末尾新增独立函数，不改已有函数。

def test_hard_shot_selection_window_and_max():
    """窗口边界：0.70 含、0.90 不含；候选里取真值达标比例最大的一发。"""
    from experiments.ch3_perception.e3_pre_sections_generate import select_hard_shot
    truth = [.39, .70, .75, .899, .90, .85]
    near = [.5, .4, .4, .4, .4, .4]
    assert select_hard_shot(truth, near, basis='region') == 3
    assert select_hard_shot(truth, near, basis='deficit') == 3
    # 窗口内但近阈值面积比例不足 → 无满足项（不放宽条件）
    assert select_hard_shot([.75], [.01], basis='deficit') is None
    # 0.69 未进窗口、0.90 恰在窗口外
    assert select_hard_shot([.69, .90], [.9, .9]) is None
    # 并列取更早的一发
    assert select_hard_shot([.8, .8], [.5, .5], basis='region') == 0


def test_hard_shot_selection_near_basis_thresholds():
    """deficit 口径阈值随达标比例变化；region 口径为固定 30%。"""
    from experiments.ch3_perception.e3_pre_sections_generate import hard_candidates
    truth = [.70, .85]
    assert hard_candidates(truth, [.09, .05], basis='deficit') == [0, 1]
    assert hard_candidates(truth, [.09, .05], basis='region') == []
    assert hard_candidates(truth, [.30, .29], basis='region') == [0]
    assert hard_candidates([.5, .95], [.9, .9]) == []  # 全部窗口外


def test_near_threshold_fraction_band_and_nan():
    """近阈值带 [4.5, 5.0) cm 左闭右开；NaN 不计分子、分母仍为任务区格数。"""
    from experiments.ch3_perception.e3_pre_sections_generate import (
        near_threshold_fraction)
    delta = np.array([[.045, .050], [.0499, np.nan]])
    region = np.ones((2, 2), dtype=bool)
    assert near_threshold_fraction(delta, region) == .5
    assert near_threshold_fraction(delta, np.zeros((2, 2), bool)) == 0.


def test_hard_cache_selected_last_and_target_factor_guard(tmp_path):
    """hard 缓存契约：选中快照追加到末尾（消费端 phis[-1] 即断面）；
    目标因子/形状不符或损坏时按缺失处理。"""
    from experiments.ch3_perception.e3_pre_sections_generate import (
        load_hard_cache, save_hard_cache)
    trajectory = {'phis': [np.zeros((2, 2), np.float32),
                           np.ones((2, 2), np.float32),
                           np.full((2, 2), 2., np.float32)],
                  'counts': [0., 1., 2.],
                  'truth_fractions': [.5, .75, .9],
                  'through_cut': False, 'shots': 2}
    path = tmp_path/'sc_test_999.hard.npz'
    save_hard_cache(path, trajectory, 1, [.1, .2, .3], .92)
    loaded = load_hard_cache(path, (2, 2), .92)
    assert loaded is not None
    restored, selected, near = loaded
    assert selected == 1 and near == [.1, .2, .3]
    assert restored['shots'] == 2 and restored['counts'] == [0., 1., 2., 1.]
    assert np.allclose(restored['phis'][-1], 1.)  # 选中快照的副本在末尾
    # 消费端契约：pe.load_section_cache 读到的 phis[-1] 同样是选中快照
    via_pe = pe.load_section_cache(path, 'hard', (2, 2))
    assert via_pe is not None and np.allclose(via_pe['phis'][-1], 1.)
    # 目标因子不符（换 4.5/4.7 cm 重调）→ 重新生成，不误用旧轨迹
    assert load_hard_cache(path, (2, 2), .90) is None
    assert load_hard_cache(path, (3, 3), .92) is None   # 形状不符
    assert pe.load_section_cache(path, 'shots', (2, 2)) is None  # kind 不符
    # 未选中（selected=-1）时不追加副本，逐发顺序原样保留
    save_hard_cache(path, trajectory, -1, [.1, .2, .3], .92)
    restored, selected, near = load_hard_cache(path, (2, 2), .92)
    assert selected == -1 and len(restored['phis']) == 3
    assert np.allclose(restored['phis'][-1], 2.)
    path.write_bytes(b'not a zip file')
    assert load_hard_cache(path, (2, 2), .92) is None


# ---- 协调者：fog 设计 s0 行几何污染修复（run_sections_condition） ----
# 只做接线单测：用桩环境断言 s0 行的 restore 目标，不跑仿真。

def test_sections_condition_s0_restores_baseline_when_not_reset(monkeypatch):
    """reset=False 时 s0 必须显式恢复喷射前几何，其余断面恢复自身几何。"""
    restored = []

    class _World:
        def restore(self, phi):
            restored.append(phi)

        def snapshot_phi(self):
            return 'snapshot'

    class _Session:
        def evaluate(self, frames):
            return None

    class _Env:
        world_ = _World()
        session_ = _Session()

        def _observe_snapshots(self, *args, **kwargs):
            return None

    monkeypatch.setattr(pe, 'set_spray_state', lambda *a, **k: None)
    monkeypatch.setattr(pe, 'stage_arrays', lambda env, evaluated: ({}, set()))
    monkeypatch.setattr(pe, 'record_stage',
                        lambda env, evaluated, arrays, known, meta, cells, tag:
                        meta['section'])

    class _Scenario:
        name = 'sc_test_000'
        family = 'test'

    sections = [('s0', 'phi_s0', 0.), ('s50', 'phi_s50', .5)]
    meta = {'variant': 'full', 'level': 'medium', 'lighting': 'normal',
            'noise_gear': 1., 'fog_phase': 'stop_0', 'seed': 0}
    records = pe.run_sections_condition(
        _Env(), _Scenario(), sections, meta, reset=False, baseline_phi='baseline')
    assert records == ['s0', 's50']
    assert restored == ['baseline', 'phi_s50']


def test_sections_condition_s0_uses_snapshot_after_reset(monkeypatch):
    """reset=True 时在 reset 后取快照作为 s0 几何，并显式恢复该快照。"""
    restored, resets = [], []

    class _World:
        def restore(self, phi):
            restored.append(phi)

        def snapshot_phi(self):
            return 'snapshot'

    class _Session:
        def evaluate(self, frames):
            return None

    class _Env:
        world_ = _World()
        session_ = _Session()

        def _observe_snapshots(self, *args, **kwargs):
            return None

    monkeypatch.setattr(pe, 'set_spray_state', lambda *a, **k: None)
    monkeypatch.setattr(pe, 'reset_scenario',
                        lambda env, seed, name: resets.append(name))
    monkeypatch.setattr(pe, 'stage_arrays', lambda env, evaluated: ({}, set()))
    monkeypatch.setattr(pe, 'record_stage',
                        lambda env, evaluated, arrays, known, meta, cells, tag:
                        meta['section'])

    class _Scenario:
        name = 'sc_test_000'
        family = 'test'

    sections = [('s0', 'phi_s0', 0.), ('s50', 'phi_s50', .5)]
    meta = {'variant': 'full', 'level': 'medium', 'lighting': 'normal',
            'noise_gear': 1., 'fog_phase': 'static', 'seed': 0}
    pe.run_sections_condition(_Env(), _Scenario(), sections, meta)
    assert resets == ['sc_test_000']
    assert restored == ['snapshot', 'phi_s50']
