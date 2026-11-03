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
from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common.stats import (  # noqa: E402
    cluster_bootstrap_ci, cluster_permutation_test, clustered_rate,
    common_cell_metrics, confirmation_rate, conformal_margin, mcnemar_test)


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


def test_fixed_mode_counts_unknown_cells_in_upper_bound():
    """去 σ 消融只改阈值比较；未知格与 sigma 模式同口径只进上界。"""
    change = {'delta': np.array([.06, .06, np.nan, np.nan]),
              'sigma': np.ones(4), 'valid': np.array([True, True, False, False])}
    report = assess(change, np.ones(4), .05, .9, 1.645, mode='fixed')
    assert report['fraction_lower'] == pytest.approx(.5)
    assert report['fraction_upper'] == pytest.approx(1.)
    assert report['status'] == 'insufficient_evidence'
