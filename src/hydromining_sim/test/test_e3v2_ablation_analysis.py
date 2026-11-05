"""E3.2 消融离线分析（e3_v2_ablation_analysis）的单测（补正计划 5.B）。

覆盖：σ 校准系数查表（精确 / D7 近似 / 缺组）、三分类判决的严格大于边界与
c⁺ = max(c, 0) 语义、去 σ 的 mode='fixed'、保形裕量可行性、以及合成小数据上
的端到端复算（含 cellwise 派生、公共格集、配对检验与三条判据结构）。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parents[3]))
sys.path.insert(0, str(Path(__file__).parents[3] / 'experiments' / 'ch3_perception'))

import e3_v2_ablation_analysis as analysis  # noqa: E402


# ---- σ 校准系数查表（D7） ----

def test_sigma_scale_lookup_exact_and_fallback():
    """精确命中返回 exact；动态阶段缺组回落 static 组并标注近似校准。"""
    scales = {'medium|dim|1|static': .2242, 'medium|normal|1|spray': .1476}
    assert analysis.sigma_scale_for(scales, 'medium|normal|1|spray') == (.1476, 'exact')
    scale, note = analysis.sigma_scale_for(scales, 'medium|dim|1|spray')
    assert scale == .2242 and note.startswith('approx_static')
    assert analysis.sigma_scale_for(scales, 'high|dim|2|spray') == (None, 'missing')


# ---- 三分类判决 ----

def test_classify_strict_greater_boundary():
    """分数恰好等于 c 判不达标（D5：严格大于）；上界低于 0.90 判未达标。"""
    assert analysis.classify(.95, .99, .05) == 'insufficient_evidence'
    assert analysis.classify(.951, .99, .05) == 'achieved'
    assert analysis.classify(.5, .85, 0.) == 'not_achieved'
    assert analysis.classify(.5, .95, 0.) == 'insufficient_evidence'


def test_classify_margin_c_plus():
    """主口径用 c⁺ = max(c, 0)：c 为负时阈值仍是 0.90。"""
    assert analysis.classify(.92, .95, 0.) == 'achieved'
    assert analysis.classify(.92, .95, max(-.041, 0.)) == 'achieved'
    # 正裕量把阈值抬高到 0.90 + c。
    assert analysis.classify(.92, .95, .05) == 'insufficient_evidence'
    assert analysis.classify(.96, .99, .05) == 'achieved'


def test_assess_arrays_fixed_mode_ignores_sigma():
    """去 σ 消融（mode='fixed'）：大 σ 不再压低下界。"""
    arrays = {'delta': np.full((2, 2), .06), 'sigma': np.full((2, 2), .1),
              'valid': np.ones((2, 2), np.uint8), 'truth': np.zeros((2, 2)),
              'region': np.ones((2, 2), np.uint8), 'area': np.full((2, 2), .25)}
    sigma_report = analysis.assess_arrays(arrays, 1., 'sigma')
    fixed_report = analysis.assess_arrays(arrays, 1., 'fixed')
    assert sigma_report['status'] == 'insufficient_evidence'
    assert fixed_report['status'] == 'achieved'


# ---- 合成数据辅助 ----

def _write_unit(directory, name, delta, truth_value, row):
    """写一份逐格 npz 与一行断面摘要（delta 形状即网格形状）。"""
    cells = Path(directory)/'cells'
    cells.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cells/f'{name}.npz',
        delta=np.asarray(delta, np.float32),
        sigma=np.full_like(np.asarray(delta, np.float32), .001),
        valid=np.ones(np.shape(delta), np.uint8),
        truth=np.full(np.shape(delta), truth_value, np.float32),
        region=np.ones(np.shape(delta), np.uint8),
        area=np.full(np.shape(delta), .25, np.float32))
    record = {**row, 'cells_file': f'{name}.npz', 'cells': int(np.size(delta))}
    with open(Path(directory)/'rows.jsonl', 'a') as stream:
        stream.write(json.dumps(record) + '\n')


def _base_row(**over):
    row = {'level': 'medium', 'lighting': 'normal', 'noise_gear': 1.0,
           'fog_phase': 'static', 'scenario': 'sc_a', 'section': 's0',
           'variant': 'full', 'truth': 'not_achieved', 'truth_fraction': .5}
    row.update(over)
    return row


def _make_collect(tmp_path, lighting='normal', fog_phase='static'):
    """4 单元（2 工况 × 2 断面）× 2 变体的合成采集目录。

    full 用 15/16 格达标的 δ（lower=0.9375），camera_only 全 0（lower=0）；
    s0 真值未达标、s100 真值达标。
    """
    collect = tmp_path/'collect'
    good = np.zeros((4, 4))
    good[:3, :] = .06          # 12 格达标
    good[3, :3] = .06          # 共 15/16 格达标
    bad = np.zeros((4, 4))
    for scenario in ('sc_a', 'sc_b'):
        for section, truth in (('s0', 'not_achieved'), ('s100', 'achieved')):
            common = dict(scenario=scenario, section=section, truth=truth,
                          lighting=lighting, fog_phase=fog_phase)
            _write_unit(collect, f'full_{scenario}_{section}', good,
                        0. if truth == 'not_achieved' else .06,
                        _base_row(variant='full', **common))
            _write_unit(collect, f'camera_only_{scenario}_{section}', bad,
                        0. if truth == 'not_achieved' else .06,
                        _base_row(variant='camera_only', **common))
    return collect


def _calibration(tmp_path):
    path = tmp_path/'calibration.json'
    path.write_text(json.dumps({'scales': {'medium|normal|1|static': 1.0,
                                           'medium|dim|1|static': 1.0}}))
    return path


# ---- 保形裕量 ----

def test_conformal_margin_infeasible_on_tiny_val(tmp_path):
    """验证工况不足 19 个时保形校准不可行，margin_c 为 inf。"""
    val = tmp_path/'val'
    for index in range(3):
        _write_unit(val, f'full_sc_v{index}_s0', np.zeros((2, 2)), 0.,
                    _base_row(scenario=f'sc_v{index}'))
    calibration = {'scales': {'medium|normal|1|static': 1.0}}
    margin = analysis.conformal_from_val(val, calibration)
    assert margin['feasible'] is False and not np.isfinite(margin['margin_c'])


def test_conformal_margin_feasible_n19(tmp_path):
    """19 个工况、分数全 0.1 时可行，margin_c = 0.1（k = 19）。"""
    val = tmp_path/'val'
    for index in range(19):
        _write_unit(val, f'full_sc_v{index}_s0', np.full((2, 2), .06), 0.,
                    _base_row(scenario=f'sc_v{index}'))
    calibration = {'scales': {'medium|normal|1|static': 1.0}}
    margin = analysis.conformal_from_val(val, calibration)
    assert margin['feasible'] is True and margin['k'] == 19
    assert margin['margin_c'] == pytest.approx(.1)
    assert margin['margin_c_plus'] == pytest.approx(.1)


# ---- 端到端（合成小数据） ----

def test_analyze_end_to_end(tmp_path):
    """端到端：cellwise 派生、公共格集、配对检验、三条判据与近似校准标注。"""
    collect = _make_collect(tmp_path)
    # 动态条件用另一个（等级|光照|阶段）组合，覆盖 D7 近似校准与融合/时序子集。
    dynamic = tmp_path/'dynamic'
    good = np.zeros((4, 4))
    good[:3, :] = .06
    good[3, :3] = .06
    for scenario in ('sc_a', 'sc_b'):
        for section, truth in (('s0', 'not_achieved'), ('s100', 'achieved')):
            common = dict(scenario=scenario, section=section, truth=truth,
                          lighting='dim', fog_phase='spray')
            _write_unit(dynamic, f'full_{scenario}_{section}', good, .06,
                        _base_row(variant='full', **common))
            _write_unit(dynamic, f'camera_only_{scenario}_{section}',
                        np.zeros((4, 4)), .06,
                        _base_row(variant='camera_only', **common))
            _write_unit(dynamic, f'no_filter_{scenario}_{section}', good, .06,
                        _base_row(variant='no_filter', **common))
    # 拼接两个条件的 rows.jsonl 到同一采集目录。
    merged = tmp_path/'collect'
    for source in (collect, dynamic):
        with open(source/'rows.jsonl') as stream:
            with open(merged/'rows.jsonl', 'a') as target:
                target.write(stream.read())
        for file in sorted((source/'cells').glob('*.npz')):
            (merged/'cells').mkdir(parents=True, exist_ok=True)
            (merged/'cells'/file.name).write_bytes(file.read_bytes())
    calibration = _calibration(tmp_path)
    output = tmp_path/'out'
    summary = analysis.analyze(str(merged), str(calibration), str(tmp_path/'val'),
                               str(output), margin_c=.05)
    assert (output/'summary.json').exists()
    # 变体集合含派生的 cellwise，fixed_weight 未采集。
    assert 'cellwise' in summary['variants_present']
    assert 'fixed_weight' not in summary['variants_present']
    # c⁺ = 0.05 时 full 的 0.9375 只到 insufficient；cellwise（c = 0）判达标。
    groups = summary['groups']
    assert groups['medium|normal|1|static|full']['verdicts'] == {
        'achieved': 0, 'not_achieved': 0, 'insufficient_evidence': 4}
    assert groups['medium|normal|1|static|cellwise']['verdicts']['achieved'] == 4
    # cellwise 在 s0（真值未达标）判达标 → 每工况 1 次误达；full 无误达。
    paired = summary['paired_tests']['all|cellwise']
    assert paired['mcnemar_false']['b'] == 0 and paired['mcnemar_false']['c'] == 2
    assert groups['medium|normal|1|static|cellwise']['false_achieve']['hits'] == 2
    assert groups['medium|normal|1|static|full']['false_achieve']['hits'] == 0
    # 公共格集：8 个单元 × 16 格全部有效。
    assert summary['common_cells']['overall']['common_cells'] == 8*16
    # D7：medium|dim|1|spray 无校准组，回落 static 组并标注近似校准。
    assert any('近似校准' in note for note, _count in summary['notes'])
    # 三条判据都给出结构完整的结果。
    for name in ('main', 'fusion', 'timing'):
        block = summary['criteria'][name]
        assert block['verdict'] in ('达成', '未达成', '无法判定')
        assert block['reasons']
    # 未采集的 fixed_weight 在主判据里如实判"无法判定"。
    assert summary['criteria']['main']['comparisons']['fixed_weight']['verdict'] == \
        '无法判定'


def test_analyze_cellwise_matches_full_at_zero_margin(tmp_path):
    """c⁺ = 0 时 cellwise 与 full 判决逐条一致（差别只在阈值）。"""
    collect = _make_collect(tmp_path)
    summary = analysis.analyze(str(collect), str(_calibration(tmp_path)),
                               str(tmp_path/'val'), str(tmp_path/'out'),
                               margin_c=0.)
    assert summary['groups']['medium|normal|1|static|cellwise']['verdicts'] == \
        summary['groups']['medium|normal|1|static|full']['verdicts']
    assert summary['groups']['medium|normal|1|static|cellwise']['false_achieve'] == \
        summary['groups']['medium|normal|1|static|full']['false_achieve']
