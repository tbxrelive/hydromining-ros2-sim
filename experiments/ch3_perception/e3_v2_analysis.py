"""E3-v2 分析：σ 校准拟合/独立验收、三分类判决、一致性断言、混淆矩阵与 E3.1 表格。

数据来自 `e3_v2_collect.py` 的断面观测（rows.jsonl + cells/*.npz）：
    验证集 results/thesis/E3.0/v2.1/collect/
    测试集 results/thesis/E3.1/v2.1/collect/

分组 = 背景等级 × 光照 × 噪声档 × 动态水雾阶段；每个组拟合一个 sigma_scale
（与第一版按等级查表同构；若连续退化模型不可行，按计划 6 节退回查表并把
"假设干扰等级已知"写为局限）。

E3-v2 补正（5.A 节）的修正：
- 三分类判决（F3）：achieved = fraction_lower − 0.90 > c⁺（D4：c⁺ = max(c, 0)；
  D5：严格大于），not_achieved = fraction_upper < 0.90，否则
  insufficient_evidence；同时用原始 c 再算一遍作为敏感性结果。
- 一致性断言（F5）：sigma_scale = 1、c = 0 复算的三分类必须与记录的 verdict
  逐条相同，不同则脚本报错退出。
- 混淆矩阵（F3）：真值 2 类 × 判决 3 类，分组含"等级 × 光照"交叉，每格报告
  行数和按工况聚类的 Wilson 区间。
- "高干扰以证据不足为主"改用校准后三分类判定：高干扰组 insufficient_evidence
  占比 > 50% 且误达率 ≤ 5%。
- E3.1 表格（F10）：按 等级 × 光照 × 噪声档 × 动态阶段 × 断面类别 输出
  RMSE、P95、有效覆盖、确认率、样本数；样本数 < 30 的格标记 small_sample。

输入输出全部由参数传入，默认指向 v2.1/（第三批可直接复用；D8：v2/ 保留）：
    --rows         测试集断面记录目录（含 rows.jsonl 与 cells/）
    --val-rows     验证集断面记录目录
    --calibration  校准文件 calibration.json（fit 子命令时为输出路径）
    --output       输出目录（默认按子命令取 E3.0/E3.1/E3.3 的 v2.1 结果目录）

命令：
    python experiments/ch3_perception/e3_v2_analysis.py fit
    python experiments/ch3_perception/e3_v2_analysis.py accept
    python experiments/ch3_perception/e3_v2_analysis.py verdict
    python experiments/ch3_perception/e3_v2_analysis.py table
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.assessment import assess  # noqa: E402
from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common.stats import (  # noqa: E402
    clustered_rate, confusion_matrix_3class, confirmation_rate, conformal_margin)

REQUIRED_DEPTH = .05
REQUIRED_FRACTION = .9
CONFIDENCE_K = 1.645
ALPHA = .05
# 判定覆盖率所需的最少有效格数（低于此值的组只报告、不判定）
MIN_JUDGE_CELLS = 500
# E3.1 完成标准"每组 ≥ 30 个样本"（01 计划第 6 节），低于此值的表格格标记出来
MIN_TABLE_SAMPLES = 30
VERDICTS = ('achieved', 'not_achieved', 'insufficient_evidence')
# 默认输入输出指向 v2.1/；冒烟时用参数改指旧 v2 与 /tmp，不写正式结果目录
DEFAULT_VAL = ROOT/'results/thesis/E3.0/v2.1/collect'
DEFAULT_TEST = ROOT/'results/thesis/E3.1/v2.1/collect'
DEFAULT_CALIBRATION = ROOT/'results/thesis/E3.0/v2.1/calibration.json'
DEFAULT_OUTPUT = {'accept': ROOT/'results/thesis/E3.0/v2.1',
                  'verdict': ROOT/'results/thesis/E3.3/v2.1',
                  'table': ROOT/'results/thesis/E3.1/v2.1'}
# 混淆矩阵与误达率的分组（5.A 第 2 条）：总体 + 各单因子 + 等级×光照交叉 + 完整条件
GROUPINGS = (
    ('level', lambda row: row['level']),
    ('lighting', lambda row: row['lighting']),
    ('noise_gear', lambda row: f"{row['noise_gear']:g}"),
    ('fog_phase', lambda row: row['fog_phase']),
    ('section', lambda row: row['section']),
    ('level_lighting', lambda row: f"{row['level']}|{row['lighting']}"),
    ('condition', lambda row: group_key(row)),
)


def read_rows(directory):
    path = Path(directory)/'rows.jsonl'
    if not path.exists():
        raise SystemExit(f'缺少断面记录: {path}（先运行 e3_v2_collect.py）')
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def read_calibration(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f'缺少校准文件: {path}（先运行 fit 或第三批的 E3.0）')
    return json.loads(path.read_text())


def group_key(row):
    return f"{row['level']}|{row['lighting']}|{row['noise_gear']:g}|{row['fog_phase']}"


def load_cells(directory, row):
    with np.load(Path(directory)/'cells'/row['cells_file']) as data:
        return {key: data[key] for key in ('delta', 'sigma', 'valid', 'area')}


def pooled_curve(rows):
    curve = np.zeros(len(pe.COVERAGE_SCALES), float)
    total = 0.
    for row in rows:
        values = row.get('coverage_grid')
        if not values or not row['cells']:
            continue
        curve += row['cells']*np.asarray(values, float)
        total += row['cells']
    return curve/total if total else curve


def fit_scale(rows, target=.96):
    curve = pooled_curve(rows)
    scales = np.asarray(pe.COVERAGE_SCALES, float)
    if curve[-1] < target:
        return float(scales[-1]), curve, 'below_target'
    if curve[0] >= target:
        return float(scales[0]), curve, 'above_at_min'
    index = int(np.argmax(curve >= target))
    low, high = index-1, index
    span = curve[high]-curve[low]
    scale = scales[low] if span <= 0 else \
        scales[low] + (target-curve[low])*(scales[high]-scales[low])/span
    return float(scale), curve, 'ok'


def phase_fit(val_dir, calibration_path):
    """在验证集上按组拟合 sigma_scale，写 calibration.json。"""
    rows = read_rows(val_dir)
    groups = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)
    scales, fit = {}, {}
    for key in sorted(groups):
        scale, curve, status = fit_scale(groups[key])
        scales[key] = round(scale, 4)
        fit[key] = {'sigma_scale': round(scale, 4),
                    'coverage_before': round(float(np.interp(1.0, pe.COVERAGE_SCALES, curve)), 4),
                    'coverage_after': round(float(np.interp(scale, pe.COVERAGE_SCALES, curve)), 4),
                    'status': status,
                    'cells': int(sum(row['cells'] for row in groups[key]))}
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration = {'experiment': 'E3.0-v2', 'k': 1.96, 'target': .96,
                   'fit_split': 'val', 'accept_split': 'test',
                   'coverage_scales': list(pe.COVERAGE_SCALES),
                   'inputs': {'val_rows': str(val_dir)},
                   'scales': scales, 'fit': fit,
                   'note': ('按 背景等级×光照×噪声档×动态阶段 查表；'
                            '未启用连续退化模型时，将「假设干扰等级已知」写入局限。')}
    calibration_path.write_text(json.dumps(calibration, indent=2,
                                           ensure_ascii=False))
    print(json.dumps(fit, indent=2, ensure_ascii=False))
    print(f'校准写入: {calibration_path}')


def phase_accept(test_dir, calibration_path, output_dir):
    """独立验收：测试集每组覆盖率 ∈ [0.90, 0.98]（有效格过少的组只报告）。"""
    calibration = read_calibration(calibration_path)
    rows = read_rows(test_dir)
    groups = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)
    report, passed = {}, True
    for key in sorted(groups):
        scale = calibration['scales'].get(key)
        if scale is None:
            report[key] = {'pass': False, 'reason': '未拟合该组'}
            passed = False
            continue
        curve = pooled_curve(groups[key])
        coverage = float(np.interp(scale, pe.COVERAGE_SCALES, curve))
        cells = int(sum(row['cells'] for row in groups[key]))
        if cells < MIN_JUDGE_CELLS:
            # 极度退化组（如 昏暗×中干扰×2 档）有效格过少，覆盖率估计不可靠；
            # 如实报告为"样本不足、无法判定"，不参与通过/不通过。
            report[key] = {'sigma_scale': scale, 'coverage': round(coverage, 4),
                           'cells': cells, 'pass': None,
                           'note': f'有效格 < {MIN_JUDGE_CELLS}，样本不足'}
            continue
        ok = .90 <= coverage <= .98
        passed = passed and ok
        report[key] = {'sigma_scale': scale, 'coverage': round(coverage, 4),
                       'cells': cells, 'pass': bool(ok)}
    summary = {'criterion': '每组覆盖率 ∈ [0.90, 0.98]', 'pass': bool(passed),
               'inputs': {'rows': str(test_dir), 'calibration': str(calibration_path)},
               'groups': report}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'acceptance.json').write_text(json.dumps(summary, indent=2,
                                                         ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _verdict(arrays, scale):
    """用 scale 缩放后的 σ 调 assess，返回三分类报告。"""
    change = {'delta': arrays['delta'].astype(float),
              'sigma': arrays['sigma'].astype(float)*scale,
              'valid': arrays['valid'].astype(bool)}
    return assess(change, arrays['area'], REQUIRED_DEPTH, REQUIRED_FRACTION,
                  CONFIDENCE_K, mode='sigma', calibrated=True)


def classify(report, margin_c, clip_negative=True):
    """三分类判决（5.A 第 1 条；D4、D5）。

    - achieved：fraction_lower − 0.90 > c⁺（clip_negative=True 时 c⁺ = max(c, 0)，
      D4 主口径；False 时用原始 c，作敏感性结果）；严格大于（D5），
      分数恰等于 c 的断面不判达标；
    - not_achieved：fraction_upper < 0.90；
    - 否则 insufficient_evidence。
    """
    c = max(float(margin_c), 0.) if clip_negative else float(margin_c)
    if report['fraction_lower'] - REQUIRED_FRACTION > c:
        return 'achieved'
    if report['fraction_upper'] < REQUIRED_FRACTION:
        return 'not_achieved'
    return 'insufficient_evidence'


def recompute(cells_dir, rows, calibration, with_unscaled=False):
    """逐条记录用校准后 σ 复算 assess；可选同时给 sigma_scale=1 的报告。

    Returns:
        (items, missing)：items 每条含 row/scale/report（可选 report_unscaled）；
        missing 为未拟合组的行数统计（这些行跳过）。
    """
    items, missing = [], {}
    for row in rows:
        key = group_key(row)
        scale = calibration['scales'].get(key)
        if scale is None:
            missing[key] = missing.get(key, 0) + 1
            continue
        arrays = load_cells(cells_dir, row)
        item = {'row': row, 'scale': scale, 'report': _verdict(arrays, scale)}
        if with_unscaled:
            item['report_unscaled'] = _verdict(arrays, 1.)
        items.append(item)
    return items, missing


def consistency_check(items):
    """F5 一致性断言：sigma_scale=1、c=0 复算三分类必须与记录 verdict 逐条相同。"""
    mismatches = []
    for item in items:
        recomputed = classify(item['report_unscaled'], 0.)
        if recomputed != item['row']['verdict']:
            mismatches.append({'cells_file': item['row']['cells_file'],
                               'recorded': item['row']['verdict'],
                               'recomputed': recomputed,
                               'fraction_lower': item['report_unscaled']['fraction_lower'],
                               'fraction_upper': item['report_unscaled']['fraction_upper']})
    return mismatches


def fit_conformal(val_items):
    """面积级保形校准：验证集每工况取真值未达标断面的最不利分数。

    无未达标断面的工况记 −1（分数定义域为 [−0.90, 0.10]，不会撞上真实分数）。
    """
    worst = {}
    for item in val_items:
        row = item['row']
        if row['truth'] != 'not_achieved':
            continue
        score = item['report']['fraction_lower'] - REQUIRED_FRACTION
        worst[row['scenario']] = max(worst.get(row['scenario'], -np.inf), score)
    scenarios = sorted({item['row']['scenario'] for item in val_items})
    scores = [float(worst.get(name, -1.)) for name in scenarios]
    margin = conformal_margin(scores, alpha=ALPHA, required_fraction=REQUIRED_FRACTION)
    return margin, scores


def group_buckets(items):
    """按 GROUPINGS 把 items 分桶。"""
    out = {}
    for name, selector in GROUPINGS:
        buckets = {}
        for item in items:
            buckets.setdefault(selector(item['row']), []).append(item)
        out[name] = buckets
    return out


def block_report(items):
    """一个分组块：三分类计数、误达率、确认率（主口径 + 敏感性 + 线上对照）。

    误达率给两种分母：
    - false_achieve_given_negative：判 achieved ÷ 真值未达标行——"不虚报达标"的
      主口径（判据 ≤5% 用它）；
    - false_achieve：判 achieved ÷ 已知真值行（与旧汇总口径对照）。
    聚类区间沿用 clustered_rate（每工况一票）；空样本安全返回 None。
    """
    rows = [item['row'] for item in items]
    truths = [row['truth'] for row in rows]
    verdicts = [item['verdict'] for item in items]
    verdicts_sens = [item['verdict_sensitivity'] for item in items]
    clusters = [row['scenario'] for row in rows]
    events = [bool(v == 'achieved' and t == 'not_achieved')
              for v, t in zip(verdicts, truths)]

    def pick(flags):
        return ([e for e, f in zip(events, flags) if f],
                [c for c, f in zip(clusters, flags) if f])

    negative = [t == 'not_achieved' for t in truths]
    known = [t in ('achieved', 'not_achieved') for t in truths]
    neg_events, neg_clusters = pick(negative)
    known_events, known_clusters = pick(known)
    insufficient = int(sum(v == 'insufficient_evidence' for v in verdicts))
    return {
        'rows': len(items),
        'unknown_truth_rows': int(sum(t == 'unknown' for t in truths)),
        'verdict_counts': {status: int(sum(v == status for v in verdicts))
                           for status in VERDICTS},
        'verdict_counts_sensitivity': {status: int(sum(v == status for v in verdicts_sens))
                                       for status in VERDICTS},
        'insufficient_rows': insufficient,
        'insufficient_fraction': float(insufficient/len(items)) if items else None,
        'false_achieve_given_negative': clustered_rate(neg_events, neg_clusters,
                                                       resamples=200),
        'false_achieve': clustered_rate(known_events, known_clusters, resamples=200),
        'confirmation': confirmation_rate(verdicts, truths),
        'confirmation_sensitivity': confirmation_rate(verdicts_sens, truths),
        'confirmation_online': confirmation_rate([row['verdict'] for row in rows], truths),
    }


def one_confusion(items, verdict_attr):
    """单个分组的三分类混淆矩阵；真值 unknown 的行剔除并单独计数。"""
    known = [item for item in items if item['row']['truth'] != 'unknown']
    block = confusion_matrix_3class(
        [item['row']['truth'] for item in known],
        [item[verdict_attr] for item in known],
        [item['row']['scenario'] for item in known])
    block['unknown_truth_rows'] = len(items) - len(known)
    return block


def confusion_set(items, buckets, verdict_attr):
    """全部分组（含总体）的混淆矩阵集合。"""
    result = {'overall': one_confusion(items, verdict_attr)}
    for name, group in buckets.items():
        result[name] = {key: one_confusion(bucket, verdict_attr)
                        for key, bucket in sorted(group.items())}
    return result


def rule_block(margin):
    """判决规则与两套门槛（主口径 c⁺、敏感性原始 c）的说明块。"""
    margin_c = margin['margin_c']
    return {'required_depth_m': REQUIRED_DEPTH,
            'required_fraction': REQUIRED_FRACTION,
            'confidence_k': CONFIDENCE_K,
            'margin_c': margin_c,
            'c_plus': max(margin_c, 0.),
            'effective_threshold_main': float(REQUIRED_FRACTION + max(margin_c, 0.)),
            'effective_threshold_sensitivity': float(REQUIRED_FRACTION + margin_c),
            'achieved_rule': 'fraction_lower > 0.90 + c⁺（严格大于，D5；敏感性用原始 c）',
            'not_achieved_rule': 'fraction_upper < 0.90'}


def phase_verdict(test_dir, val_dir, calibration_path, output_dir):
    """三分类判决 + 混淆矩阵 + 面积级校准检验（E3.3）。"""
    calibration = read_calibration(calibration_path)
    rows = read_rows(test_dir)
    val_rows = read_rows(val_dir)
    # 1) 一致性断言（F5）先跑，不符立即退出
    items, missing = recompute(test_dir, rows, calibration, with_unscaled=True)
    mismatches = consistency_check(items)
    if mismatches:
        head = json.dumps(mismatches[:5], indent=2, ensure_ascii=False)
        raise SystemExit(f'一致性断言失败：sigma_scale=1、c=0 复算三分类与记录 '
                         f'verdict 不同 {len(mismatches)}/{len(items)} 条'
                         f'（前 5 条）：\n{head}')
    # 2) 面积级保形校准（验证集每工况最不利分数，D4/D5 语义）
    val_items, val_missing = recompute(val_dir, val_rows, calibration)
    margin, _ = fit_conformal(val_items)
    margin_c = margin['margin_c']
    for item in items:
        item['verdict'] = classify(item['report'], margin_c)
        item['verdict_sensitivity'] = classify(item['report'], margin_c,
                                               clip_negative=False)
    buckets = group_buckets(items)
    overall = block_report(items)
    groups = {name: {key: block_report(bucket) for key, bucket in sorted(group.items())}
              for name, group in buckets.items()}
    # 3) 判定（完成标准逐条，不放宽）
    failing = [f'{name}={key}'
               for name, group in groups.items() for key, block in group.items()
               if (block['false_achieve_given_negative']['rate'] is not None and
                   block['false_achieve_given_negative']['rate'] > .05)]
    high = groups['level'].get('high', {})
    high_false = high.get('false_achieve_given_negative', {}).get('rate')
    high_ok = (high.get('insufficient_fraction') or 0.) > .5 and \
        (high_false is None or high_false <= .05)
    scenario = overall['false_achieve_given_negative']
    scenario_rate = (scenario['cluster_hits']/scenario['n_clusters']
                     if scenario['n_clusters'] else None)
    judgement = {
        'false_achieve_all_groups_le_5pct': not failing,
        'false_achieve_failing_blocks': failing,
        'high_insufficient_dominant': {
            'pass': bool(high_ok),
            'criterion': '高干扰组 insufficient_evidence 占比 > 50% 且误达率 ≤ 5%',
            'insufficient_fraction': high.get('insufficient_fraction'),
            'false_achieve_given_negative': high_false},
        'scenario_false_achieve_le_alpha': {
            'pass': True if scenario_rate is None else bool(scenario_rate <= ALPHA),
            'criterion': f'测试集工况级误达率 ≤ α = {ALPHA}',
            'rate': scenario_rate,
            'n_scenarios': scenario['n_clusters'],
            'scenarios_with_false_achieve': scenario['cluster_hits']},
        'conformal_feasible': margin['feasible'],
        'consistency_pass': True,  # 不符已在前面退出
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {'experiment': 'E3.3-v2',
               'inputs': {'rows': str(test_dir), 'val_rows': str(val_dir),
                          'calibration': str(calibration_path)},
               'rule': rule_block(margin),
               'conformal': margin,
               'consistency': {'checked_rows': len(items), 'mismatches': 0,
                               'skipped_unfitted_rows': missing,
                               'val_skipped_unfitted_rows': val_missing,
                               'pass': True},
               'overall': overall,
               'groups': groups,
               'judgement': judgement,
               'note': ('面积级校准在验证集以工况为单位取最不利分数；测试集检验。'
                        '主口径 c⁺ = max(c, 0)（D4），判达标严格大于（D5）；'
                        'verdict_counts_sensitivity / confirmation_sensitivity '
                        '为原始 c 的敏感性结果。')}
    (output_dir/'summary.json').write_text(json.dumps(summary, indent=2,
                                                      ensure_ascii=False))
    confusion = {'experiment': 'E3.3-v2',
                 'inputs': summary['inputs'],
                 'rule': rule_block(margin),
                 'dropped_unknown_truth_rows': overall['unknown_truth_rows'],
                 'main': confusion_set(items, buckets, 'verdict'),
                 'sensitivity': confusion_set(items, buckets, 'verdict_sensitivity'),
                 'note': ('真值 2 类 × 判决 3 类；每格含行数、占比与按工况聚类的 '
                          'Wilson 区间（每工况一票）。真值 unknown 的行剔除并计数。')}
    (output_dir/'confusion.json').write_text(json.dumps(confusion, indent=2,
                                                        ensure_ascii=False))
    print(json.dumps({'conformal': margin, 'rule': rule_block(margin),
                      'consistency': summary['consistency'],
                      'overall': {key: overall[key] for key in
                                  ('rows', 'verdict_counts', 'insufficient_fraction',
                                   'false_achieve_given_negative', 'confirmation')},
                      'judgement': judgement}, indent=2, ensure_ascii=False))
    print(f'结果写入: {output_dir}/summary.json, {output_dir}/confusion.json')


def _agg(values):
    """mean/std/n（缺失或非有限值不计入）。"""
    data = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not data:
        return {'mean': None, 'std': None, 'n': 0}
    return {'mean': float(np.mean(data)),
            'std': float(np.std(data, ddof=1)) if len(data) > 1 else 0.,
            'n': len(data)}


def table_cell(items):
    """E3.1 表格的一格：RMSE、P95、有效覆盖、确认率、样本数。"""
    rows = [item['row'] for item in items]
    truths = [row['truth'] for row in rows]
    verdicts = [item['verdict'] for item in items]
    return {
        'rows': len(items),
        'rmse_m': _agg([row['rmse_m'] for row in rows]),
        'p95_m': _agg([row['p95_m'] for row in rows]),
        'valid_fraction': _agg([row['valid_fraction'] for row in rows]),
        'coverage_raw': _agg([row['coverage_raw'] for row in rows]),
        'confirmation_rate': confirmation_rate(verdicts, truths),
        'confirmation_rate_online': confirmation_rate(
            [row['verdict'] for row in rows], truths),
        'verdict_counts': {status: int(sum(v == status for v in verdicts))
                           for status in VERDICTS},
        'truth_counts': {status: int(sum(t == status for t in truths))
                         for status in VERDICTS + ('unknown',)},
        'small_sample': bool(len(items) < MIN_TABLE_SAMPLES),
    }


def phase_table(test_dir, val_dir, calibration_path, output_dir):
    """E3.1 表格（F10）：等级×光照×噪声档×动态阶段×断面类别 五维分组。

    另给四维（等级×光照×噪声档×动态阶段）汇总，对应完成标准"每组 ≥ 30 个样本"。
    """
    calibration = read_calibration(calibration_path)
    rows = read_rows(test_dir)
    val_rows = read_rows(val_dir)
    val_items, _ = recompute(val_dir, val_rows, calibration)
    margin, _ = fit_conformal(val_items)
    items, missing = recompute(test_dir, rows, calibration)
    for item in items:
        item['verdict'] = classify(item['report'], margin['margin_c'])
    by_condition, by_section = {}, {}
    for item in items:
        row = item['row']
        by_condition.setdefault(group_key(row), []).append(item)
        by_section.setdefault(f"{group_key(row)}|{row['section']}", []).append(item)
    table = {
        'experiment': 'E3.1',
        'inputs': {'rows': str(test_dir), 'val_rows': str(val_dir),
                   'calibration': str(calibration_path)},
        'rule': rule_block(margin),
        'min_samples_per_group': MIN_TABLE_SAMPLES,
        'by_condition': {key: table_cell(bucket)
                         for key, bucket in sorted(by_condition.items())},
        'by_section': {key: table_cell(bucket)
                       for key, bucket in sorted(by_section.items())},
        'unfitted_rows': missing,
        'note': ('有效覆盖 = valid_fraction；确认率 = 判 achieved ÷ 真值达标，'
                 '主口径为校准后三分类（c⁺），online 为记录的线上判决。'
                 f'样本数 < {MIN_TABLE_SAMPLES} 的格标 small_sample。'),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'table.json').write_text(json.dumps(table, indent=2,
                                                    ensure_ascii=False))
    for key, cell in table['by_condition'].items():
        mark = ' [small_sample]' if cell['small_sample'] else ''
        confirm = cell['confirmation_rate']['rate']
        print(f"{key:>28}  n={cell['rows']:4d}  "
              f"RMSE {None if cell['rmse_m']['mean'] is None else round(cell['rmse_m']['mean']*1000, 2)} mm  "
              f"P95 {None if cell['p95_m']['mean'] is None else round(cell['p95_m']['mean']*1000, 2)} mm  "
              f"有效覆盖 {None if cell['valid_fraction']['mean'] is None else round(cell['valid_fraction']['mean'], 3)}  "
              f"确认率 {None if confirm is None else round(confirm, 3)}{mark}")
    small = sum(cell['small_sample'] for cell in table['by_section'].values())
    print(f'五维格 {len(table["by_section"])} 个，其中 small_sample {small} 个；'
          f'结果写入: {output_dir}/table.json')


def main():
    parser = argparse.ArgumentParser(
        description='E3-v2 分析：σ 校准、三分类判决、混淆矩阵与 E3.1 表格')
    parser.add_argument('phase', choices=('fit', 'accept', 'verdict', 'table'))
    parser.add_argument('--rows', default=str(DEFAULT_TEST),
                        help='测试集断面记录目录（rows.jsonl + cells/）')
    parser.add_argument('--val-rows', default=str(DEFAULT_VAL),
                        help='验证集断面记录目录')
    parser.add_argument('--calibration', default=str(DEFAULT_CALIBRATION),
                        help='校准文件 calibration.json（fit 时为输出路径）')
    parser.add_argument('--output', default=None,
                        help='输出目录；默认按子命令取 v2.1 结果目录')
    args = parser.parse_args()
    if args.phase == 'fit':
        phase_fit(Path(args.val_rows), Path(args.calibration))
        return
    output = Path(args.output) if args.output else DEFAULT_OUTPUT[args.phase]
    {'accept': lambda: phase_accept(Path(args.rows), Path(args.calibration), output),
     'verdict': lambda: phase_verdict(Path(args.rows), Path(args.val_rows),
                                      Path(args.calibration), output),
     'table': lambda: phase_table(Path(args.rows), Path(args.val_rows),
                                  Path(args.calibration), output)}[args.phase]()


if __name__ == '__main__':
    main()
