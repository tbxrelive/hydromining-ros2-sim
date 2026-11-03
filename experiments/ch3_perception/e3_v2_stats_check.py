"""E3-v2 统计口径的旧数据离线复核（修订计划第 5 节）。

不重跑仿真：直接用第一版（v1b）的逐格数组演示并核对新统计代码——
公共格集 RMSE/P95、聚类 Wilson 区间、确认率、面积级保形校准。

输入（第一版结果，保留为历史对照）：
    results/thesis/E3.0/fit/{rows.jsonl,cells/}      验证集（用于保形校准）
    results/thesis/E3.1/collect/{rows.jsonl,cells/}  测试集
    results/thesis/E3.2/collect/{rows.jsonl,cells/}  消融变体（公共格集对照）
    results/thesis/E3.0/calibration.json             σ 校准系数

输出：results/thesis/E3.v2_stats_check/summary.json

命令：
    python experiments/ch3_perception/e3_v2_stats_check.py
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
from experiments.common.stats import (  # noqa: E402
    cluster_bootstrap_ci, clustered_rate, common_cell_metrics, confirmation_rate,
    conformal_margin, mcnemar_test)

REQUIRED_DEPTH = .05
REQUIRED_FRACTION = .9
CONFIDENCE_K = 1.645
ALPHA = .05


def read_rows(directory):
    path = Path(directory)/'rows.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_cells(directory, row):
    path = Path(directory)/'cells'/row['cells_file']
    with np.load(path) as data:
        arrays = {key: data[key] for key in ('delta', 'sigma', 'valid')}
        arrays['area'] = data['area'] if 'area' in data else None
        return arrays


def scale_for(calibration, row):
    return float(calibration['scales'][row['level']][f"{row['noise_gear']:.1f}"])


def verdict(arrays, scale, area):
    change = {'delta': arrays['delta'].astype(float),
              'sigma': arrays['sigma'].astype(float)*scale,
              'valid': arrays['valid'].astype(bool)}
    return assess(change, area, REQUIRED_DEPTH, REQUIRED_FRACTION, CONFIDENCE_K,
                  mode='sigma', calibrated=True)


def common_cell_table(rows, directory, level_names):
    """同一等级下各变体在公共格集上的 RMSE/P95（第 5 节第 2 条）。

    每个（工况, 断面）只保留所有变体都有的键；各变体的误差与掩码按同一
    顺序拼接，再做逐格交集，因此公共格集严格对齐。
    """
    table = {}
    for level in level_names:
        selected = [row for row in rows if row['level'] == level
                    and row['cells_file'] and row['cells']]
        if not selected:
            continue
        grouped = {}
        for row in selected:
            key = (row['scenario'], row.get('section', row['stage']))
            arrays = load_cells(directory, row)
            error = arrays['delta'].astype(float) - _truth(directory, row)
            grouped.setdefault(key, {})[row['variant']] = (
                error, arrays['valid'].astype(bool))
        names = sorted({row['variant'] for row in selected})
        errors = {name: [] for name in names}
        masks = {name: [] for name in names}
        for key in sorted(grouped):
            variants = grouped[key]
            if not all(name in variants for name in names):
                continue
            for name in names:
                error, valid = variants[name]
                errors[name].append(error)
                masks[name].append(valid)
        if not errors[names[0]]:
            continue
        metrics = common_cell_metrics(
            {name: (np.concatenate(errors[name]), np.concatenate(masks[name]))
             for name in names})
        # 全变体公共集会因单 LiDAR 几乎无有效格而坍缩；另给每个变体与 full 的成对公共集。
        pairwise = {}
        for name in names:
            if name == 'full':
                continue
            pair = common_cell_metrics(
                {'full': (np.concatenate(errors['full']),
                          np.concatenate(masks['full'])),
                 name: (np.concatenate(errors[name]), np.concatenate(masks[name]))})
            pairwise[name] = {'common_cells': pair['common_cells'],
                              'full_rmse_m': pair['full']['rmse_m'],
                              'variant_rmse_m': pair[name]['rmse_m']}
        table[level] = {'variants': names, 'common_cells': metrics['common_cells'],
                        'cells': {name: metrics[name] for name in names},
                        'pairwise_vs_full': pairwise}
    return table


_TRUTH_CACHE = {}


def _truth(directory, row):
    key = (str(directory), row['cells_file'])
    if key not in _TRUTH_CACHE:
        path = Path(directory)/'cells'/row['cells_file']
        with np.load(path) as data:
            _TRUTH_CACHE[key] = data['truth'].astype(float)
    return _TRUTH_CACHE[key]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--val', default=str(ROOT/'results/thesis/E3.0/fit'))
    parser.add_argument('--test', default=str(ROOT/'results/thesis/E3.1/collect'))
    parser.add_argument('--ablation', default=str(ROOT/'results/thesis/E3.2/collect'))
    parser.add_argument('--calibration',
                        default=str(ROOT/'results/thesis/E3.0/calibration.json'))
    parser.add_argument('--output',
                        default=str(ROOT/'results/thesis/E3.v2_stats_check'))
    args = parser.parse_args()

    calibration = json.loads(Path(args.calibration).read_text())
    val_rows = read_rows(args.val)
    test_rows = read_rows(args.test)

    # 1) 面积级保形校准：验证集每工况最不利分数（真值未达标断面中
    #    fraction_lower − required_fraction 的最大值）。
    by_scenario = {}
    for row in val_rows:
        arrays = load_cells(args.val, row)
        area = arrays['area'] if arrays['area'] is not None else _fallback_area(arrays)
        report = verdict(arrays, scale_for(calibration, row), area)
        if row['truth'] == 'not_achieved':
            score = report['fraction_lower'] - REQUIRED_FRACTION
            by_scenario[row['scenario']] = max(by_scenario.get(row['scenario'], -np.inf),
                                               score)
    scores = [value for value in by_scenario.values()]
    margin = conformal_margin(scores, alpha=ALPHA)

    # 2) 测试集在 margin 下的误达率（聚类 Wilson，每工况一票）与确认率。
    events, clusters, verdicts, truths, plain = [], [], [], [], []
    for row in test_rows:
        arrays = load_cells(args.test, row)
        area = arrays['area'] if arrays['area'] is not None else _fallback_area(arrays)
        report = verdict(arrays, scale_for(calibration, row), area)
        achieved = report['fraction_lower'] >= REQUIRED_FRACTION + margin['margin_c']
        verdicts.append('achieved' if achieved else 'not_achieved')
        plain.append(report['status'])
        truths.append(row['truth'])
        events.append(bool(achieved and row['truth'] == 'not_achieved'))
        clusters.append(row['scenario'])
    clustered = clustered_rate(events, clusters)
    confirmation = confirmation_rate(verdicts, truths)
    # margin 不可行（验证工况 <19）时，另报"按校准 σ 直接判"的确认率作对照。
    confirmation_plain = confirmation_rate(plain, truths)

    # 3) 消融变体的公共格集误差（第 5 节第 2 条）。
    ablation_rows = read_rows(args.ablation)
    common = common_cell_table(ablation_rows, args.ablation,
                               sorted({row['level'] for row in ablation_rows}))

    # 4) 旧数据上的配对检验示例：full 与 no_sigma 的误达指示（按工况配对）。
    pairs = {}
    for row in ablation_rows:
        key = (row['level'], row['variant'], row['scenario'], row.get('section',
                                                                      row['stage']))
        pairs[key] = row
    comparisons = {}
    for level in sorted({row['level'] for row in ablation_rows}):
        full, other = [], []
        for row in ablation_rows:
            if row['level'] != level or row['variant'] != 'full':
                continue
            partner = pairs.get((level, 'no_sigma', row['scenario'],
                                 row.get('section', row['stage'])))
            if partner is None:
                continue
            full.append(bool(row['verdict'] == 'achieved' and
                             row['truth'] == 'not_achieved'))
            other.append(bool(partner['verdict'] == 'achieved' and
                              partner['truth'] == 'not_achieved'))
        comparisons[f'{level}|full_vs_no_sigma'] = mcnemar_test(full, other)

    report = {
        'experiment': 'E3-v2 统计口径离线复核（旧 v1b 数据）',
        'conformal': {'alpha': ALPHA, 'n_scenarios': len(scores),
                      **margin},
        'test_false_achieve_clustered': clustered,
        'test_confirmation': confirmation,
        'test_confirmation_plain': confirmation_plain,
        'common_cell_rmse': common,
        'mcnemar_examples': comparisons,
        'note': '仅证明新统计代码可在旧数据上运行；结论仍以 E3-v2 新断面为准。',
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({'conformal': report['conformal'],
                      'clustered_false_achieve': clustered['rate'],
                      'confirmation': confirmation,
                      'confirmation_plain': confirmation_plain,
                      'common_levels': list(common)}, indent=2, ensure_ascii=False))


def _fallback_area(arrays):
    """旧单元格未存 area 时，用 region 掩码的整格面积近似（仅演示）。"""
    return np.asarray(arrays['valid'], float)*1e-4


if __name__ == '__main__':
    main()
