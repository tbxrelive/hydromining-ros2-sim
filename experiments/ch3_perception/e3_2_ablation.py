"""E3.2 消融与基线对比：干扰下的重建误差与误达率。

变体（复用 PerceptionConfig 的 E3.pre 开关）
    full          完整方法（双传感器 + 时序滤波 + σ 置信判决）
    no_filter     去时序滤波（filter_mode='none'）
    camera_only   只用 RGB-D 相机
    lidar_only    只用 LiDAR
    no_sigma      去 σ（固定阈值判决，assessment_mode='fixed'）
    single_frame  单帧统计滤波基线（filter_mode='single_frame'）

条件：测试集 30 工况 × 中/高两等级 × 1 倍噪声档；σ 使用 E3.0 冻结的校准系数。

误达率口径
- 主口径（断面级）：判决 achieved 且真值 not_achieved 的断面数 ÷ 真值 not_achieved
  的断面数；另按终局断面（stage=1.0）单独统计一次。
- 二值比例给 Wilson 95% 区间；小样本不能只看点估计。
- 变体对比：同一工况终局断面的误达指示做 McNemar 精确检验（不一致对二项检验）。

命令：
    python experiments/ch3_perception/e3_2_ablation.py
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common import perception_figures as pf  # noqa: E402
from experiments.common.interference import load_levels  # noqa: E402
from experiments.common.stats import paired_wilcoxon, wilson_ci  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
CALIBRATION_PATH = ROOT/'results/thesis/E3.0/calibration.json'
OUTPUT = ROOT/'results/thesis/E3.2/collect'
SOURCES = ('experiments/common/perception_eval.py',
           'src/hydromining_sim/scripts/algorithms/perception/pipeline.py',
           'src/hydromining_sim/scripts/algorithms/perception/assessment.py')

VARIANTS = {
    'full': {},
    'no_filter': {'filter_mode': 'none'},
    'camera_only': {'sensors': 'camera'},
    'lidar_only': {'sensors': 'lidar'},
    'no_sigma': {'assessment_mode': 'fixed'},
    'single_frame': {'filter_mode': 'single_frame'},
}


def rate(hits, total):
    """比例 + Wilson 95% 区间；分母为 0 时返回 (None, None)。"""
    if not total:
        return None, None
    interval = wilson_ci(hits, total)
    return hits/total, (interval if interval else None)


def _mean(values):
    """忽略 None 与非有限值的均值；全空时返回 None（单 LiDAR 等变体可能无有效格）。"""
    finite = [float(value) for value in values
              if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def false_achieve(rows):
    """误达：真值未达标却被判 achieved。"""
    denied = [row for row in rows if row['truth'] == 'not_achieved']
    hits = sum(row['verdict'] == 'achieved' for row in denied)
    return rate(hits, len(denied)) + (hits, len(denied))


def miss_rate(rows):
    """漏判：真值已达标却被判 not_achieved。"""
    achieved = [row for row in rows if row['truth'] == 'achieved']
    hits = sum(row['verdict'] == 'not_achieved' for row in achieved)
    return rate(hits, len(achieved)) + (hits, len(achieved))


def mcnemar(left, right):
    """McNemar 精确检验：left/right 为同一批样本的配对 0/1 结果。"""
    left = np.asarray(left, bool)
    right = np.asarray(right, bool)
    if left.shape != right.shape:
        raise ValueError('paired samples must match')
    only_left = int(np.sum(left & ~right))
    only_right = int(np.sum(right & ~left))
    if only_left + only_right == 0:
        return {'b': only_left, 'c': only_right, 'p_value': 1., 'n_discordant': 0}
    result = binomtest(only_left, only_left + only_right, .5)
    return {'b': only_left, 'c': only_right, 'p_value': float(result.pvalue),
            'n_discordant': only_left + only_right}


def final_stage_rows(records):
    """每个 (等级, 变体, 工况) 的终局断面。"""
    table = {}
    for row in records:
        if row['stage'] != 1.0:
            continue
        key = (row['level'], row['variant'], row['scenario'])
        table[key] = row
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(OUTPUT))
    parser.add_argument('--levels', default='medium,high')
    parser.add_argument('--calibration', default=str(CALIBRATION_PATH))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    calibration = json.loads(Path(args.calibration).read_text())
    levels = load_levels()
    selected = {name: levels[name] for name in args.levels.split(',')}
    scales = {name: calibration['scales'][name] for name in selected}
    started = time.monotonic()
    records = pe.run_matrix(ASSETS, 'test', selected, [1.], VARIANTS,
                            args.output, calibrated_scales=scales,
                            limit=2 if args.smoke else None,
                            workers=args.workers)

    groups = {}
    for row in records:
        groups.setdefault((row['level'], row['variant']), []).append(row)
    summary = {}
    for (level, variant), rows in sorted(groups.items()):
        final = [row for row in rows if row['stage'] == 1.0]
        fa, fa_ci, fa_hits, fa_total = false_achieve(rows)
        fa_final, fa_final_ci, _, _ = false_achieve(final)
        miss, miss_ci, miss_hits, miss_total = miss_rate(rows)
        summary[f'{level}|{variant}'] = {
            'rmse_m_mean': _mean([r['rmse_m'] for r in rows]),
            'p95_m_mean': _mean([r['p95_m'] for r in rows]),
            'coverage_raw_mean': _mean([r['coverage_raw'] for r in rows]),
            'valid_fraction_mean': _mean([r['valid_fraction'] for r in rows]),
            'false_achieve': fa, 'false_achieve_ci': fa_ci,
            'false_achieve_hits': fa_hits, 'false_achieve_denominator': fa_total,
            'false_achieve_final': fa_final, 'false_achieve_final_ci': fa_final_ci,
            'miss_rate': miss, 'miss_rate_ci': miss_ci,
            'miss_hits': miss_hits, 'miss_denominator': miss_total,
            'verdict_counts': {status: int(sum(r['verdict'] == status for r in rows))
                               for status in pe.VERDICTS},
        }

    # 与 full 的配对比较：终局断面的误达指示与 P95 误差。
    table = final_stage_rows(records)
    comparisons = {}
    for level in selected:
        scenarios = sorted({key[2] for key in table if key[0] == level})
        for variant in VARIANTS:
            if variant == 'full':
                continue
            full_rows = [table.get((level, 'full', name)) for name in scenarios]
            other_rows = [table.get((level, variant, name)) for name in scenarios]
            paired = [(a, b) for a, b in zip(full_rows, other_rows)
                      if a and b and a['p95_m'] is not None and b['p95_m'] is not None]
            if not paired:
                continue
            full_false = [a['truth'] == 'not_achieved' and a['verdict'] == 'achieved'
                          for a, _ in paired]
            other_false = [b['truth'] == 'not_achieved' and b['verdict'] == 'achieved'
                           for _, b in paired]
            p95 = paired_wilcoxon([b['p95_m'] for _, b in paired],
                                  [a['p95_m'] for a, _ in paired])
            comparisons[f'{level}|{variant}'] = {
                'mcnemar_false_achieve': mcnemar(full_false, other_false),
                'wilcoxon_p95_full_lower': p95,
                'n_pairs': len(paired),
            }

    report = {
        'experiment': 'E3.2', 'levels': list(selected), 'noise_gears': [1.],
        'variants': list(VARIANTS), 'records': len(records),
        'calibration': {name: scales[name] for name in selected},
        'groups': summary, 'comparisons_vs_full': comparisons,
        'judgement': {
            'false_achieve_le_5pct': {
                level: (summary[f'{level}|full']['false_achieve'] is not None and
                        summary[f'{level}|full']['false_achieve'] <= .05)
                for level in selected},
            'variant_significance': {
                key: {'p_value': comparison['mcnemar_false_achieve']['p_value'],
                      'significant': comparison['mcnemar_false_achieve']['p_value'] < .05}
                for key, comparison in comparisons.items()},
        },
        'wall_time_s': time.monotonic()-started,
    }
    output = Path(args.output)
    pe.write_run(output, records, {
        'experiment': 'E3.2', 'purpose': '干扰下消融与基线对比',
        'variants': VARIANTS, 'levels': list(selected),
        'calibration': calibration['scales'],
        'code_sha256': hashlib.sha256(
            b''.join((ROOT/path).read_bytes() for path in SOURCES)).hexdigest(),
        'sources': list(SOURCES)})
    (output/'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    figures = output/'figures'
    figures.mkdir(parents=True, exist_ok=True)
    pf.level_variant_bar(summary, figures/'false_achieve_by_variant.png',
                         'false_achieve', 'false-achieve rate by variant',
                         'false-achieve rate', reference=.05, value_format='{:.2f}')
    pf.level_variant_bar(summary, figures/'p95_by_variant.png',
                         'p95_m_mean', 'P95 retreat error by variant',
                         'P95 [m]', value_format='{:.4f}')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
