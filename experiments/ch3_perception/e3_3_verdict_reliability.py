"""E3.3 三分类判决可靠性：混淆矩阵、误达率与漏判率。

不重跑仿真：直接读取 E3.1 的 240 条断面记录与逐格数组，用 E3.0 冻结的
校准系数重算判决，再与真值三分类对照。可附带读取 E3.2 的消融记录做对照。

口径
- 真值三分类：0.005 m 网格上按 required_depth / required_fraction 判定（E3.1 已存）；
- 感知判决：δ − 1.645·σ_cal ≥ required_depth 的面积比例 ≥ 0.90 为 achieved；
  乐观上界 < 0.90 为 not_achieved；其余 insufficient_evidence；
- 误达率 = 判 achieved 且真值 not_achieved 的断面 ÷ 真值 not_achieved 断面；
  漏判率 = 判 not_achieved 且真值 achieved 的断面 ÷ 真值 achieved 断面；
  二值比例给 Wilson 95% 区间。
- 一致性自检：同一批数组在 σ 不缩放（scale=1）时重算的判决必须等于 E3.1
  记录的判决，否则口径不一致，直接报错。

命令：
    python experiments/ch3_perception/e3_3_verdict_reliability.py
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.assessment import assess, circle_fractions  # noqa: E402
from algorithms.perception.wall_frame import WallFrame  # noqa: E402
from experiments.common import perception_figures as pf  # noqa: E402
from experiments.common.stats import wilson_ci  # noqa: E402
from experiments.common.task import load_task  # noqa: E402

ROWS_DIR = ROOT/'results/thesis/E3.1/collect'
CALIBRATION_PATH = ROOT/'results/thesis/E3.0/calibration.json'
OUTPUT = ROOT/'results/thesis/E3.3'
STATUSES = ('achieved', 'not_achieved', 'insufficient_evidence')
TRUTHS = ('achieved', 'not_achieved')
SOURCES = ('experiments/ch3_perception/e3_3_verdict_reliability.py',
           'src/hydromining_sim/scripts/algorithms/perception/assessment.py')


def read_rows(directory):
    path = Path(directory)/'rows.jsonl'
    if not path.exists():
        raise SystemExit(f'缺少断面记录: {path}（先运行 E3.1）')
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def geometry():
    """感知网格的面积权重（与管线同一 extent / resolution / 直径）。"""
    task = load_task()
    frame = WallFrame.from_normal(task.region_center, task.wall_normal)
    centers = frame.grid(.5, .01)
    area = circle_fractions(centers, .01, task.diameter/2)*.01**2
    return task, area


def load_arrays(directory, row):
    path = Path(directory)/'cells'/row['cells_file']
    if not path.exists():
        raise SystemExit(f'缺少逐格数组: {path}')
    with np.load(path) as data:
        arrays = {key: data[key] for key in ('delta', 'sigma', 'valid')}
        # 会话坐标系下的面积权重随数组落盘；旧数据没有时回退到任务坐标系。
        if 'area' in data:
            arrays['area'] = data['area']
        return arrays


def verdict(arrays, scale, area, task):
    change = {'delta': arrays['delta'].astype(float),
              'sigma': arrays['sigma'].astype(float)*scale,
              'valid': arrays['valid'].astype(bool)}
    return assess(change, area, task.required_depth, task.required_fraction,
                  1.645, mode='sigma', calibrated=True)


def scale_for(calibration, row):
    return float(calibration['scales'][row['level']][f"{row['noise_gear']:.1f}"])


def rate(hits, denominator):
    if not denominator:
        return None, None
    interval = wilson_ci(hits, denominator)
    return hits/denominator, interval


def confusion(rows):
    matrix = {status: {truth: 0 for truth in TRUTHS} for status in STATUSES}
    unknown = 0
    for row in rows:
        truth = row['truth']
        if truth not in TRUTHS:
            unknown += 1
            continue
        matrix[row['verdict']][truth] += 1
    return {'matrix': matrix, 'unknown_truth': unknown}


def group_report(rows):
    """误达/漏判/证据不足比例与 Wilson 区间。"""
    denied = [row for row in rows if row['truth'] == 'not_achieved']
    achieved = [row for row in rows if row['truth'] == 'achieved']
    fa_hits = sum(row['verdict'] == 'achieved' for row in denied)
    miss_hits = sum(row['verdict'] == 'not_achieved' for row in achieved)
    fa_rate, fa_ci = rate(fa_hits, len(denied))
    miss_rate, miss_ci = rate(miss_hits, len(achieved))
    insufficient = sum(row['verdict'] == 'insufficient_evidence' for row in rows)
    achieved_verdict = sum(row['verdict'] == 'achieved' for row in rows)
    return {
        'rows': len(rows), 'confusion': confusion(rows),
        'false_achieve': fa_rate, 'false_achieve_ci': fa_ci,
        'false_achieve_hits': fa_hits, 'false_achieve_denominator': len(denied),
        'miss_rate': miss_rate, 'miss_rate_ci': miss_ci,
        'miss_hits': miss_hits, 'miss_denominator': len(achieved),
        'insufficient_fraction': insufficient/len(rows) if rows else None,
        'insufficient_verdicts': insufficient,
        'achieved_verdicts': achieved_verdict,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', default=str(ROWS_DIR))
    parser.add_argument('--calibration', default=str(CALIBRATION_PATH))
    parser.add_argument('--ablation', default=str(ROOT/'results/thesis/E3.2/collect'))
    parser.add_argument('--output', default=str(OUTPUT))
    args = parser.parse_args()

    calibration = json.loads(Path(args.calibration).read_text())
    task, area = geometry()
    rows = read_rows(args.rows)

    mismatch = 0
    for row in rows:
        arrays = load_arrays(args.rows, row)
        row_area = arrays.get('area', area)
        raw = verdict(arrays, 1.0, row_area, task)['status']
        if raw != row['verdict']:
            mismatch += 1
        row['verdict'] = verdict(arrays, scale_for(calibration, row), row_area,
                                 task)['status']
    if mismatch:
        raise SystemExit(f'口径不一致：{mismatch} 条记录在 σ 不缩放时复算判决与记录不同')

    by_level = {}
    for row in rows:
        by_level.setdefault(row['level'], []).append(row)
    groups = {f'{level}|all': group_report(group_rows)
              for level, group_rows in sorted(by_level.items())}
    by_level_gear = {}
    for row in rows:
        by_level_gear.setdefault(f"{row['level']}|{row['noise_gear']:.1f}", []).append(row)
    groups.update({key: group_report(group_rows)
                   for key, group_rows in sorted(by_level_gear.items())})
    # 终局断面单独统计一次（每个工况一票）。
    final = {}
    for row in rows:
        if row['stage'] == 1.0:
            final.setdefault(row['level'], []).append(row)
    final_groups = {f'{level}|final': group_report(group_rows)
                    for level, group_rows in sorted(final.items())}

    false_ok = all(block['false_achieve'] is not None and block['false_achieve'] <= .05
                   for key, block in groups.items() if key.endswith('|all'))
    high = groups.get('high|all')
    insufficient_dominant = bool(
        high and high['insufficient_verdicts'] > high['achieved_verdicts'])
    verdicts = {
        'criterion_false_achieve_le_5pct': bool(false_ok),
        'criterion_high_insufficient_dominant': insufficient_dominant,
        'recompute_consistency': True,
    }

    ablation = None
    ablation_rows = read_rows(args.ablation) if Path(args.ablation, 'rows.jsonl').exists() else None
    if ablation_rows:
        groups_abl = {}
        for row in ablation_rows:
            groups_abl.setdefault((row['level'], row['variant']), []).append(row)
        ablation = {f'{level}|{variant}': group_report(group_rows)
                    for (level, variant), group_rows in sorted(groups_abl.items())}

    report = {
        'experiment': 'E3.3', 'rows_source': str(args.rows),
        'calibration': calibration['scales'],
        'criterion': '误达率 ≤ 5%；高干扰下 insufficient_evidence 为主',
        'groups': groups, 'final_stage_groups': final_groups,
        'ablation_groups': ablation, 'judgement': verdicts,
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (output/'confusion.json').write_text(json.dumps(
        {key: block['confusion'] for key, block in groups.items()},
        indent=2, ensure_ascii=False))
    (output/'manifest.json').write_text(json.dumps({
        'experiment': 'E3.3', 'rows_source': str(args.rows),
        'code_sha256': hashlib.sha256(
            b''.join((ROOT/path).read_bytes() for path in SOURCES)).hexdigest(),
        'sources': list(SOURCES)}, indent=2, ensure_ascii=False))
    figures = output/'figures'
    figures.mkdir(parents=True, exist_ok=True)
    for level in ('none', 'low', 'medium', 'high'):
        block = groups.get(f'{level}|all')
        if block:
            pf.confusion_heat(block['confusion'], figures/f'confusion_{level}.png',
                              title=f'verdict confusion — {level} interference')
    print(json.dumps({'judgement': verdicts,
                      'groups': {key: {k: block[k] for k in (
                          'false_achieve', 'false_achieve_ci', 'miss_rate',
                          'insufficient_fraction')} for key, block in groups.items()}},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
