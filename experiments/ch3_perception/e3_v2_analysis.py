"""E3-v2 分析：σ 校准拟合/独立验收、三分类判决与面积级校准（P4 后处理）。

数据来自 `e3_v2_collect.py` 的断面观测：
    验证集 results/thesis/E3.0/v2/collect/{rows.jsonl,cells/}
    测试集 results/thesis/E3.1/v2/collect/{rows.jsonl,cells/}

分组 = 背景等级 × 光照 × 噪声档 × 动态水雾阶段；每个组拟合一个 sigma_scale
（与第一版按等级查表同构；若连续退化模型不可行，按计划 6 节退回查表并把
"假设干扰等级已知"写为局限）。

命令：
    python experiments/ch3_perception/e3_v2_analysis.py fit
    python experiments/ch3_perception/e3_v2_analysis.py accept
    python experiments/ch3_perception/e3_v2_analysis.py verdict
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
    clustered_rate, confirmation_rate, conformal_margin)

REQUIRED_DEPTH = .05
REQUIRED_FRACTION = .9
CONFIDENCE_K = 1.645
ALPHA = .05
# 判定覆盖率所需的最少有效格数（低于此值的组只报告、不判定）
MIN_JUDGE_CELLS = 500
OUTPUT = ROOT/'results/thesis/E3.0/v2'
VAL = ROOT/'results/thesis/E3.0/v2/collect'
TEST = ROOT/'results/thesis/E3.1/v2/collect'


def read_rows(directory):
    path = Path(directory)/'rows.jsonl'
    if not path.exists():
        raise SystemExit(f'缺少断面记录: {path}（先运行 e3_v2_collect.py）')
    return [json.loads(line) for line in path.read_text().splitlines() if line]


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


def phase_fit():
    rows = read_rows(VAL)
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
    OUTPUT.mkdir(parents=True, exist_ok=True)
    calibration = {'experiment': 'E3.0-v2', 'k': 1.96, 'target': .96,
                   'fit_split': 'val', 'accept_split': 'test',
                   'coverage_scales': list(pe.COVERAGE_SCALES),
                   'scales': scales, 'fit': fit,
                   'note': ('按 背景等级×光照×噪声档×动态阶段 查表；'
                            '未启用连续退化模型时，将「假设干扰等级已知」写入局限。')}
    (OUTPUT/'calibration.json').write_text(json.dumps(calibration, indent=2,
                                                       ensure_ascii=False))
    print(json.dumps(fit, indent=2, ensure_ascii=False))


def phase_accept():
    calibration = json.loads((OUTPUT/'calibration.json').read_text())
    rows = read_rows(TEST)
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
               'groups': report}
    (OUTPUT/'acceptance.json').write_text(json.dumps(summary, indent=2,
                                                      ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _verdict(arrays, scale):
    change = {'delta': arrays['delta'].astype(float),
              'sigma': arrays['sigma'].astype(float)*scale,
              'valid': arrays['valid'].astype(bool)}
    return assess(change, arrays['area'], REQUIRED_DEPTH, REQUIRED_FRACTION,
                  CONFIDENCE_K, mode='sigma', calibrated=True)


def phase_verdict():
    calibration = json.loads((OUTPUT/'calibration.json').read_text())
    rows = read_rows(TEST)
    val_rows = read_rows(VAL)
    # 面积级保形校准：验证集每工况最不利分数（真值未达标断面）
    worst = {}
    for row in val_rows:
        scale = calibration['scales'].get(group_key(row))
        if scale is None:
            continue
        report = _verdict(load_cells(VAL, row), scale)
        if row['truth'] == 'not_achieved':
            score = report['fraction_lower'] - REQUIRED_FRACTION
            worst[row['scenario']] = max(worst.get(row['scenario'], -np.inf), score)
    margin = conformal_margin(list(worst.values()), alpha=ALPHA)
    events, clusters, verdicts, truths, records = [], [], [], [], []
    for row in rows:
        scale = calibration['scales'].get(group_key(row))
        if scale is None:
            continue
        report = _verdict(load_cells(TEST, row), scale)
        achieved = report['fraction_lower'] >= REQUIRED_FRACTION + margin['margin_c']
        verdicts.append('achieved' if achieved else 'not_achieved')
        truths.append(row['truth'])
        events.append(bool(achieved and row['truth'] == 'not_achieved'))
        clusters.append(row['scenario'])
        records.append((row, achieved))
    false_achieve = clustered_rate(events, clusters)
    confirmation = confirmation_rate(verdicts, truths)

    def group_report(selected):
        ev = [bool(a and r['truth'] == 'not_achieved') for r, a in selected]
        cl = [r['scenario'] for r, a in selected]
        achieved_truth = [r['truth'] == 'achieved' for r, a in selected]
        hits = sum(achieved_truth) if achieved_truth else 0
        confirmed = sum(1 for (r, a) in selected if a and r['truth'] == 'achieved')
        insufficient = sum(1 for r, a in selected
                           if r.get('verdict') == 'insufficient_evidence')
        return {'rows': len(selected), 'false_achieve': clustered_rate(ev, cl),
                'confirmation_rate': confirmed/hits if hits else None,
                'achieved_truth_rows': hits,
                'insufficient_rows': insufficient,
                'insufficient_fraction': insufficient/max(len(selected), 1)}

    groups = {}
    for name, selector in (
            ('level', lambda r: r['level']),
            ('lighting', lambda r: r['lighting']),
            ('fog_phase', lambda r: r['fog_phase'])):
        buckets = {}
        for item in records:
            buckets.setdefault(selector(item[0]), []).append(item)
        groups[name] = {key: group_report(value)
                        for key, value in sorted(buckets.items())}
    high = groups['level'].get('high', {})
    judgement = {
        'false_achieve_all_groups_le_5pct': all(
            block['false_achieve']['rate'] is None or
            block['false_achieve']['rate'] <= .05
            for group in groups.values() for block in group.values()),
        'high_insufficient_dominant': (high.get('insufficient_rows', 0) >=
                                       high.get('achieved_truth_rows', 0)),
        'conformal_feasible': margin['feasible'],
    }
    summary = {'experiment': 'E3.3-v2', 'conformal': margin,
               'false_achieve': false_achieve, 'confirmation': confirmation,
               'groups': groups, 'judgement': judgement,
               'note': '面积级校准在验证集以工况为单位；测试集检验。'}
    out = ROOT/'results/thesis/E3.3/v2'
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('fit', 'accept', 'verdict'))
    main_args = parser.parse_args()
    {'fit': phase_fit, 'accept': phase_accept, 'verdict': phase_verdict}[
        main_args.phase]()


if __name__ == '__main__':
    main()
