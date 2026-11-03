"""E3.0 σ 校准（⛔ 关卡）：拟合在验证集、验收在测试集（严格分离）。

目的
- 各干扰等级下，真值退缩量落在报告的 95% 区间内的比例（覆盖率）必须在
  0.90–0.98 之间；不达标则先修正噪声模型，不得跳过。
- 拟合与验收使用不相交的墙面：拟合用验证种子 30–32，验收用测试种子 20–25
  （直接复用 E3.1 的 240 条断面记录，不重跑仿真）。

口径
- 覆盖率用 k=1.96（双侧 95%）；判决仍用单侧 confidence_k=1.645。
- 逐格误差 err = δ̂ − δ（真值经 2×2 块均值降到 0.01 m 感知网格）。
- 每个等级×噪声档拟合一个标量 sigma_scale：σ_cal = sigma_scale·σ。
- 拟合量由每行保存的 coverage_grid（c=0.2–4.0 的覆盖率曲线）按格数加权汇总，
  再在曲线上插值到目标覆盖率 0.95，对应就是 sigma_scale。

命令：
    python experiments/ch3_perception/e3_0_sigma_calibration.py --phase collect
    python experiments/ch3_perception/e3_0_sigma_calibration.py --phase fit
    python experiments/ch3_perception/e3_0_sigma_calibration.py --phase accept
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common import perception_figures as pf  # noqa: E402
from experiments.common.interference import load_levels  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
OUTPUT = ROOT/'results/thesis/E3.0'
FIT_DIR = OUTPUT/'fit'
TEST_DIR = ROOT/'results/thesis/E3.1/collect'
CALIBRATION_PATH = OUTPUT/'calibration.json'
COVERAGE_K = 1.96
TARGET = .95
ACCEPT_RANGE = (.90, .98)
SOURCES = ('experiments/common/perception_eval.py',
           'src/hydromining_sim/scripts/algorithms/perception/sensor_model.py')


def read_rows(directory):
    path = Path(directory)/'rows.jsonl'
    if not path.exists():
        raise SystemExit(f'缺少断面记录: {path}')
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def group_key(row):
    # 噪声档键与 run_matrix 的 str(gear) 一致（'1.0' / '2.0'）。
    return f"{row['level']}|{row['noise_gear']:.1f}"


def pooled_curve(rows):
    """按格数加权的汇总覆盖率曲线（对应 sigma_scale 网格）。"""
    curve = np.zeros(len(pe.COVERAGE_SCALES), float)
    total = 0.
    for row in rows:
        values = row.get('coverage_grid')
        if not values or not row['cells']:
            continue
        curve += row['cells']*np.asarray(values, float)
        total += row['cells']
    return curve/total if total else curve


def curve_at(curve, scale):
    """在覆盖率曲线上插值到任意 sigma_scale。"""
    return float(np.interp(scale, pe.COVERAGE_SCALES, curve))


def fit_scale(rows, target=TARGET):
    """二分插值：找覆盖率首次达到目标值的 sigma_scale。"""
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


def phase_collect(workers=6):
    """验证集采集：只用于拟合，绝不参与验收。"""
    levels = load_levels()
    started = time.monotonic()
    records = pe.run_matrix(ASSETS, 'val', levels, [1., 2.], {'full': {}}, FIT_DIR,
                            workers=workers)
    summary = {'experiment': 'E3.0', 'phase': 'collect', 'split': 'val',
               'levels': list(levels), 'noise_gears': [1., 2.],
               'records': len(records),
               'by_condition': pe.summarize_records(records),
               'wall_time_s': time.monotonic()-started}
    pe.write_run(FIT_DIR, records, {
        'experiment': 'E3.0', 'phase': 'collect（拟合集）', 'split': 'val',
        'purpose': 'σ 校准系数拟合；验收只用测试集', 'levels': list(levels),
        'code_sha256': hashlib.sha256(
            b''.join((ROOT/path).read_bytes() for path in SOURCES)).hexdigest()})
    (FIT_DIR/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'验证集采集完成：{len(records)} 行，{time.monotonic()-started:.0f} s')


def phase_fit():
    rows = read_rows(FIT_DIR)
    groups = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)
    scales, fit = {}, {}
    for key in sorted(groups):
        level, gear = key.split('|')
        scale, curve, status = fit_scale(groups[key])
        before = curve_at(curve, 1.)
        after = curve_at(curve, scale)
        scales.setdefault(level, {})[gear] = round(scale, 4)
        fit[key] = {'sigma_scale': round(scale, 4),
                    'coverage_before': round(before, 4),
                    'coverage_after': round(after, 4),
                    'status': status,
                    'cells': int(sum(row['cells'] for row in groups[key]))}
    calibration = {
        'experiment': 'E3.0', 'k': COVERAGE_K, 'target': TARGET,
        'fit_split': 'val（种子 30–32）', 'accept_split': 'test（种子 20–25，经 E3.1）',
        'coverage_scales': list(pe.COVERAGE_SCALES),
        'scales': scales, 'fit': fit,
        'note': 'sigma_scale 由验证集拟合后在 E3.1/E3.2/E3.3 冻结使用；'
                '验收只看测试集覆盖率是否落在 0.90–0.98。',
    }
    CALIBRATION_PATH.write_text(json.dumps(calibration, indent=2, ensure_ascii=False))
    print(json.dumps({key: fit[key] for key in fit}, indent=2))
    print(f'校准表写入 {CALIBRATION_PATH}')


def load_calibration(path=CALIBRATION_PATH):
    if not Path(path).exists():
        raise SystemExit(f'缺少校准表 {path}，先运行 --phase fit')
    return json.loads(Path(path).read_text())


def phase_accept(test_dir=TEST_DIR):
    """独立验收：测试集断面记录按冻结系数重算覆盖率。"""
    calibration = load_calibration()
    rows = read_rows(test_dir)
    groups = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)
    groups_report, passed = {}, True
    for key in sorted(groups):
        level, gear = key.split('|')
        scale = float(calibration['scales'][level][gear])
        curve = pooled_curve(groups[key])
        coverage = curve_at(curve, scale)
        ok = ACCEPT_RANGE[0] <= coverage <= ACCEPT_RANGE[1]
        groups_report[key] = {'sigma_scale': scale,
                              'coverage_at_scale': round(coverage, 4),
                              'coverage_raw': round(curve_at(curve, 1.), 4),
                              'cells': int(sum(row['cells'] for row in groups[key])),
                              'pass': bool(ok)}
        passed = passed and ok
    summary = {
        'experiment': 'E3.0', 'phase': 'accept', 'test_dir': str(test_dir),
        'criterion': f'覆盖率 ∈ [{ACCEPT_RANGE[0]}, {ACCEPT_RANGE[1]}]（k={COVERAGE_K}）',
        'groups': groups_report, 'pass': bool(passed),
        'fit_groups': calibration['fit'],
    }
    (OUTPUT/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    figures = OUTPUT/'figures'
    figures.mkdir(parents=True, exist_ok=True)
    figure_summary = {key: {'coverage_raw_mean': block['coverage_at_scale']}
                      for key, block in groups_report.items()}
    pf.coverage_bar(figure_summary, figures/'coverage_after_calibration.png')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('collect', 'fit', 'accept'), required=True)
    parser.add_argument('--test-dir', default=str(TEST_DIR))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.phase == 'collect':
        phase_collect(args.workers)
    elif args.phase == 'fit':
        phase_fit()
    else:
        phase_accept(Path(args.test_dir))


if __name__ == '__main__':
    main()
