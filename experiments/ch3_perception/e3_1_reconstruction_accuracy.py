"""E3.1 重建精度：干扰等级 × 测试墙面 × 初始工况（L2 全管线）。

流程
- 场景库测试集 30 工况 × 4 干扰等级 × 2 噪声档；
- 每个工况用真值缺口贪心喷射（只构造状态，不进感知）生成
  0 / 50% / 100% 三个断面并保存几何快照；各干扰条件在快照上只做观测，
  使重建误差只随干扰变化；
- 真值 0.005 m 网格经 `block_mean` 2×2 降到 0.01 m 感知网格后逐格比较。

真值比较口径（E3.0–E3.3 统一）
- 比较在感知网格 0.01 m 上进行，同一 WallFrame、同一 extent 0.5 m；
- 入样格：任务圆内、`change['valid']` 为真且有真值的格；
- 误差 err = δ̂ − δ，覆盖率用 k=1.96（双侧），判决另用 1.645（单侧）。

命令：
    python experiments/ch3_perception/e3_1_reconstruction_accuracy.py
    python experiments/ch3_perception/e3_1_reconstruction_accuracy.py --smoke
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common import perception_figures as pf  # noqa: E402
from experiments.common.interference import load_levels  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
SOURCES = ('experiments/common/perception_eval.py',
           'src/hydromining_sim/scripts/algorithms/perception/pipeline.py',
           'src/hydromining_sim/scripts/algorithms/perception/config.py')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(ROOT/'results/thesis/E3.1/collect'))
    parser.add_argument('--split', default='test')
    parser.add_argument('--levels', default='none,low,medium,high')
    parser.add_argument('--gears', default='1,2')
    parser.add_argument('--max-shots', type=int, default=80)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--limit', type=int, default=None, help='冒烟时限制工况数')
    parser.add_argument('--smoke', action='store_true', help='只跑 2 个工况、1 个等级')
    args = parser.parse_args()

    levels = load_levels()
    names = args.levels.split(',')
    for name in names:
        if name not in levels:
            parser.error(f'未知干扰等级: {name}')
    selected = {name: levels[name] for name in names}
    gears = [float(value) for value in args.gears.split(',')]
    limit = 2 if args.smoke else args.limit
    if args.smoke:
        selected = {'none': levels['none'], 'medium': levels['medium']}

    started = time.monotonic()
    output = Path(args.output)
    records = pe.run_matrix(ASSETS, args.split, selected, gears, {'full': {}},
                            output, max_shots=args.max_shots, limit=limit,
                            workers=args.workers)
    summary = {
        'experiment': 'E3.1', 'split': args.split,
        'levels': list(selected), 'noise_gears': gears,
        'stages': list(pe.STAGES),
        'scenarios': len({row['scenario'] for row in records}),
        'records': len(records),
        'by_condition': pe.summarize_records(records),
        'by_level': pe.summarize_records(records, keys=('level',)),
        'by_level_gear': pe.summarize_records(records, keys=('level', 'noise_gear')),
        'wall_time_s': time.monotonic()-started,
    }
    pe.write_run(output, records, {
        'experiment': 'E3.1', 'purpose': '干扰下的重建精度（L2 全管线）',
        'levels': {name: selected[name].as_dict() for name in selected},
        'noise_gears': gears, 'stages': list(pe.STAGES),
        'assets': str(ASSETS.relative_to(ROOT)),
        'local_patch_extent_m': pe.LOCAL_PATCH_EXTENT,
        'truth_alignment': '0.005 m 真值经 block_mean 2x2 降到 0.01 m 感知网格',
        'code_sha256': hashlib.sha256(
            b''.join((ROOT/path).read_bytes() for path in SOURCES)).hexdigest(),
        'sources': list(SOURCES)})
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    figures = output/'figures'
    figures.mkdir(parents=True, exist_ok=True)
    pf.coverage_bar(summary['by_level_gear'], figures/'coverage_by_level.png')
    pf.rmse_line(summary['by_level_gear'], figures/'rmse_by_level.png')
    print(json.dumps({'records': summary['records'],
                      'wall_time_s': round(summary['wall_time_s'], 1)}, indent=2))
    for key, block in summary['by_level_gear'].items():
        print(f'{key:>18}  RMSE {block["rmse_m_mean"]*1000:6.2f} mm  '
              f'P95 {block["p95_m_mean"]*1000:6.2f} mm  '
              f'覆盖率 {block["coverage_raw_mean"]:.3f}  '
              f'有效覆盖 {block["valid_fraction_mean"]:.3f}')


if __name__ == '__main__':
    main()
