"""E3-v2 断面观测采集入口（修订计划 P4）。

条件 = 背景等级 × 光照 × 噪声档 × 动态水雾阶段；每个条件观测六类断面
（S0/S50/S100/阈值下/阈值上/难判负）。σ 先按原始值记录，校准系数由
E3.0-v2 在验证集拟合后再用于 E3.2/E3.3。

命令：
    # 冒烟（1 个工况、2 等级、2 光照、3 个动态阶段）
    python experiments/ch3_perception/e3_v2_collect.py --smoke
    # 正式（长跑，由用户启动；10 进程）
    python experiments/ch3_perception/e3_v2_collect.py --split val --workers 10 \
        --output results/thesis/E3.0/v2/collect
    python experiments/ch3_perception/e3_v2_collect.py --split test --workers 10 \
        --output results/thesis/E3.1/v2/collect
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common.interference import load_levels  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
CACHE_DIR = ROOT/'results/thesis/E3.cache'
SECTION_DIR = ROOT/'results/thesis/E3.cache'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='test')
    parser.add_argument('--output', default=None)
    parser.add_argument('--levels', default='none,low,medium,high')
    parser.add_argument('--lighting', default='normal,dim')
    parser.add_argument('--gears', default='1,2')
    parser.add_argument('--phases', default='all',
                        help='all 或逗号分隔：static,spray,stop_0,stop_2,stop_5,stop_10,stop_20')
    parser.add_argument('--cache-dir', default=str(CACHE_DIR))
    parser.add_argument('--section-dir', default=str(SECTION_DIR))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    levels = load_levels()
    selected = {name: levels[name] for name in args.levels.split(',')}
    lighting = args.lighting.split(',')
    gears = [float(value) for value in args.gears.split(',')]
    if args.phases == 'all':
        phases = pe.FOG_PHASES
    else:
        wanted = set(args.phases.split(','))
        phases = tuple(item for item in pe.FOG_PHASES if item[0] in wanted)
    if args.smoke:
        args.limit = 1
        args.workers = 1
        selected = {'none': levels['none'], 'medium': levels['medium']}
        phases = tuple(item for item in pe.FOG_PHASES
                       if item[0] in ('static', 'spray', 'stop_0'))
        args.output = args.output or '/tmp/e3v2_matrix_smoke'
    output = Path(args.output or ROOT/f'results/thesis/E3.1/v2/collect_{args.split}')
    records, summary = pe.run_sections_matrix(
        ASSETS, args.split, selected, lighting, gears, output,
        args.cache_dir, section_dir=args.section_dir, phases=phases,
        workers=args.workers, limit=args.limit)
    print(f'records={summary["records"]} scenarios={summary["scenarios"]} '
          f'wall_time={summary["wall_time_s"]:.0f}s → {output}')
    if summary['missing_sections']:
        print(f'注意：{len(summary["missing_sections"])} 个工况有缺失断面，见 summary.json')


if __name__ == '__main__':
    main()
