"""E3-v2 断面生成入口（修订计划第 4 节，P3）。

从旧 S0/S50/S100 几何继续喷射，逐发保存快照并按区间挑选六类断面：
S0/S50/S100、阈值下方 [0.80,0.90)、阈值上方 [0.90,0.95]、难判负样本
（目标 4.8 cm、97% 面积）。旧缓存只在构造状态时使用，真值从同一 φ 读取。

命令：
    # 冒烟（2 个工况、每条轨迹 3 发，写临时目录，不污染正式缓存）
    python experiments/ch3_perception/e3_pre_sections_generate.py --smoke
    # 正式（用户启动；说明见 docs/阶段文档/阶段3-感知与评估/01-E3v2修订计划.md）
    python experiments/ch3_perception/e3_pre_sections_generate.py --workers 10
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from experiments.common import perception_eval as pe  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
CACHE_DIR = ROOT/'results/thesis/E3.cache'
OUTPUT = ROOT/'results/thesis/E3.cache/sections'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(OUTPUT))
    parser.add_argument('--cache-dir', default=str(CACHE_DIR),
                        help='旧 S0/S50/S100 缓存目录（只读）')
    parser.add_argument('--section-dir', default=None,
                        help='新轨迹缓存目录；默认与 cache-dir 相同')
    parser.add_argument('--splits', default='val,test')
    parser.add_argument('--supplement', type=int, default=0,
                        help='补足工况数（按 plan_supplement 的建议，最多 12）')
    parser.add_argument('--supplement-start', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--continuation-shots', type=int, default=None,
                        help='续跑发数；默认 = 旧轨迹预算 − S50 发数')
    parser.add_argument('--legacy-max-shots', type=int, default=80)
    parser.add_argument('--hard-shots', type=int, default=80)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.limit = 2
        args.continuation_shots = 3
        args.hard_shots = 3
        args.workers = 1
        args.section_dir = '/tmp/e3v2_sections_smoke'
        args.output = '/tmp/e3v2_sections_smoke/rows'
    splits = tuple(value.strip() for value in args.splits.split(','))
    rows, summary = pe.run_section_generation(
        ASSETS, args.output, splits=splits, supplement_count=args.supplement,
        supplement_start=args.supplement_start, cache_dir=args.cache_dir,
        section_dir=args.section_dir, legacy_max_shots=args.legacy_max_shots,
        continuation_shots=args.continuation_shots, hard_shots=args.hard_shots,
        workers=args.workers, limit=args.limit)
    print('class_counts:', summary['class_counts'])
    print('supplement:', summary['supplement'])
    print('missing_counts:', summary['missing_counts'])
    print(f"结果写入 {Path(args.output)/'summary.json'}")


if __name__ == '__main__':
    main()
