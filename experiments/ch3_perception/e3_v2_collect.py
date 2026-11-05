"""E3-v2 断面观测采集入口（修订计划 P4；v2.1 完整方法 = 退化感知 σ）。

观测设计（与计划 6 节对应，避免全交叉把计算量放大 7 倍）：
- main：背景等级 4 × 光照 2 × 噪声档 2，**静态**阶段 × 六类断面
  （每工况 16 组 × 6 断面 = 96 次观测）；
- fog ：动态水雾阶段（喷射中、停喷 0/2/5/10/20 s）在"中干扰 × 正常光照 × 1 档"
  下单独一组（7 组 × 6 断面 = 42 次观测）；
- all ：两组依次跑并合并到同一目录（默认）。

σ 来源（5.D）：完整方法 full = `sigma_source=degradation`（σ_基础 × g(可观测
特征)）+ `model_variance_mode=noise_aware`（代理 C 诊断 2 的模型方差语义修正）；
`--sigma-source fixed` 采集旧完整方法（记为 fixed_weight 变体，legacy 模型方差，
作为消融基线）。E3.2 的 fixed_weight 对比主要由 e3_v2_ablation.py 的配对采集提供。
新 hard 断面类由 e3_pre_sections_generate.py 生成到 --section-dir（代理 E 的
缓存接口，kind='hard'），本脚本经 load_scenario_sections 直接消费。

命令：
    # 冒烟
    python experiments/ch3_perception/e3_v2_collect.py --smoke
    # 正式（长跑，由用户启动；5 进程/任务）
    python experiments/ch3_perception/e3_v2_collect.py --split val --workers 5 \
        --output results/thesis/E3.0/v2.1/collect
    python experiments/ch3_perception/e3_v2_collect.py --split test --workers 5 \
        --output results/thesis/E3.1/v2.1/collect
"""
import argparse
import json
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
STATIC = (('static', None, None),)
FOG = tuple(item for item in pe.FOG_PHASES if item[0] != 'static')


def build_designs(design, levels, split):
    main = {'name': 'main', 'levels': levels,
            'lighting': ['normal', 'dim'], 'gears': [1.0, 2.0], 'phases': STATIC}
    fog = {'name': 'fog', 'levels': {'medium': levels['medium']},
           'lighting': ['normal'], 'gears': [1.0], 'phases': FOG}
    if design == 'main':
        return [main]
    if design == 'fog':
        return [fog]
    return [main, fog]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='test')
    parser.add_argument('--output', default=None)
    parser.add_argument('--design', default='all', choices=('main', 'fog', 'all'))
    parser.add_argument('--levels', default='none,low,medium,high')
    parser.add_argument('--cache-dir', default=str(CACHE_DIR))
    parser.add_argument('--section-dir', default=str(SECTION_DIR))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--sigma-source', default='degradation',
                        choices=('degradation', 'fixed'),
                        help='full=degradation（默认）；fixed 采集旧完整方法')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    levels = load_levels()
    selected = {name: levels[name] for name in args.levels.split(',')}
    if args.smoke:
        args.limit = 1
        args.workers = 1
        selected = {'none': levels['none'], 'medium': levels['medium']}
        args.output = args.output or '/tmp/e3v2_collect_smoke'
    output = Path(args.output or ROOT/f'results/thesis/E3.1/v2/collect_{args.split}')
    variant = 'full' if args.sigma_source == 'degradation' else 'fixed_weight'
    # full 同时启用模型方差语义修正（代理 C 诊断 2）；fixed_weight 保持旧语义。
    overrides = {'sigma_source': args.sigma_source,
                 'model_variance_mode': ('noise_aware' if args.sigma_source == 'degradation'
                                         else 'legacy')}
    records, designs = [], []
    for design in build_designs(args.design, selected, args.split):
        if args.smoke and design['name'] == 'fog':
            design['phases'] = tuple(item for item in FOG if item[0] in ('spray', 'stop_0'))
        rows, summary = pe.run_sections_matrix(
            ASSETS, args.split, design['levels'], design['lighting'], design['gears'],
            output, args.cache_dir, section_dir=args.section_dir,
            phases=design['phases'], workers=args.workers, limit=args.limit,
            write=False, overrides=overrides, variant=variant)
        records.extend(rows)
        designs.append({'design': design['name'], 'levels': list(design['levels']),
                        'lighting': design['lighting'], 'gears': design['gears'],
                        'phases': [phase for phase, _, _ in design['phases']],
                        'records': summary['records'],
                        'wall_time_s': summary['wall_time_s']})
    records.sort(key=lambda row: (row['scenario'], row['level'], row['lighting'],
                                  row['noise_gear'], row['fog_phase'], row['section']))
    output.mkdir(parents=True, exist_ok=True)
    (output/'rows.jsonl').write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in records) + '\n')
    (output/'summary.json').write_text(json.dumps({
        'experiment': 'E3-v2 断面观测', 'split': args.split, 'designs': designs,
        'sigma_source': args.sigma_source, 'variant': variant,
        'model_variance_mode': overrides['model_variance_mode'],
        'scenarios': len({row['scenario'] for row in records}),
        'records': len(records),
        'by_level_lighting': pe.summarize_records(
            records, keys=('level', 'lighting', 'fog_phase')),
    }, indent=2, ensure_ascii=False))
    print(f'records={len(records)} designs={[d["design"] for d in designs]} → {output}')


if __name__ == '__main__':
    main()
