"""E5.pre 规则退化关卡：均质 vs 非均质煤体下规则策略表现（L0）。

判据（论文总体计划阶段 5）：成功率降 ≥ 15 个百分点，或耗水/喷射时长增 ≥ 20%，
则 gate_pass=True（规则退化显著，转 E5 强化学习）。跑 test 划分 ≥ 30 工况，
每工况双条件配对；非均质场按墙面取 STRENGTH_SEEDS，可复现。

命令：
    python experiments/ch5_spray/e5_pre_rule_degradation.py [--smoke] [--workers N]
"""
import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src/hydromining_sim/scripts'))

from algorithms.jet_effects import jet_hydraulics  # noqa: E402
from algorithms.strength_field import StrengthField  # noqa: E402
from experiments.common import scenarios as scenario_lib, splits, stats  # noqa: E402
from experiments.common.large_env import make_fast_env  # noqa: E402
from experiments.common.records import RunWriter  # noqa: E402


def build_field(cfg, seed):
    return StrengthField(seed=int(seed),
                         correlation_length=float(cfg['correlation_length_m']),
                         sigma=float(cfg['sigma']), modes=int(cfg['modes']),
                         inclusions=[tuple(i) for i in cfg.get('inclusions', [])])


def run_episode(env, name, family, mesh_index, reset_seed, condition, field_seed):
    """跑一个规则回合；耗水/时长含贯穿那一发（env 计数器不含）。"""
    env.reset(seed=reset_seed, options={'scenario': name, 'mesh_index': mesh_index})
    if env.initially_achieved_:
        _, _, _, _, info = env.step(env.rule_action())
        return {'split': 'test', 'scenario': name, 'family': family,
                'condition': condition, 'field_seed': field_seed,
                'initially_achieved': True, 'success': True,
                'verdict': 'initially_achieved', 'through_cut': False,
                'sprays': 0, 'steps': 0, 'duration_s': 0., 'water_m3': 0.,
                'removed_volume_m3': 0., 'truth_fraction': float(info['truth_fraction'])}
    through_cut_duration = 0.
    while True:
        action = env.rule_action()
        # 贯穿回退分支不累计时长/耗水，此处自行补上那一发的开销。
        duration = float(5. + 3. * np.clip(float(action[2]), -1., 1.))
        _, _, terminated, truncated, info = env.step(action)
        if info['verdict'] == 'through_cut':
            through_cut_duration = duration
        if terminated or truncated:
            break
    retreat = env._map_heights(env.initial_ - env.heights_)
    water = (env.total_water_m3_
             + jet_hydraulics(env.pressure_)['flow_m3_s'] * through_cut_duration)
    return {'split': 'test', 'scenario': name, 'family': family,
            'condition': condition, 'field_seed': field_seed,
            'initially_achieved': False,
            'success': bool(info['verdict'] == 'achieved'),
            'verdict': info['verdict'],
            'through_cut': bool(info['verdict'] == 'through_cut'),
            'sprays': int(env.sprays_used_), 'steps': int(env.steps_used_),
            'duration_s': float(env.total_spray_duration_ + through_cut_duration),
            'water_m3': float(water),
            'removed_volume_m3': float(np.sum(np.maximum(retreat, 0) * env.area_)),
            'truth_fraction': float(info['truth_fraction'])}


def _run_chunk(payload):
    """进程池入口：建一次 L0 环境，双条件跑分到的工况。"""
    (plan, assets, seed, wall_seeds, table, field_cfg) = payload
    env = make_fast_env(assets, seed, 'test', wall_seeds=wall_seeds, scenarios=table)
    records = []
    try:
        for index, name, family, mesh_index, field_seed in plan:
            for condition in ('homogeneous', 'heterogeneous'):
                env.strength_field_ = (None if condition == 'homogeneous'
                                       else build_field(field_cfg, field_seed))
                records.append(run_episode(env, name, family, mesh_index,
                                           seed + index, condition, field_seed))
    finally:
        env.close()
    return records


def gate_summary(records, gate_cfg):
    """配对聚合与关卡判据。"""
    conditions = {}
    for name in ('homogeneous', 'heterogeneous'):
        rows = [r for r in records if r['condition'] == name]
        successes = sum(r['success'] for r in rows)
        conditions[name] = {
            'episodes': len(rows),
            'success_rate': float(np.mean([r['success'] for r in rows])),
            'success_wilson_ci': stats.wilson_ci(successes, len(rows)),
            'through_cut_rate': float(np.mean([r['through_cut'] for r in rows])),
            'water_m3_mean': float(np.mean([r['water_m3'] for r in rows])),
            'duration_s_mean': float(np.mean([r['duration_s'] for r in rows])),
            'sprays_mean': float(np.mean([r['sprays'] for r in rows]))}
    homo, hetero = conditions['homogeneous'], conditions['heterogeneous']
    success_drop = homo['success_rate'] - hetero['success_rate']
    water_increase = (hetero['water_m3_mean'] / homo['water_m3_mean'] - 1.
                      if homo['water_m3_mean'] > 0 else float('inf'))
    duration_increase = (hetero['duration_s_mean'] / homo['duration_s_mean'] - 1.
                         if homo['duration_s_mean'] > 0 else float('inf'))
    success_gate = success_drop >= float(gate_cfg['success_drop'])
    resource_gate = (water_increase >= float(gate_cfg['relative_increase'])
                     or duration_increase >= float(gate_cfg['relative_increase']))
    # 配对检验：成功与否用 McNemar，耗水/时长用 Wilcoxon。
    by_scenario = {r['scenario']: r for r in records if r['condition'] == 'homogeneous'}
    pairs = [(by_scenario[r['scenario']], r) for r in records
             if r['condition'] == 'heterogeneous' and r['scenario'] in by_scenario]
    tests = {
        'mcnemar_success': stats.mcnemar_test([a['success'] for a, _ in pairs],
                                              [b['success'] for _, b in pairs]),
        'wilcoxon_water': stats.paired_wilcoxon([a['water_m3'] for a, _ in pairs],
                                                [b['water_m3'] for _, b in pairs]),
        'wilcoxon_duration': stats.paired_wilcoxon([a['duration_s'] for a, _ in pairs],
                                                   [b['duration_s'] for _, b in pairs])}
    return {'conditions': conditions,
            'success_drop_pp': success_drop,
            'water_increase_pct': water_increase,
            'duration_increase_pct': duration_increase,
            'criteria': gate_cfg,
            'gate_pass': bool(success_gate or resource_gate),
            'tests': tests}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/experiments/E5.pre.yaml'))
    parser.add_argument('--output', default='')
    parser.add_argument('--smoke', action='store_true', help='2 工况 x 2 条件快速冒烟')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    smoke = args.smoke
    episodes = 2 if smoke else int(config.get('episodes', 30))
    run_id = 'smoke_%s' % time.strftime('%Y%m%d_%H%M%S') if smoke \
        else time.strftime('%Y%m%d_%H%M%S')
    output = Path(args.output) if args.output else ROOT / 'results/thesis/E5.pre' / run_id
    field_cfg = config['strength_field']
    seed = int(config.get('seed', 10000))
    wall_seeds = splits.seeds('test')
    library = splits.scenarios('test')[:episodes]
    table = {s.name: {'shots': scenario_lib.as_shots(s)} for s in splits.scenarios('test')}
    plan = [(index, s.name, s.family, index % len(wall_seeds),
             scenario_lib.STRENGTH_SEEDS[index % len(wall_seeds)])
            for index, s in enumerate(library)]

    started = time.monotonic()
    with RunWriter(output, 'E5.pre', {
            'smoke': smoke, 'workers': args.workers, 'episodes': episodes,
            'seed': seed, 'strength_field': field_cfg,
            'gate': config['gate']}) as writer:
        payload = (plan, str(ROOT / config['assets']), seed, wall_seeds,
                   table, field_cfg)
        if args.workers > 1 and len(plan) > 1:
            chunks = [plan[i::args.workers] for i in range(args.workers)]
            context = multiprocessing.get_context('fork')
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
                records = []
                for part in pool.map(_run_chunk,
                                     [(c, *payload[1:]) for c in chunks if c]):
                    records.extend(part)
        else:
            records = _run_chunk(payload)
        records.sort(key=lambda r: (r['scenario'], r['condition']))
        for record in records:
            writer.write_episode(record)
        gate = gate_summary(records, config['gate'])
        summary = writer.finish(
            ['water_m3', 'duration_s', 'removed_volume_m3', 'truth_fraction'],
            extra={'gate': gate, 'wall_time_s': time.monotonic() - started})
    print(json.dumps({'output': str(output), 'gate_pass': gate['gate_pass'],
                      'success_drop_pp': gate['success_drop_pp'],
                      'water_increase_pct': gate['water_increase_pct'],
                      'duration_increase_pct': gate['duration_increase_pct']},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
