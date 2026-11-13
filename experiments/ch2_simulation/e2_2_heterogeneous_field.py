"""E2.2 非均质强度场：默认关闭逐位一致、可复现性、场统计与单发孔深分布。

完成标准（论文总体计划阶段 5，E2.2）：
1. A 均质一致：strength_field=None（或 sigma=0）与 sim-v2 规则基线（E2.5 test
   划分 episodes.jsonl）逐回合逐字段一致，且 sigma=0 的场与 None 的最终高度场
   逐位相等；
2. B 可复现：同种子同动作 φ 逐位相等、异种子与无场均不同；回合级高度场同理
   （记录 sha256 供跨运行比对）；
3. C 场统计：均值、标准差、变异系数、极值与相关长度（配置值 + 自相关估计）；
4. D 单发孔深分布：平坦靶上多点单发，均质 vs 各场种子的孔深分布。

命令：
    python experiments/ch2_simulation/e2_2_heterogeneous_field.py [--smoke] [--workers N]
"""
import argparse
import hashlib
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

from algorithms import heightfield_erosion  # noqa: E402
from algorithms.erosion_model import ErosionKernel, SprayAction  # noqa: E402
from algorithms.perception.wall_frame import WallFrame  # noqa: E402
from algorithms.spray_simulation import SpraySimulation  # noqa: E402
from algorithms.strength_field import StrengthField  # noqa: E402
from experiments.common import regression, scenarios as scenario_lib, splits, stats  # noqa: E402
from experiments.common.crater import flat_plate, measure  # noqa: E402
from experiments.common.large_env import make_fast_env  # noqa: E402
from experiments.common.records import RunWriter  # noqa: E402

# E2.5 规则基线（sim-v2）回合记录的字段集；A 检查按此投影逐字段比对。
BASELINE_FIELDS = ('split', 'scenario', 'family', 'initially_achieved', 'success',
                   'verdict', 'sprays', 'steps', 'duration_s', 'removed_volume_m3',
                   'truth_fraction')


def build_field(cfg, seed, sigma=None):
    """按配置构造强度场；sigma 覆盖用于 sigma=0 对照。"""
    return StrengthField(seed=int(seed),
                         correlation_length=float(cfg['correlation_length_m']),
                         sigma=float(cfg['sigma'] if sigma is None else sigma),
                         modes=int(cfg['modes']),
                         inclusions=[tuple(item) for item in cfg.get('inclusions', [])])


def heights_hash(heights):
    """高度场的 sha256（float64 字节），供跨进程/跨运行比对。"""
    return hashlib.sha256(
        np.ascontiguousarray(heights, dtype=np.float64).tobytes()).hexdigest()


def run_episode(env, name, family, mesh_index, reset_seed):
    """跑一个规则回合；与 E2.5 run_rule 的记录口径完全一致。"""
    env.reset(seed=reset_seed, options={'scenario': name, 'mesh_index': mesh_index})
    if env.initially_achieved_:
        # reset 的 info 不含 truth_fraction；用不喷射的 step 取得（E2.5 的口径）。
        _, _, _, _, info = env.step(env.rule_action())
        return {'split': 'test', 'scenario': name, 'family': family,
                'initially_achieved': True, 'success': True,
                'verdict': 'initially_achieved', 'sprays': 0, 'steps': 0,
                'duration_s': 0., 'removed_volume_m3': 0.,
                'truth_fraction': float(info['truth_fraction'])}
    while True:
        _, _, terminated, truncated, info = env.step(env.rule_action())
        if terminated or truncated:
            break
    retreat = env._map_heights(env.initial_ - env.heights_)
    return {'split': 'test', 'scenario': name, 'family': family,
            'initially_achieved': False, 'success': bool(info['verdict'] == 'achieved'),
            'verdict': info['verdict'], 'sprays': int(env.sprays_used_),
            'steps': int(env.steps_used_), 'duration_s': float(env.total_spray_duration_),
            'removed_volume_m3': float(np.sum(np.maximum(retreat, 0) * env.area_)),
            'truth_fraction': float(info['truth_fraction'])}


def _run_chunk(payload):
    """进程池入口：建一次 L0 环境，跑分到的工况（均质 + 检查项）。"""
    (plan, assets, seed, wall_seeds, table, field_cfg, sigma0_eps, repro_eps) = payload
    env = make_fast_env(assets, seed, 'test', wall_seeds=wall_seeds, scenarios=table)
    results = []
    try:
        for item in plan:
            index, name, family, mesh_index, field_seed = item
            env.strength_field_ = None
            record = run_episode(env, name, family, mesh_index, seed + index)
            entry = {'index': index, 'record': record,
                     'homo_hash': heights_hash(env.heights_)}
            if index < sigma0_eps:
                # sigma=0 的场与 None 必须逐位一致（乘子恰为 1.0）。
                env.strength_field_ = build_field(field_cfg, field_seed, sigma=0.)
                run_episode(env, name, family, mesh_index, seed + index)
                entry['sigma0_bitwise_equal'] = bool(
                    entry['homo_hash'] == heights_hash(env.heights_))
            if index < repro_eps:
                env.strength_field_ = build_field(field_cfg, field_seed)
                run_episode(env, name, family, mesh_index, seed + index)
                first = env.heights_.copy()
                run_episode(env, name, family, mesh_index, seed + index)
                second = env.heights_.copy()
                env.strength_field_ = build_field(field_cfg, field_seed + 1)
                run_episode(env, name, family, mesh_index, seed + index)
                third = env.heights_.copy()
                entry['repro_same_seed_bitwise'] = bool(np.array_equal(first, second))
                entry['repro_diff_seed_differ'] = bool(not np.array_equal(first, third))
                entry['hetero_hash'] = heights_hash(first)
                entry['hetero_other_seed_hash'] = heights_hash(third)
            results.append(entry)
    finally:
        env.close()
    return results


def phi_reproducibility_check(field_cfg):
    """φ 级可复现：小立方体上同种子逐位相等、异种子与无场不同。"""
    import tempfile

    import trimesh
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'box.obj'
        trimesh.creation.box(extents=[1, 1, 0.4]).export(path)
        kernel = ErosionKernel(lambda p, s: .015, lambda p, s: .18)
        action = SprayAction(np.array([0., 0., 1.]), np.array([0., 0., -1.]), 10., 4.)

        def simulate(field):
            sim = SpraySimulation(str(path), (40, 40, 24), dt=.2, kernel=kernel,
                                  strength_field=field)
            return sim.simulate(action)[0]
        base = simulate(None)
        first = simulate(build_field(field_cfg, 100))
        second = simulate(build_field(field_cfg, 100))
        other = simulate(build_field(field_cfg, 101))
        return {'same_seed_bitwise_equal': bool(np.array_equal(first, second)),
                'diff_seed_differ': bool(not np.array_equal(first, other)),
                'field_vs_none_differ': bool(not np.array_equal(first, base))}


def field_statistics(field_cfg, task):
    """逐墙面统计强度场：均值/标准差/CV/极值与相关长度（配置 + 估计）。"""
    frame = WallFrame.from_normal(task['region_center_world'], task['wall_normal_world'])
    grid = frame.grid(.5, .01)[..., :2]
    wall_seeds = splits.seeds('test')
    rows = []
    for position, wall in enumerate(wall_seeds):
        field = build_field(field_cfg, scenario_lib.STRENGTH_SEEDS[position])
        values = np.asarray(field(grid), float)
        acf = values - values.mean()
        n = acf.shape[1]
        energy = float((acf * acf).sum())
        corr = float(n * .01)
        if energy > 0:
            below = None
            for lag in range(n):
                r = float((acf[:, :n - lag] * acf[:, lag:]).sum() / energy)
                if r < np.exp(-1.):
                    below = lag
                    break
            if below is not None:
                corr = float(below * .01)
        rows.append({'kind': 'field_stat', 'wall_seed': int(wall),
                     'field_seed': int(scenario_lib.STRENGTH_SEEDS[position]),
                     'mean': float(values.mean()), 'std': float(values.std()),
                     'cv': float(values.std() / values.mean()),
                     'min': float(values.min()), 'max': float(values.max()),
                     'corr_length_configured_m': float(field_cfg['correlation_length_m']),
                     'corr_length_estimated_m': corr})
    return rows


def single_shot_distribution(field_cfg, task, kernel, shots, field_seeds):
    """平坦靶上撒点单发：均质与各场种子的孔深分布。"""
    extent, spacing = task['patch_extent_m'], task['geometry_spacing_m']
    heights, grid, _ = flat_plate(extent, spacing)
    duration = 4.
    pressure, standoff = 30., .5
    rng = np.random.default_rng(20261104)
    points = []
    while len(points) < shots:
        u, v = rng.uniform(-.18, .18, 2)
        if u * u + v * v <= .18 ** 2:
            points.append((float(u), float(v)))
    rows = []
    conditions = [('homogeneous', None)] + [
        ('field_seed_%d' % seed, build_field(field_cfg, seed)) for seed in field_seeds]
    for name, field in conditions:
        for u, v in points:
            result = heights.copy()
            heightfield_erosion.spray_heightfield(
                result, grid, u, v, duration, pressure, standoff,
                kernel, spacing, extent, strength_field=field)
            metrics = measure(heights, result, spacing, center=(u, v))
            rows.append({'kind': 'single_shot', 'condition': name,
                         'u': u, 'v': v,
                         'depth_center_m': float(metrics['depth_center_m'])})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/experiments/E2.2.yaml'))
    parser.add_argument('--output', default='')
    parser.add_argument('--smoke', action='store_true', help='2 工况快速冒烟')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    smoke = args.smoke
    episodes = 2 if smoke else 30
    sigma0_eps = min(int(config.get('sigma0_check_episodes', 2)), episodes)
    repro_eps = min(int(config.get('repro_check_episodes', 1)), episodes)
    run_id = 'smoke_%s' % time.strftime('%Y%m%d_%H%M%S') if smoke \
        else time.strftime('%Y%m%d_%H%M%S')
    output = Path(args.output) if args.output else ROOT / 'results/thesis/E2.2' / run_id
    field_cfg = config['strength_field']
    from experiments.common.task import load_task
    spec = load_task()
    task = spec.as_dict()
    kernel = spec.erosion_kernel()
    wall_seeds = splits.seeds('test')
    library = splits.scenarios('test')
    table = {s.name: {'shots': scenario_lib.as_shots(s)} for s in library}

    baseline_rows = [r for r in regression.load(ROOT / config['baseline_episodes'])
                     if r['split'] == 'test']
    plan = []
    for index, row in enumerate(baseline_rows[:episodes]):
        mesh_index = index % len(wall_seeds)
        plan.append((index, row['scenario'], row['family'], mesh_index,
                     scenario_lib.STRENGTH_SEEDS[mesh_index]))

    started = time.monotonic()
    with RunWriter(output, 'E2.2', {
            'smoke': smoke, 'workers': args.workers, 'episodes': episodes,
            'seed': config.get('seed', 10000), 'strength_field': field_cfg,
            'single_shot': config.get('single_shot', {})}) as writer:
        # ---- A/B：规则回合（含 sigma0 与可复现检查）----
        payload = (plan, str(ROOT / config['assets']), int(config.get('seed', 10000)),
                   wall_seeds, table, field_cfg, sigma0_eps, repro_eps)
        entries = []
        if args.workers > 1 and len(plan) > 1:
            chunks = [plan[i::args.workers] for i in range(args.workers)]
            context = multiprocessing.get_context('fork')
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
                for part in pool.map(_run_chunk,
                                     [(c, *payload[1:]) for c in chunks if c]):
                    entries.extend(part)
        else:
            entries = _run_chunk(payload)
        entries.sort(key=lambda e: e['index'])
        for entry in entries:
            record = entry['record']
            writer.write_episode({'kind': 'homogeneous_episode',
                                  'condition': 'homogeneous',
                                  'height_hash': entry['homo_hash'], **record})
            if 'sigma0_bitwise_equal' in entry:
                writer.write_episode({
                    'kind': 'sigma0_check', 'scenario': record['scenario'],
                    'sigma0_bitwise_equal': entry['sigma0_bitwise_equal']})
            if 'repro_same_seed_bitwise' in entry:
                writer.write_episode({
                    'kind': 'repro_check', 'scenario': record['scenario'],
                    'same_seed_bitwise_equal': entry['repro_same_seed_bitwise'],
                    'diff_seed_differ': entry['repro_diff_seed_differ'],
                    'hetero_hash': entry['hetero_hash'],
                    'hetero_other_seed_hash': entry['hetero_other_seed_hash']})

        # ---- A：与 E2.5 基线逐回合逐字段比对 ----
        candidate = [{k: e['record'][k] for k in BASELINE_FIELDS} for e in entries]
        differences, count = regression.compare(baseline_rows[:episodes], candidate)

        # ---- B：φ 级可复现 ----
        phi_row = phi_reproducibility_check(field_cfg)
        writer.write_episode({'kind': 'phi_repro', **phi_row})

        # ---- C：场统计 ----
        stat_rows = field_statistics(field_cfg, task)
        for row in stat_rows:
            writer.write_episode(row)

        # ---- D：单发孔深分布 ----
        single_cfg = config.get('single_shot', {})
        shots = 4 if smoke else int(single_cfg.get('shots', 20))
        seeds = scenario_lib.STRENGTH_SEEDS[:2 if smoke else 6]
        shot_rows = single_shot_distribution(field_cfg, task, kernel, shots, seeds)
        for row in shot_rows:
            writer.write_episode(row)

        distribution = {}
        for name in sorted({r['condition'] for r in shot_rows}):
            values = [r['depth_center_m'] for r in shot_rows if r['condition'] == name]
            distribution[name] = {
                **stats.summarize([{'v': v} for v in values], ['v']),
                'p95_m': stats.percentile(values), 'min_m': float(np.min(values)),
                'max_m': float(np.max(values))}

        summary = writer.finish(
            ['duration_s', 'removed_volume_m3', 'truth_fraction', 'depth_center_m'],
            extra={
                'checks': {
                    'a_baseline_match': not differences,
                    'a_baseline_differences': len(differences),
                    'a_baseline_episodes': count,
                    'sigma0_bitwise_equal': all(e.get('sigma0_bitwise_equal', True)
                                                for e in entries),
                    'phi_same_seed_bitwise': phi_row['same_seed_bitwise_equal'],
                    'phi_diff_seed_differ': phi_row['diff_seed_differ'],
                    'phi_field_vs_none_differ': phi_row['field_vs_none_differ'],
                    'episode_reproducible': all(
                        e.get('repro_same_seed_bitwise', True) for e in entries),
                    'episode_diff_seed_differ': all(
                        e.get('repro_diff_seed_differ', True) for e in entries)},
                'field_stats': stat_rows,
                'single_shot_depth_distribution': distribution,
                'baseline_differences_preview': [str(d) for d in differences[:10]],
                'wall_time_s': time.monotonic() - started})
    print(json.dumps({'output': str(output),
                      'checks': summary['checks']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
