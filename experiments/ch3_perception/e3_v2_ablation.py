"""E3.2-v2 消融与基线（P4）：同一批渲染快照喂多个变体。

变体（v2.1）：full（sigma_source=degradation + model_variance_mode=noise_aware，
退化感知 σ 与模型方差语义修正）/ fixed_weight（sigma_source=fixed，旧完整方法，
逐位等于旧管线）/ camera_only / lidar_only / no_filter / single_frame / no_sigma
（修正后的单变量"去 σ"）。除 fixed_weight 外都基于新的 full；逐格判决变体
（cellwise）由离线分析脚本在 cells/*.npz 上补，不在采集层伪造。

条件（代表性组合，不全交叉）：
    medium|normal|1|static、medium|normal|1|spray、
    medium|dim|1|static、medium|dim|1|spray、
    high|normal|1|static、high|dim|1|static

命令：
    # 冒烟（≤ 2 个工况，输出 /tmp）
    python experiments/ch3_perception/e3_v2_ablation.py --smoke
    # 正式（长跑，由用户启动）
    python experiments/ch3_perception/e3_v2_ablation.py --workers 10 \
        --output results/thesis/E3.2/v2.1/collect
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.sensor_model import WaterMist  # noqa: E402
from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common.interference import load_levels  # noqa: E402
from experiments.common.stats import (  # noqa: E402
    clustered_rate, confirmation_rate, mcnemar_test)

ASSETS = ROOT/'results/thesis/E2.5/assets'
CACHE_DIR = ROOT/'results/thesis/E3.cache'
VARIANTS = {
    # 完整方法：退化感知 σ（σ_基础 × g(可观测特征)，5.D）+ 模型方差语义修正
    # （noise_aware：不把测量噪声当模型不确定性，代理 C 诊断 2，消除 F8 反转伪象）。
    'full': {'sigma_source': 'degradation', 'model_variance_mode': 'noise_aware'},
    # 旧完整方法（固定权重融合 + legacy 模型方差），消融基线
    # （D1：旧 v2 数据即此基线，不浪费）。
    'fixed_weight': {},
    'camera_only': {'sigma_source': 'degradation', 'model_variance_mode': 'noise_aware',
                    'sensors': 'camera'},
    'lidar_only': {'sigma_source': 'degradation', 'model_variance_mode': 'noise_aware',
                   'sensors': 'lidar'},
    'no_filter': {'sigma_source': 'degradation', 'model_variance_mode': 'noise_aware',
                  'filter_mode': 'none'},
    'single_frame': {'sigma_source': 'degradation', 'model_variance_mode': 'noise_aware',
                     'filter_mode': 'single_frame'},
    'no_sigma': {'sigma_source': 'degradation', 'model_variance_mode': 'noise_aware',
                 'assessment_mode': 'fixed'},
}
CONDITIONS = (('medium', 'normal', 'static'), ('medium', 'normal', 'spray'),
              ('medium', 'dim', 'static'), ('medium', 'dim', 'spray'),
              ('high', 'normal', 'static'), ('high', 'dim', 'static'))
_WORK = {}


def _bootstrap(assets, split, cache_dir, output, section_dir=None):
    _WORK.clear()
    _WORK.update({'assets': assets, 'split': split, 'cache_dir': Path(cache_dir),
                  'section_dir': Path(section_dir) if section_dir else Path(cache_dir),
                  'cells_dir': Path(output)/'cells', 'envs': {},
                  'levels': load_levels(),
                  'scenarios': {s.name: s for s in pe.split_scenarios(split)},
                  'walls': tuple(pe.split_seeds(split))})
    Path(output, 'cells').mkdir(parents=True, exist_ok=True)
    return [s.name for s in pe.split_scenarios(split)]


def _env(wall):
    envs = _WORK['envs']
    env = envs.get(wall)
    if env is None:
        if len(envs) >= 2:
            envs.pop(next(iter(envs)))
        env = pe.make_reference_env(_WORK['assets'], 0, 'L2', wall_seed=wall,
                                    scenarios=pe.scenario_dict(
                                        list(_WORK['scenarios'].values())),
                                    local_patch_extent=pe.LOCAL_PATCH_EXTENT)
        pe.install_observation_meta(env)
        envs[wall] = env
    return env


def _scenario(name):
    state = _WORK
    scenario = state['scenarios'][name]
    index = pe.scenario_index(name)
    wall = state['walls'][index % len(state['walls'])]
    env = _env(wall)
    env.perception_ = pe._config_for(env, {})
    env.noise_scale_ = 0.
    env.visibility_ = np.inf
    pe.reset_scenario(env, pe.episode_seed(state['split'], name, 0), name)
    shape = env.world_.simulation_.grid.phi.shape
    sections, missing = pe.load_scenario_sections(
        state['cache_dir'], state['split'], name, shape, state['section_dir'])
    if not sections:
        return name, []
    mist = WaterMist(impact=env.frame_.origin, normal=env.normal_,
                     jet_dir=-env.normal_, seed=20261103)
    records = []
    for level_name, lighting, phase in CONDITIONS:
        level = state['levels'][level_name]
        t_on = None if phase != 'spray' else 10.
        amplitude = 0. if t_on is None else mist.amplitude(t_on)
        env.noise_scale_ = level.noise_scale
        env.visibility_ = level.visibility_m
        meta = {'level': level_name, 'noise_gear': 1.0, 'fog_phase': phase,
                'wall': wall, 'seed': pe.episode_seed(state['split'], name, 0)}
        records.extend(pe.run_variants_condition(
            env, scenario, sections, VARIANTS, meta, state['cells_dir'],
            lighting=lighting, mist=None if t_on is None else mist,
            mist_amplitude=amplitude, mist_t_on=0. if t_on is None else t_on))
    return name, records


def summarize(records):
    groups = {}
    for row in records:
        key = f"{row['level']}|{row['lighting']}|{row['fog_phase']}|{row['variant']}"
        groups.setdefault(key, []).append(row)
    report = {}
    for key, rows in sorted(groups.items()):
        events = [bool(r['verdict'] == 'achieved' and r['truth'] == 'not_achieved')
                  for r in rows]
        clusters = [r['scenario'] for r in rows]
        achieved_truth = [r['truth'] == 'achieved' for r in rows]
        confirmed = sum(1 for r in rows if r['verdict'] == 'achieved'
                        and r['truth'] == 'achieved')
        report[key] = {
            'rows': len(rows),
            'false_achieve': clustered_rate(events, clusters),
            'confirmation_rate': confirmed/max(sum(achieved_truth), 1),
            'valid_fraction_mean': float(np.mean([r['valid_fraction'] for r in rows])),
            'rmse_m_mean': float(np.mean([r['rmse_m'] for r in rows
                                          if r['rmse_m'] is not None] or [np.nan])),
        }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='test')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--cache-dir', default=str(CACHE_DIR))
    parser.add_argument('--section-dir', default=None,
                        help='新断面缓存目录（如 sections_v2.1）；默认同 --cache-dir')
    parser.add_argument('--output', default=None)
    parser.add_argument('--smoke', action='store_true',
                        help='冒烟：1 个工况、1 进程、输出 /tmp')
    args = parser.parse_args()
    if args.smoke:
        args.limit = 1
        args.workers = 1
    output = Path(args.output or (
        '/tmp/e3v2_ablation_smoke' if args.smoke
        else ROOT/'results/thesis/E3.2/v2.1/collect'))
    init_args = (str(ASSETS), args.split, args.cache_dir, str(output), args.section_dir)
    names = [s.name for s in pe.split_scenarios(args.split)]
    if args.limit is not None:
        names = names[:args.limit]
    started = time.monotonic()
    records = []
    if args.workers > 1:
        import multiprocessing as mp
        context = mp.get_context('fork')
        with context.Pool(args.workers, initializer=_bootstrap,
                          initargs=init_args) as pool:
            for index, (name, rows) in enumerate(
                    pool.imap_unordered(_scenario, names), 1):
                records.extend(rows)
                print(f'[{name}] 完成（{index}/{len(names)}），'
                      f'累计 {time.monotonic()-started:.0f} s', flush=True)
    else:
        serial = _bootstrap(*init_args)
        if args.limit is not None:
            serial = serial[:args.limit]
        for index, name in enumerate(serial, 1):
            name, rows = _scenario(name)
            records.extend(rows)
            print(f'[{name}] 完成（{index}/{len(serial)}），'
                  f'累计 {time.monotonic()-started:.0f} s', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output/'rows.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in records) + '\n')
    summary = {'experiment': 'E3.2-v2', 'split': args.split, 'smoke': args.smoke,
               'variants': VARIANTS, 'conditions': CONDITIONS,
               'records': len(records), 'groups': summarize(records),
               'wall_time_s': time.monotonic()-started}
    (output/'summary.json').write_text(json.dumps(summary, indent=2,
                                                  ensure_ascii=False))
    print(f'records={len(records)} → {output}')


if __name__ == '__main__':
    main()
