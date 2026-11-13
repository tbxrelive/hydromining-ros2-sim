"""E2.4 非均质场下的保真度：L0 vs Level Set（复用 phase7_fidelity_benchmark 口径）。

在均质（control, strength_field=None）与非均质（heterogeneous, 同一强度场同时
喂给 L0 与 Level Set）两种条件下各跑 6 个算例，报告 RMS 孔深误差、孔深差与
体积误差。通过判据沿用基准口径：valid_fraction == 1、mean_absolute_depth_error_m
≤ 0.005、relative_volume_error ≤ 0.15。

命令：
    python experiments/ch2_simulation/e2_4_fidelity_heterogeneous.py [--smoke]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src/hydromining_sim/scripts'))

from algorithms.erosion_model import SprayAction  # noqa: E402
from algorithms.local_spray_simulation import (  # noqa: E402
    LocalSpraySimulation, surface_rays)
from algorithms.perception.kinematics import look_at  # noqa: E402
from algorithms.planning.fast_heightfield import FastHeightfieldEnv  # noqa: E402
from algorithms.strength_field import StrengthField  # noqa: E402
from experiments.common import stats  # noqa: E402
from experiments.common.large_env import fidelity_signature  # noqa: E402
from experiments.common.records import RunWriter  # noqa: E402

# 与 test_scripts/phase7_fidelity_benchmark.py 完全一致的 6 算例。
CASES = [(20., [(0., 0., 2.)]), (30., [(0., 0., 2.)]),
         (40., [(0., 0., 2.)]), (30., [(0., 0., 8.)]),
         (30., [(.18, 0., 2.)]),
         (30., [(0., 0., 2.), (.06, -.03, 2.)])]


def build_field(cfg):
    return StrengthField(seed=int(cfg.get('seed', 100)),
                         correlation_length=float(cfg['correlation_length_m']),
                         sigma=float(cfg['sigma']), modes=int(cfg['modes']),
                         inclusions=[tuple(i) for i in cfg.get('inclusions', [])])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'configs/experiments/E2.4.yaml'))
    parser.add_argument('--output', default='')
    parser.add_argument('--smoke', action='store_true', help='2 算例快速冒烟')
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    run_id = 'smoke_%s' % time.strftime('%Y%m%d_%H%M%S') if args.smoke \
        else time.strftime('%Y%m%d_%H%M%S')
    output = Path(args.output) if args.output else ROOT / 'results/thesis/E2.4' / run_id
    output.mkdir(parents=True, exist_ok=True)
    task = yaml.safe_load(
        (ROOT / 'src/hydromining_robot/config/phase7_large_task.yaml').read_text())
    cases = [CASES[1], CASES[3]] if args.smoke else CASES
    field_cfg = config['strength_field']
    conditions = [('control', None), ('heterogeneous', build_field(field_cfg))]

    # 基准口径的坐标与掩码（与 phase7_fidelity_benchmark.py 相同）。
    coordinates = np.arange(-.2475, .25, .005)
    full_coordinates = ((np.arange(round(task['patch_extent_m'] / .005)) + .5)
                        * .005 - task['patch_extent_m'] / 2)
    offset = round((task['patch_extent_m'] - .5) / (.005 * 2))
    started = time.monotonic()
    with RunWriter(output, 'E2.4', {
            'smoke': args.smoke, 'strength_field': field_cfg,
            'cases': [[p, a] for p, a in cases]}) as writer:
        setup_s = {}
        for name, field in conditions:
            condition_started = time.monotonic()
            sim = LocalSpraySimulation(
                str(ROOT / 'src/hydromining_sim/models/coal_wall/meshes/coal_wall.obj'),
                task['source_coal_pose'], task['region_center_world'],
                task['wall_normal_world'], output / name,
                wall_budget_s=180., spacing=task['geometry_spacing_m'],
                patch_extent=task['patch_extent_m'],
                wall_thickness=task['wall_thickness_m'], strength_field=field)
            setup_s[name] = time.monotonic() - condition_started
            scene = sim.model.surface_scene(sim.initial_phi, sim.grid.origin, sim.grid.spacing)
            initial = surface_rays(scene, coordinates, coordinates)
            initial_full = surface_rays(scene, full_coordinates, full_coordinates)
            frame = sim.frame_
            cameras = [look_at(np.asarray(task['viewpoints'][v]['camera_position_world']),
                               frame.origin)
                       for v in ('front_0p8', 'left_0p8', 'right_0p8')]
            K = np.array([[171.7, 0, 160], [0, 171.7, 120], [0, 0, 1]])
            fast = FastHeightfieldEnv(
                initial_full, frame, cameras, K, (240, 320),
                pressure=task['pressure_mpa'], standoff=task['standoff_m'],
                scenario_names=['empty'], scenarios={'empty': {'shots': []}},
                patch_extent=task['patch_extent_m'], diameter=task['diameter'],
                required_depth=task['required_depth'],
                required_fraction=task['required_fraction'],
                wall_thickness=task['wall_thickness_m'], strength_field=field)
            inside = np.linalg.norm(frame.grid(.5, .005)[..., :2], axis=-1) \
                <= task['diameter'] / 2
            for pressure, actions in cases:
                sim.reset()
                fast.heights_ = initial_full.copy()
                fast.pressure_ = pressure
                fast_s = reference_s = 0.
                for u, v, duration in actions:
                    tick = time.monotonic()
                    fast._spray(u, v, duration)
                    fast_s += time.monotonic() - tick
                    tick = time.monotonic()
                    phi, _ = sim.simulate(SprayAction(
                        np.array([u, v, task['standoff_m']]),
                        np.array([0., 0., -1.]), pressure, duration))
                    sim.commit(phi)
                    reference_s += time.monotonic() - tick
                reference = surface_rays(
                    sim.model.surface_scene(sim.grid.phi, sim.grid.origin, sim.grid.spacing),
                    coordinates, coordinates)
                fast_delta = (initial_full - fast.heights_)[offset:offset + 100,
                                                              offset:offset + 100]
                ref_delta = initial - reference
                valid = inside & np.isfinite(ref_delta) & np.isfinite(fast_delta)
                ref_volume = float(np.maximum(ref_delta[valid], 0).sum() * .005 ** 2)
                fast_volume = float(np.maximum(fast_delta[valid], 0).sum() * .005 ** 2)
                # 孔深差：孔深（最大退缩量）之差与逐点 RMS。
                reference_depth = float(np.max(ref_delta[valid]))
                fast_depth = float(np.max(fast_delta[valid]))
                row = {
                    'kind': 'fidelity_case', 'condition': name,
                    'pressure_mpa': pressure, 'actions': actions,
                    'valid_fraction': float(valid.sum() / inside.sum()),
                    'mean_absolute_depth_error_m': float(
                        np.mean(np.abs(ref_delta[valid] - fast_delta[valid]))),
                    'rms_depth_error_m': stats.rmse(ref_delta[valid] - fast_delta[valid]),
                    'reference_max_depth_m': reference_depth,
                    'fast_max_depth_m': fast_depth,
                    'max_depth_difference_m': fast_depth - reference_depth,
                    'reference_volume_m3': ref_volume, 'fast_volume_m3': fast_volume,
                    'relative_volume_error': abs(ref_volume - fast_volume) / ref_volume,
                    'fast_s': fast_s, 'reference_s': reference_s}
                row['passed'] = bool(row['valid_fraction'] == 1.
                                     and row['mean_absolute_depth_error_m'] <= .005
                                     and row['relative_volume_error'] <= .15)
                writer.write_episode(row)
                print(json.dumps(row), flush=True)

        by_condition = {}
        for name, _ in conditions:
            rows = [r for r in writer.episodes if r['condition'] == name]
            by_condition[name] = {
                'passed': all(r['passed'] for r in rows), 'cases': len(rows),
                'rms_depth_error_m_max': max(r['rms_depth_error_m'] for r in rows),
                'max_depth_difference_m_max': max(
                    abs(r['max_depth_difference_m']) for r in rows)}
        summary = writer.finish(
            ['mean_absolute_depth_error_m', 'rms_depth_error_m',
             'relative_volume_error', 'max_depth_difference_m'],
            extra={'passed': all(v['passed'] for v in by_condition.values()),
                   'by_condition': by_condition, 'setup_s': setup_s,
                   'grid_spacing_m': float(sim.grid.spacing),
                   'grid_shape': list(sim.grid.resolution),
                   'signature': fidelity_signature(),
                   'training_performed': False,
                   'wall_time_s': time.monotonic() - started})
    print(json.dumps({'output': str(output), 'passed': summary['passed'],
                      'by_condition': by_condition}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
