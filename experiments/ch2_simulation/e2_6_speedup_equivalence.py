"""E2.6 Level Set 提速的新旧等价对比（E3-v2 3.4 节验收）。

对比"旧路径"（全网格 + 全量 skfmm）与"新路径"（活动子块 + 窄带重初始化）：
- 平板 6 个工况（E2.1a 对比集子集）：孔深、体积相对差（判据 ≤1%）；
- 煤壁单发：真值高度图逐格 RMS（判据 <0.5 mm）与单发耗时（目标 ≤10 s）。

输出 results/thesis/E2.6_speedup/equivalence.json。

命令：
    python experiments/ch2_simulation/e2_6_speedup_equivalence.py
"""
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.erosion_model import DefaultErosionKernel, SprayAction  # noqa: E402
from algorithms.local_spray_simulation import (  # noqa: E402
    LocalSpraySimulation, surface_mesh, surface_rays)
from algorithms.spray_simulation import SpraySimulation  # noqa: E402
from algorithms.task_spec import TaskSpec  # noqa: E402

OUTPUT = ROOT/'results/thesis/E2.6_speedup/equivalence.json'
WALL = ROOT/'results/thesis/E2.5/assets/coal_20.obj'


def plate_mesh():
    u = np.linspace(-.36, .36, 145)
    mesh = surface_mesh(u, u, np.zeros((145, 145)), .4)
    path = Path(tempfile.mkdtemp())/'plate.obj'
    mesh.export(str(path))
    return str(path)


def run_plate(path, action, *, new):
    sim = SpraySimulation(path, resolution=(80, 80, 80), dt=.2,
                          wall_budget_s=300., reinitialize_interval_s=.5,
                          sub_block=new,
                          reinitialize_narrow=.06 if new else None)
    started = time.monotonic()
    _, stats = sim.simulate(action)
    return time.monotonic()-started, stats


def compare_plate():
    path = plate_mesh()
    cases = ((30., .5, 4.), (20., .5, 4.), (40., .5, 4.),
             (30., .3, 4.), (30., .7, 4.), (30., .5, 8.))
    rows = []
    for pressure, standoff, duration in cases:
        action = SprayAction(position=np.array([0., 0., standoff]),
                             direction=np.array([0., 0., -1.]),
                             pressure=pressure, duration=duration)
        w_old, old = run_plate(path, action, new=False)
        w_new, new = run_plate(path, action, new=True)
        row = {'pressure_mpa': pressure, 'standoff_m': standoff, 'duration_s': duration,
               'old_wall_s': w_old, 'new_wall_s': w_new,
               'depth_old_m': old['max_depth_m'], 'depth_new_m': new['max_depth_m'],
               'volume_old_m3': old['volume_removed_m3'],
               'volume_new_m3': new['volume_removed_m3']}
        row['depth_rel_diff'] = abs(new['max_depth_m']-old['max_depth_m']) / \
            max(abs(old['max_depth_m']), 1e-12)
        row['volume_rel_diff'] = abs(new['volume_removed_m3']-old['volume_removed_m3']) / \
            max(abs(old['volume_removed_m3']), 1e-12)
        rows.append(row)
    return rows


def compare_wall():
    task = TaskSpec.from_yaml('src/hydromining_robot/config/phase7_large_task.yaml').as_dict()
    action = SprayAction(position=np.array([0., 0., .5]),
                         direction=np.array([0., 0., -1.]),
                         pressure=30., duration=4.)
    u = np.linspace(-.25, .25, 101)

    def run(new):
        sim = LocalSpraySimulation(str(WALL), task['source_coal_pose'],
                                   task['region_center_world'],
                                   task['wall_normal_world'], tempfile.mkdtemp(),
                                   spacing=task['geometry_spacing_m'],
                                   patch_extent=.70,
                                   wall_thickness=task['wall_thickness_m'],
                                   sub_block=new,
                                   reinitialize_narrow=.06 if new else None,
                                   reinitialize_interval_s=1.0 if new else .5)
        started = time.monotonic()
        phi, stats = sim.simulate(action)
        wall = time.monotonic()-started
        scene = sim.model.surface_scene(phi, sim.grid.origin, sim.grid.spacing)
        return wall, stats, surface_rays(scene, u, u)

    w_old, old, h_old = run(False)
    w_new, new, h_new = run(True)
    valid = np.isfinite(h_old) & np.isfinite(h_new)
    difference = (h_new-h_old)[valid]
    return {'old_wall_s': w_old, 'new_wall_s': w_new,
            'depth_old_m': old['max_depth_m'], 'depth_new_m': new['max_depth_m'],
            'volume_old_m3': old['volume_removed_m3'],
            'volume_new_m3': new['volume_removed_m3'],
            'height_rms_m': float(np.sqrt((difference**2).mean())),
            'height_max_m': float(np.abs(difference).max())}


def main():
    plate = compare_plate()
    wall = compare_wall()
    report = {
        'experiment': 'E2.6（3.4 提速等价性）',
        'criterion': {'plate_rel_diff': '≤1%', 'height_rms_m': '<0.5 mm',
                      'single_shot_wall_s': '目标 ≤10 s'},
        'plate': plate,
        'wall': wall,
        'pass': (all(row['depth_rel_diff'] <= .01 and row['volume_rel_diff'] <= .01
                     for row in plate) and
                 wall['height_rms_m'] < .0005),
        'note': '新路径：活动子块 + 窄带重初始化 + 重初始化间隔 1.0 s（旧 0.5 s）。'
                '窄带外 φ 保留旧值，因此远场 φ 不同；孔深、体积与真值高度图按判据比较。',
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({'plate_max_rel_diff': max(max(row['depth_rel_diff'],
                                                    row['volume_rel_diff']) for row in plate),
                      'wall_height_rms_mm': wall['height_rms_m']*1000,
                      'old_wall_s': round(wall['old_wall_s'], 2),
                      'new_wall_s': round(wall['new_wall_s'], 2),
                      'pass': report['pass']}, indent=2))


if __name__ == '__main__':
    main()
