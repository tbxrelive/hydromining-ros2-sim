#!/usr/bin/env python3
"""E3-v2 3.4 Level Set 提速对比工具：剖析、新旧对比、单发计时。

说明：脚本编号与 3.7 节的 E2.6（传感器退化）重叠，名字沿用任务书建议的
e2_6_levelset_speedup.py，输出目录用 results/thesis/E2.6_speedup/，不与既有
实验结果混放。子命令：

- profile        一发喷射的分环节耗时（Marching Cubes / 求交结构构建 /
                 最近点查询 / 迎风梯度 / skfmm / 射线投射），含 cProfile top 表。
- compare-plate  E2.1a Level Set 对比集 18 发：旧全网格路径 vs 新活动子块路径，
                 逐发比较孔深、孔径、体积（判据 ≤1%）。
- compare-greedy 5 个 E3 工况贪心终态：新求解器 vs E3.cache 旧求解器缓存，
                 真值高度图逐格 RMS（判据 <0.5 mm）。
- timing         单发实测耗时（新路径，平板与局部补丁两种几何）。

用法示例：
    python experiments/ch2_simulation/e2_6_levelset_speedup.py profile \
        --case plate --output results/thesis/E2.6_speedup/profile_baseline.json
"""
import argparse
import cProfile
import functools
import json
import pstats
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))


# ---------------------------------------------------------------- 计时工具

class Timers:
    """线程无关的分环节墙钟计时器；记录累计秒数与调用次数。"""

    def __init__(self):
        self.t = defaultdict(float)
        self.n = defaultdict(int)

    def wrap(self, name, fn):
        """把 fn 包一层计时；返回可赋回原位置的包装函数。"""
        t, n = self.t, self.n

        @functools.wraps(fn)
        def inner(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                t[name] += time.perf_counter()-t0
                n[name] += 1
        return inner

    def add(self, name, dt):
        """手工累加一段计时。"""
        self.t[name] += dt
        self.n[name] += 1

    def report(self):
        """输出 {name: {'seconds': ..., 'calls': ...}}。"""
        return {name: {'seconds': float(self.t[name]), 'calls': int(self.n[name])}
                for name in sorted(self.t)}


class TimedScene:
    """RaycastingScene 代理：只计时查询方法，其余原样委托。"""

    def __init__(self, scene, timers):
        self._scene = scene
        self._timers = timers

    def compute_closest_points(self, *args, **kwargs):
        return self._timers.wrap('closest_points', self._scene.compute_closest_points)(*args, **kwargs)

    def cast_rays(self, *args, **kwargs):
        return self._timers.wrap('ray_casts', self._scene.cast_rays)(*args, **kwargs)

    def add_triangles(self, *args, **kwargs):
        return self._timers.wrap('add_triangles', self._scene.add_triangles)(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._scene, name)


def install_timers(timers):
    """给热路径函数挂计时补丁（monkeypatch），返回还原函数。

    注意描述符语义：被实例调用的方法必须以 staticmethod/普通方法的原语义
    赋回，否则 self 绑定会错位。
    """
    from algorithms import erosion_model, geometry_utils, level_set_evolver, mesh_converter
    from algorithms.voxel_grid import VoxelGrid
    import mcubes
    import skfmm

    # 保存 __dict__ 里的原始描述符（staticmethod/classmethod 包装），还原时原样放回。
    originals = {}

    def save(key, owner, name):
        originals[key] = (owner, name, owner.__dict__[name])

    save('voxel_to_mesh', mesh_converter.MeshConverter, 'voxel_to_mesh')
    save('marching_cubes', mcubes, 'marching_cubes')
    save('surface_scene', erosion_model.ErosionModel, 'surface_scene')
    save('compute_erosion_velocity', erosion_model.ErosionModel, 'compute_erosion_velocity')
    save('upwind_norm', level_set_evolver.LevelSetEvolver, 'upwind_norm')
    save('evolve_step', level_set_evolver.LevelSetEvolver, 'evolve_step')
    save('skfmm_distance', skfmm, 'distance')
    save('surface_depth', geometry_utils.GeometryUtils, 'surface_depth')
    save('from_mesh_simple', VoxelGrid, 'from_mesh_simple')

    # Marching Cubes 核与 trimesh 后处理分开计时。
    mesh_converter.MeshConverter.voxel_to_mesh = staticmethod(
        timers.wrap('voxel_to_mesh_total', mesh_converter.MeshConverter.voxel_to_mesh))
    mcubes.marching_cubes = timers.wrap('marching_cubes', mcubes.marching_cubes)

    orig_scene_fn = erosion_model.ErosionModel.surface_scene

    def timed_surface_scene(phi, origin, spacing):
        t0 = time.perf_counter()
        try:
            scene = orig_scene_fn(phi, origin, spacing)
        finally:
            timers.add('surface_scene_total', time.perf_counter()-t0)
        return TimedScene(scene, timers)
    erosion_model.ErosionModel.surface_scene = staticmethod(timed_surface_scene)

    erosion_model.ErosionModel.compute_erosion_velocity = timers.wrap(
        'compute_erosion_velocity', erosion_model.ErosionModel.compute_erosion_velocity)
    level_set_evolver.LevelSetEvolver.upwind_norm = staticmethod(
        timers.wrap('upwind_norm', level_set_evolver.LevelSetEvolver.upwind_norm))
    level_set_evolver.LevelSetEvolver.evolve_step = timers.wrap(
        'evolve_step', level_set_evolver.LevelSetEvolver.evolve_step)
    skfmm.distance = timers.wrap('skfmm_distance', skfmm.distance)
    geometry_utils.GeometryUtils.surface_depth = staticmethod(
        timers.wrap('surface_depth', geometry_utils.GeometryUtils.surface_depth))
    VoxelGrid.from_mesh_simple = classmethod(
        timers.wrap('from_mesh_simple', VoxelGrid.__dict__['from_mesh_simple'].__func__))

    def restore():
        for owner, name, value in originals.values():
            setattr(owner, name, value)
    return restore


def cprofile_summary(profiler, top=30):
    """从 cProfile 提取按累计/自身耗时排序的 top 表（结构化输出）。"""
    stats = pstats.Stats(profiler)
    rows = []
    for (filename, lineno, func), (cc, nc, tt, ct, _callers) in stats.stats.items():
        rows.append({'file': str(filename), 'line': lineno, 'func': func,
                     'calls': nc, 'tottime_s': tt, 'cumtime_s': ct})
    return {
        'by_cumtime': sorted(rows, key=lambda r: -r['cumtime_s'])[:top],
        'by_tottime': sorted(rows, key=lambda r: -r['tottime_s'])[:top],
    }


def aggregate_cprofile(profiler):
    """按关键词汇总关键环节的 cProfile 耗时（与 monkeypatch 计时互为交叉验证）。"""
    stats = pstats.Stats(profiler)
    keywords = ('marching_cubes', 'voxel_to_mesh', 'add_triangles', 'compute_closest_points',
                'cast_rays', 'upwind_norm', 'evolve_step', 'distance', 'compute_signed_distance',
                'compute_erosion_velocity', 'surface_depth', 'points', 'merge_vertices')
    totals = {key: {'tottime_s': 0., 'cumtime_s': 0., 'calls': 0} for key in keywords}
    for (_f, _l, func), (_cc, nc, tt, ct, _c) in stats.stats.items():
        for key in keywords:
            if key in func:
                totals[key]['tottime_s'] += tt
                totals[key]['cumtime_s'] += ct
                totals[key]['calls'] += nc
                break
    return totals


# ------------------------------------------------------------- 喷射用例

def build_sim(kind, kernel):
    """构造剖析/对比用的 SpraySimulation；返回 (sim, 网格信息)。

    kind='plate'：E2.1a Level Set 对比集的平板靶（span 0.4 m、厚 0.4 m、80^3）。
    kind='patch'：E3 局部补丁口径的平壁（0.70 m 见方、厚 0.56 m、146x146x118），
                  与 results/thesis/E3.cache 的 phi 形状一致。
    """
    from algorithms.local_spray_simulation import surface_mesh
    from algorithms.spray_simulation import SpraySimulation

    with tempfile.TemporaryDirectory() as directory:
        mesh_path = Path(directory)/'plate.obj'
        if kind == 'plate':
            spacing, span, thickness = 0.005, 0.4, 0.4
            size = int(round(span/spacing))
            axis = (np.arange(size)+.5)*spacing - span/2
            surface_mesh(axis, axis, np.zeros((size, size)), thickness).export(mesh_path)
            resolution, reinit, dt = (80, 80, 80), .5, .2
        else:
            spacing, span, thickness = 0.005, 0.70, 0.56
            axis = np.round(np.linspace(-span/2, span/2, round(span/spacing)+1), 9)
            surface_mesh(axis, axis, np.zeros((len(axis), len(axis))), thickness).export(mesh_path)
            resolution, reinit, dt = (146, 146, 118), .5, .2
        t0 = time.perf_counter()
        # 与 LocalSpraySimulation 一致：局部补丁约 250 万格，放宽默认 100 万上限。
        sim = SpraySimulation(str(mesh_path), resolution, dt=dt, wall_budget_s=300.,
                              max_voxels=3_000_000, reinitialize_interval_s=reinit,
                              kernel=kernel)
        init_s = time.perf_counter()-t0
    info = {'kind': kind, 'resolution': list(resolution), 'spacing_m': sim.grid.spacing,
            'cells': int(np.prod(resolution)), 'init_s': init_s}
    return sim, info


def run_shot(sim, pressure=30., standoff=0.5, duration=4.):
    """标称单发喷射；返回 (phi, stats)。"""
    from algorithms.erosion_model import SprayAction
    jet = SprayAction([0., 0., standoff], [0., 0., -1.], pressure, duration)
    return sim.simulate(jet)


def cmd_profile(args):
    """一发喷射的分环节剖析；monkeypatch 计时 + cProfile。"""
    from experiments.common.task import load_task
    kernel = load_task().erosion_kernel()
    cases = ('plate', 'patch') if args.case == 'both' else (args.case,)
    reports = []
    for kind in cases:
        timers = Timers()
        restore = install_timers(timers)
        try:
            sim, info = build_sim(kind, kernel)
            profiler = cProfile.Profile()
            t0 = time.perf_counter()
            profiler.enable()
            phi, stats = run_shot(sim, args.pressure, args.standoff, args.duration)
            profiler.disable()
            shot_wall = time.perf_counter()-t0
        finally:
            restore()
        breakdown = timers.report()
        # 由两个总量相减得到纯构建/纯后处理时间。
        derived = {
            'marching_cubes_s': timers.t['marching_cubes'],
            'mesh_post_s': timers.t['voxel_to_mesh_total']-timers.t['marching_cubes'],
            'scene_build_s': timers.t['surface_scene_total']-timers.t['voxel_to_mesh_total'],
        }
        reports.append({
            'case': kind, 'grid': info,
            'shot': {'pressure_mpa': args.pressure, 'standoff_m': args.standoff,
                     'duration_s': args.duration},
            'shot_wall_s': shot_wall,
            'steps': stats['steps'], 'per_step_wall_s': shot_wall/max(stats['steps'], 1),
            'timers': breakdown, 'derived': derived,
            'cprofile_keywords': aggregate_cprofile(profiler),
            'cprofile_top': cprofile_summary(profiler),
            'shot_stats': {k: v for k, v in stats.items() if k != 'calibrated'},
        })
        print(f"[profile] {kind}: 总墙钟 {shot_wall:.1f}s / {stats['steps']} 步 "
              f"({shot_wall/max(stats['steps'],1):.2f}s/步)", flush=True)
        for name, value in derived.items():
            print(f"    {name:22s} {value:8.2f}s", flush=True)
        for name in ('closest_points', 'ray_casts', 'upwind_norm', 'skfmm_distance',
                     'surface_scene_total', 'voxel_to_mesh_total'):
            print(f"    {name:22s} {timers.t[name]:8.2f}s  x{timers.n[name]}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'kind': 'profile', 'reports': reports},
                                 indent=2, ensure_ascii=False))
    print(f'剖析报告已写入 {output}')
    return reports


# ------------------------------------------------------------------ 入口

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('profile', help='一发喷射分环节剖析')
    p.add_argument('--case', choices=('plate', 'patch', 'both'), default='plate')
    p.add_argument('--pressure', type=float, default=30.)
    p.add_argument('--standoff', type=float, default=0.5)
    p.add_argument('--duration', type=float, default=4.)
    p.add_argument('--output', default=str(ROOT/'results/thesis/E2.6_speedup/profile_baseline.json'))
    p.set_defaults(func=cmd_profile)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
