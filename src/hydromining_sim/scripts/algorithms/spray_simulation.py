#!/usr/bin/env python3
"""Transactional state shared by the ROS adapter and offline regression tests."""
import numpy as np
import math
import time
from .voxel_grid import VoxelGrid
from .erosion_model import ErosionModel, DefaultErosionKernel
from .level_set_evolver import LevelSetEvolver
from .geometry_utils import GeometryUtils
from .mesh_converter import MeshConverter


class SpraySimulation:
    """Keep initial/current coal separately; failed requests never commit state."""

    def __init__(self, mesh_path, resolution=(96, 96, 64), dt=0.2, kernel=None,
                 wall_budget_s=30., max_voxels=VoxelGrid.MAX_VOXELS,
                 reinitialize_interval_s=None, sub_block=True,
                 reinitialize_narrow=None, strength_field=None,
                 elementwise_standoff=False):
        self.grid = VoxelGrid.from_mesh_simple(mesh_path, resolution, max_voxels=max_voxels)
        self.initial_phi = self.grid.phi.copy()
        # strength_field 为可选空间强度乘子（E3-v2 3.3 节，阶段 5 使用）；
        # 默认 None 时与既有结果逐位一致。
        self.model = ErosionModel(kernel or DefaultErosionKernel(), strength_field=strength_field,
                                  elementwise_standoff=elementwise_standoff)
        self.evolver = LevelSetEvolver(dt)
        if not np.isfinite(wall_budget_s) or wall_budget_s <= 0:
            raise ValueError('wall_budget_s must be finite and positive')
        self.wall_budget_ = float(wall_budget_s)
        self.reinitialize_interval_ = reinitialize_interval_s
        # E3-v2 3.4：活动子块 + 窄带重初始化（数值等价；默认开启）。
        self.sub_block_ = bool(sub_block)
        if reinitialize_narrow is not None:
            if not np.isfinite(reinitialize_narrow) or reinitialize_narrow <= 0:
                raise ValueError('reinitialize_narrow must be finite and positive')
            if reinitialize_interval_s is None:
                raise ValueError('reinitialize_narrow requires reinitialize_interval_s')
        self.reinitialize_narrow_ = reinitialize_narrow
        if reinitialize_interval_s is not None:
            import skfmm  # Fail during configuration if the requested solver is unavailable.
        self.shots = 0

    def _active_bounds(self, action, grid, radius):
        """活动子块的索引切片：喷嘴到冲击点连线 + 射流足迹 + 余量。

        radius 为上一发的射流半宽 b；首步（radius=0 或尚未命中）返回 None，
        走全网格路径。子块是轴对齐盒，故必然包含连线的凸包。
        """
        if not self.sub_block_ or radius <= 0 or self.model.last_hit_distance is None:
            return None
        span = float(radius) + 10.*grid.spacing
        hit = action.position + action.direction*float(self.model.last_hit_distance)
        low = np.minimum(action.position - span, hit - span)
        high = np.maximum(action.position + span, hit + span)
        lower = np.floor((low - grid.origin)/grid.spacing).astype(int)
        upper = np.ceil((high - grid.origin)/grid.spacing).astype(int)
        slices = []
        for axis in range(3):
            start = max(0, int(lower[axis]))
            stop = min(grid.resolution[axis], int(upper[axis])+1)
            if stop-start < 3:
                return None
            slices.append(slice(start, stop))
        return tuple(slices)

    def _reinitialize(self, phi, spacing):
        """重初始化；窄带模式只更新表面附近，带外保留旧值（与全量在带内一致）。"""
        import skfmm
        if self.reinitialize_narrow_ is None:
            return np.asarray(skfmm.distance(phi, dx=spacing), dtype=np.float32)
        result = skfmm.distance(phi, dx=spacing, narrow=float(self.reinitialize_narrow_))
        filled = np.ma.filled(result, np.nan)
        return np.where(np.isfinite(filled), filled, phi).astype(np.float32)

    def reset(self):
        """Restore the exact initial numerical state."""
        self.grid.phi = self.initial_phi.copy()
        self.shots = 0

    def simulate(self, action, cancelled=None):
        """Return a candidate field and diagnostics; caller commits after mesh update."""
        g = self.grid
        before = g.phi
        phi = before.copy()
        points = g.points
        elapsed = 0.0
        max_speed = 0.0
        steps = 0
        radius = 0.0
        started = time.monotonic()
        last_reinitialization = 0.0
        if math.ceil(action.duration/self.evolver.dt) > 600:
            raise ValueError('Request exceeds 600 integration steps; increase dt or shorten duration')
        while elapsed < action.duration-1e-10:
            if cancelled is not None and cancelled():
                raise RuntimeError('Spray cancelled; candidate field discarded')
            if time.monotonic()-started > self.wall_budget_:
                raise ValueError(f'Computation exceeded the {self.wall_budget_:.0f}-second '
                                 'wall-time budget; state unchanged')
            bounds = self._active_bounds(action, g, radius)
            speed = self.model.compute_erosion_velocity(points, action, phi,
                                                        g.origin, g.spacing,
                                                        bounds=bounds)
            vmax = float(speed.max())
            if self.model.last_hit_distance is not None:
                radius = max(radius, self.model.kernel.b(action.pressure, self.model.last_hit_distance))
            max_speed = max(max_speed, vmax)
            step = min(self.evolver.dt, action.duration-elapsed,
                       0.3*g.spacing/max(vmax, 1e-12))
            phi = self.evolver.evolve_step(phi, speed, g.spacing, dt=step,
                                           active=bounds)
            elapsed += step
            steps += 1
            if self.reinitialize_interval_ is not None and elapsed-last_reinitialization >= self.reinitialize_interval_:
                phi = self._reinitialize(phi, g.spacing)
                last_reinitialization = elapsed
            if steps > 600:
                raise ValueError('Step budget exceeded; lower pressure or duration')
        depth = GeometryUtils.surface_depth(before, phi, g.origin, g.spacing, action, radius) if radius else 0.0
        cumulative_depth = GeometryUtils.surface_depth(self.initial_phi, phi, g.origin, g.spacing, action, radius) if radius else 0.0
        stats = {'volume_removed_m3': GeometryUtils.compute_volume_removed(before, phi, g.spacing),
                 'cumulative_volume_m3': GeometryUtils.compute_volume_removed(self.initial_phi, phi, g.spacing),
                 'max_depth_m': depth, 'cumulative_depth_m': cumulative_depth,
                 'elapsed_s': elapsed, 'steps': steps, 'max_speed_m_s': max_speed,
                 'spacing_m': g.spacing, 'shot': self.shots+1,
                 'calibrated': False}
        return phi, stats

    def mesh(self, phi=None):
        """Extract exactly the surface used by the numerical solver."""
        g = self.grid
        return MeshConverter.voxel_to_mesh(g.phi if phi is None else phi, g.origin, g.spacing)

    def commit(self, phi):
        """Commit after the caller has successfully updated the simulator."""
        self.grid.phi = phi.copy()
        self.shots += 1
