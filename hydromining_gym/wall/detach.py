"""割理块体的单次脱落与逐格记录。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_dilation


def sample_block_thickness(block_ids, seed, bounds_m):
    """按墙种子和块编号独立抽取厚度，块集合或遍历顺序不影响已有块。"""
    low, high = map(float, bounds_m)
    if not (np.isfinite(high) and 0.0 < low <= high):
        raise ValueError("脱落厚度范围须为有限正数，且下限不大于上限。")
    return {
        bid: float(np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(bid,)))
                   .uniform(low, high))
        for bid in (int(value) for value in np.unique(block_ids) if value >= 0)
    }


@dataclass
class BlockDetachment:
    cfg: dict
    thickness_by_block_m: dict[int, float]
    detached: set[int] = field(default_factory=set)

    @classmethod
    def from_blocks(cls, cfg, block_ids, seed):
        if "thickness_range_m" in cfg:
            bounds = cfg["thickness_range_m"]
        else:
            jump = cfg.get("jump_m", 0.04)
            bounds = (jump, jump)
        thickness = sample_block_thickness(block_ids, seed, bounds)
        return cls(cfg, thickness)

    def update(self, wall) -> list[int]:
        """检查同一时刻暴露的块体，并返回本次脱落的块编号。"""
        f = wall.field
        if f.block_id is None:
            return []
        if f.block_state is None:
            f.block_state = np.zeros_like(f.block_id, dtype=int)

        area_frac = float(self.cfg.get("area_fraction", 0.35))
        depth_thr = float(self.cfg.get("depth_threshold", 0.015))
        min_cells = int(self.cfg.get("min_block_cells", 80))
        active = ~f.through
        if f.active is not None:
            active &= f.active
        back = f.depth_to_back
        exposed = np.zeros_like(active)
        blocks = []

        for bid in np.unique(f.block_id[active]):
            bid = int(bid)
            if bid < 0 or bid in self.detached:
                continue
            cells = (f.block_id == bid) & active
            if int(cells.sum()) < min_cells:
                continue
            before = f.h[cells]
            if np.mean(before > depth_thr) < area_frac:
                continue

            thickness = self.thickness_by_block_m[bid]
            after = np.minimum(before + thickness, back[cells])
            rows, cols = np.nonzero(cells)
            if wall.volume is not None:
                self._mark_removed_voxels(wall.volume, rows, cols, before, after)
            f.h[cells] = after
            f.block_state[cells] = 1
            exposed |= cells
            self.detached.add(bid)
            blocks.append(bid)
            wall.detach_log.append({
                "block_id": bid,
                "cells": np.column_stack((rows, cols)).tolist(),
                "depth_before_m": before.tolist(),
                "thickness_m": thickness,
                "depth_after_m": after.tolist(),
                "time_s": wall.sim_time_s,
                "removed_m3": float((after - before).sum() * f.cell_area),
            })

        if blocks:
            if wall.sampler is not None:
                wall.sampler.update(wall)
            else:
                f.active = active & ~f.through
            self._mark_fresh_surface(f, active, exposed)
        return blocks

    @staticmethod
    def _mark_removed_voxels(volume, rows, cols, before, after):
        """同步越过的体素，保留新表面所在体素供材料采样。"""
        first = (before / volume.spacing).astype(int)
        end = (after / volume.spacing).astype(int)
        layers = np.arange(volume.w.size)
        gone = (first[:, None] <= layers) & (layers < end[:, None])
        volume.removed[rows, cols, :] |= gone

    def _mark_fresh_surface(self, f, old_active, exposed):
        """仅标记新暴露面和贯穿孔边缘，几何退缩全部来自脱落厚度。"""
        if f.fresh_surface is None:
            f.fresh_surface = np.zeros_like(f.h, dtype=float)
        new_hole = old_active & ~f.active
        if new_hole.any():
            exposed |= binary_dilation(new_hole, iterations=max(1, int(self.cfg.get("fresh_rim_cells", 1))))
        f.fresh_surface[exposed & f.active] = 1.0
        f.fresh_surface[new_hole] = 0.0
