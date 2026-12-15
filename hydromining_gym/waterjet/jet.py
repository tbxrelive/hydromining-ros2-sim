"""解析水射流：喷嘴位姿 -> 逐格靶距、遮挡、冲击强度。

本模块计算射流命中与足迹。煤壁状态由 CoalWall.apply_jet 更新。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wall.kernel import footprint, jet_hydraulics


@dataclass
class JetState:
    hit: bool
    Q: float
    v0: float
    power: float
    d_m: float
    p_mpa: float
    cos_inc: float
    standoff: np.ndarray        # (nu, nv) 逐格靶距，m
    weight: np.ndarray          # (nu, nv) 足迹权重 × 可见性
    impact: np.ndarray          # (nu, nv) 冲击压力，Pa
    mask: np.ndarray            # (nu, nv) 可见且活跃的格
    blocked: np.ndarray         # (nu, nv) 被更近的煤体挡住
    hit_point: np.ndarray | None = None      # 世界坐标
    hit_local: np.ndarray | None = None      # 煤壁局部坐标
    hit_distance: float = float("inf")
    nozzle_local: np.ndarray | None = None
    core_factor: np.ndarray | None = None


def _empty_state(wall, p_mpa, d_m):
    shape = wall.field.h.shape
    return JetState(
        hit=False, Q=0.0, v0=0.0, power=0.0, d_m=float(d_m),
        p_mpa=float(p_mpa), cos_inc=0.0,
        standoff=np.zeros(shape), weight=np.zeros(shape),
        impact=np.zeros(shape), mask=np.zeros(shape, dtype=bool),
        blocked=np.zeros(shape, dtype=bool),
    )


def spray_point(wall, pos, direction, p_mpa, dt, d_mm=None):
    """在给定喷嘴位姿执行一次喷射，并更新煤壁。"""
    if d_mm is None:
        d_mm = wall.cfg["nozzle"]["d_mm"]
    jet = compute_jet(wall, pos, direction, p_mpa, float(d_mm) / 1000.0)
    return wall.apply_jet(jet, dt)


def compute_jet(wall, pos, direction, p_mpa, d_m, cfg=None) -> JetState:
    """计算一帧射流状态。

    pos/direction 是世界坐标。每个足迹格用自己的靶距；中心射线只用于
    hit_point/hit_distance 报告。遮挡按逐格射线检查。
    """
    cfg = dict(cfg if cfg is not None else wall.cfg.get("jet", {}))
    f = wall.field
    p0 = wall.frame.to_local(np.asarray(pos, float))
    t = wall.frame.dir_to_local(np.asarray(direction, float))
    t = t / (np.linalg.norm(t) + 1e-12)
    cos_inc = float(-t[2])
    if cos_inc <= 0.0:
        return _empty_state(wall, p_mpa, d_m)

    v0, q, power = jet_hydraulics(p_mpa, float(d_m),
                                  wall.cfg["nozzle"].get("cv", 0.95),
                                  wall.cfg["nozzle"].get("cd", 0.9))
    v0, q, power = float(v0), float(q), float(power)

    pts = f.points_local()                       # (nu, nv, 3)
    rel = pts - p0[None, None, :]
    s = rel @ t
    perp = np.linalg.norm(rel - s[..., None] * t[None, None, :], axis=-1)
    radius = wall.kernel.footprint_radius(float(d_m), s)
    mask = (s > 0.0) & (perp < radius)
    if f.active is not None:
        mask &= f.active
    weight = np.zeros_like(s)
    weight[mask] = footprint(perp[mask], radius[mask])

    blocked = np.zeros_like(mask)
    margin = float(cfg.get("occlusion_margin", 0.02))
    if bool(cfg.get("occlusion", True)) and mask.any():
        idx = np.argwhere(mask)
        origin_world = wall.frame.to_world(p0)
        pts_world = wall.frame.to_world(pts[idx[:, 0], idx[:, 1]])
        delta = pts_world - origin_world[None, :]
        cell_dist = np.linalg.norm(delta, axis=1)
        dirs = delta / np.maximum(cell_dist[:, None], 1e-12)
        hit = np.asarray(wall.ray_cast(
            origin_world, dirs, max_range=float(cell_dist.max() + 0.1)))
        hit = hit.reshape(-1)
        blocked_vals = np.isfinite(hit) & (hit < cell_dist - margin)
        blocked[idx[:, 0], idx[:, 1]] = blocked_vals
        mask &= ~blocked
        weight[blocked] = 0.0

    if not mask.any():
        return _empty_state(wall, p_mpa, d_m)

    # 中心射线只用于报告命中点。
    t_world = wall.frame.dir_to_world(t)
    origin_world = wall.frame.to_world(p0)
    center_hit = float(np.asarray(wall.ray_cast(
        origin_world, t_world[None, :], max_range=5.0)).reshape(-1)[0])
    if np.isfinite(center_hit):
        hit_local = p0 + center_hit * t
        hit_distance = center_hit
    else:
        idx = np.argwhere(mask)
        first = idx[np.argmin(s[idx[:, 0], idx[:, 1]])]
        hit_local = pts[first[0], first[1]]
        hit_distance = float(s[first[0], first[1]])
    hit_point = wall.frame.to_world(hit_local)

    k_core = float(cfg.get("k_core", 0.0))
    if k_core > 0.0:
        core_len = k_core * float(d_m)
        core_factor = np.clip(core_len / np.maximum(s, 1e-9), 0.0, 1.0)
    else:
        core_factor = np.ones_like(s)
    core_factor = np.where(s > 0.0, core_factor, 0.0)

    rho = 1000.0
    # impact 是滞止动压诊断量。煤壁深度更新使用靶距和足迹权重。
    stagnation = 0.5 * rho * v0 * v0
    impact = weight * stagnation * core_factor * max(cos_inc, 0.0)
    impact = np.where(mask, impact, 0.0)

    return JetState(
        hit=True, Q=q, v0=v0, power=power, d_m=float(d_m),
        p_mpa=float(p_mpa), cos_inc=cos_inc, standoff=s, weight=weight,
        impact=impact, mask=mask, blocked=blocked, hit_point=hit_point,
        hit_local=hit_local, hit_distance=float(hit_distance),
        nozzle_local=p0, core_factor=core_factor,
    )
