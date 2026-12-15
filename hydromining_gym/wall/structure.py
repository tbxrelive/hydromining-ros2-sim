"""结构面：层理、割理、块体、分层强度。

二维近似：在煤壁面 (u, v) 上生成裂隙迹线，栅格化成密度和方向图。
块体用裂隙线的补集做连通域标记。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, label


@dataclass
class CleatSet:
    name: str
    angle_deg: float
    spacing: float
    aperture: float = 0.003
    dip_deg: float = 90.0  # 三维体中裂隙面相对煤壁面的倾角
    count: int = 40
    length_mean: float = 0.25
    length_std: float = 0.10
    angle_std: float = 8.0
    dip_std: float = 8.0
    n_vertices: int = 6  # 三维多边形裂隙的顶点数（表面结构不用）
    shape_std: float = 0.35  # 多边形顶点半径的相对起伏


def _line_endpoints(s_k, normal, direction, u0, u1, v0, v1):
    """求直线 n·p = s_k 与矩形边界的交点。返回 (p0, p1) 或 None。"""
    ts = []
    nx, ny = normal
    dx, dy = direction
    for coord, d, lo, hi, n in ((0, dx, u0, u1, nx), (1, dy, v0, v1, ny)):
        if abs(d) > 1e-9:
            t_lo = (lo - s_k * n) / d
            t_hi = (hi - s_k * n) / d
            ts.append((min(t_lo, t_hi), max(t_lo, t_hi)))
        elif not (lo <= s_k * n <= hi):
            return None
    if not ts:
        return None
    t0 = max(t[0] for t in ts)
    t1 = min(t[1] for t in ts)
    if t1 <= t0:
        return None
    base = np.array([s_k * nx, s_k * ny])
    return base + t0 * np.array(direction), base + t1 * np.array(direction)


def generate_structure(u, v, spacing, sets, layer_cfg, rng,
                       interlayers=None, moisture=None):
    nu, nv = len(u), len(v)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    u0, u1, v0, v1 = u[0], u[-1], v[0], v[-1]

    density = np.zeros((nu, nv))
    cos2 = np.zeros((nu, nv))
    sin2 = np.zeros((nu, nv))
    block_mask = np.zeros((nu, nv), dtype=bool)
    lines = []

    for cs in sets:
        theta = np.radians(cs.angle_deg)
        direction = np.array([np.cos(theta), np.sin(theta)])
        normal = np.array([-np.sin(theta), np.cos(theta)])
        s = uu * normal[0] + vv * normal[1]
        phase = rng.uniform(0.0, cs.spacing)
        dist = np.abs((s - phase + 0.5 * cs.spacing) % cs.spacing - 0.5 * cs.spacing)
        halfwidth = max(0.5 * cs.aperture, 0.75 * spacing)
        mask = dist <= halfwidth
        density += mask.astype(float)
        cos2 += mask * np.cos(2 * theta)
        sin2 += mask * np.sin(2 * theta)
        if cs.name != "bedding":
            block_mask |= mask

        s_min, s_max = float(s.min()), float(s.max())
        k0 = int(np.floor((s_min - phase) / cs.spacing)) - 1
        k1 = int(np.ceil((s_max - phase) / cs.spacing)) + 1
        for k in range(k0, k1 + 1):
            seg = _line_endpoints(phase + k * cs.spacing, normal, direction, u0, u1, v0, v1)
            if seg is not None:
                lines.append((seg[0], seg[1], cs.name))

    cleat_binary = density > 0
    labels, n_lab = label(~block_mask)
    min_cells = max(80, int(0.02 * nu * nv))
    block_id = np.full((nu, nv), -1, dtype=int)
    next_id = 0
    for lab in range(1, n_lab + 1):
        m = labels == lab
        if m.sum() >= min_cells:
            block_id[m] = next_id
            next_id += 1
    # 只有面割理/端割理是块体边界；层理不切开块体
    block_id[block_mask] = -1

    count = int(layer_cfg.get("count", 6))
    boundaries = np.sort(rng.uniform(v0 + 0.08, v1 - 0.08, max(1, count - 1)))
    layer_id = np.digitize(vv, boundaries)
    base = rng.uniform(
        float(layer_cfg.get("fc_min", 8.0)),
        float(layer_cfg.get("fc_max", 15.0)),
        count,
    )
    fc = base[layer_id].astype(float)
    fc += gaussian_filter(rng.standard_normal((nu, nv)), 3.0, mode="reflect") * float(
        layer_cfg.get("noise_std", 0.8))
    weaken = gaussian_filter(cleat_binary.astype(float), 1.5, mode="reflect")
    fc -= 2.5 * np.clip(weaken, 0.0, 1.0)
    fc = np.clip(fc, 6.0, 18.0)

    material_id = np.zeros((nu, nv), dtype=int)
    reflectance = 0.08 + 0.02 * gaussian_filter(
        rng.standard_normal((nu, nv)), 3.0, mode="reflect")
    specular = np.zeros((nu, nv))

    for band in interlayers or []:
        vc = float(band.get("v_center", 0.0))
        half = 0.5 * float(band.get("thickness", 0.04))
        mask = np.abs(vv - vc) <= half
        material_id[mask] = 1
        fc[mask] = np.maximum(fc[mask], float(band.get("fc", 25.0)))
        reflectance[mask] = float(band.get("reflectance", 0.55))
        specular[mask] = float(band.get("specular", 0.25))

    if moisture:
        uc = float(moisture.get("center_u", 0.0))
        vc = float(moisture.get("center_v", 0.0))
        sig = float(moisture.get("sigma", 0.08))
        patch = np.exp(-((uu - uc) ** 2 + (vv - vc) ** 2) / (2 * sig**2))
        specular = np.maximum(specular, float(moisture.get("specular", 0.5)) * patch)
        reflectance = reflectance + float(moisture.get("reflectance", 0.05)) * patch

    reflectance[cleat_binary] = 0.03
    specular[cleat_binary] = 0.0
    reflectance = np.clip(reflectance, 0.02, 0.95)
    specular = np.clip(specular, 0.0, 1.0)

    return dict(
        cleat_density=density,
        cleat_cos2=cos2,
        cleat_sin2=sin2,
        block_id=block_id,
        layer_id=layer_id,
        layer_boundaries=boundaries,
        layer_fc=base,
        fc=fc,
        lines=lines,
        n_blocks=int(next_id),
        material_id=material_id,
        reflectance=reflectance,
        specular=specular,
    )
