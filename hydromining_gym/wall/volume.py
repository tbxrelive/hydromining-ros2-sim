"""三维煤层体：层理、割理、夹矸、块体沿深度 w 分布。

表面 (u,v) 只是体积的一个切片；煤壁后退时，VolumeSampler 在深度 h 处
重新采样，表面图案会随深度变化。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, label

from .field import WallField


@dataclass
class SeamVolume:
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    spacing: float
    fc: np.ndarray
    layer_id: np.ndarray
    material_id: np.ndarray
    cleat_density: np.ndarray
    cleat_cos2: np.ndarray
    cleat_sin2: np.ndarray
    block_id: np.ndarray
    reflectance: np.ndarray
    specular: np.ndarray
    removed: np.ndarray
    moisture: np.ndarray
    layer_moisture: np.ndarray
    fractures: list = field(default_factory=list)


def _plane_basis(normal):
    """返回单位法向及平面内的两个正交基向量。"""
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(n[0]) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, ref)
    e1 = e1 / (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(n, e1)
    return n, e1, e2


def _polygon_vertices(rng, center, normal, radius, n_vertices, shape_std):
    """在裂隙平面内生成一个有限多边形，返回顶点、二维形状和面积。"""
    _, e1, e2 = _plane_basis(normal)
    angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, int(n_vertices)))
    radii = radius * np.clip(
        1.0 + float(shape_std) * rng.standard_normal(int(n_vertices)), 0.35, 1.8)
    xy = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    center = np.asarray(center, float)
    verts = (center[None, :] + xy[:, 0:1] * e1[None, :]
             + xy[:, 1:2] * e2[None, :])
    area = 0.5 * abs(
        np.dot(xy[:, 0], np.roll(xy[:, 1], -1))
        - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))
    )
    return verts, xy, float(area)


def _points_in_polygon(x, y, xy):
    """向量化射线法判断点是否在多边形内。"""
    inside = np.zeros(x.shape, dtype=bool)
    n = len(xy)
    j = n - 1
    for i in range(n):
        xi, yi = xy[i]
        xj, yj = xy[j]
        crosses = (yi > y) != (yj > y)
        denom = yj - yi
        if abs(denom) < 1e-15:
            denom = 1e-15
        x_int = (xj - xi) * (y - yi) / denom + xi
        inside ^= crosses & (x < x_int)
        j = i
    return inside


def generate_dfn(u, v, w, spacing, cleats, rng):
    """生成有限尺寸、有限延伸的多边形离散裂隙网络。

    每条裂隙是裂隙平面内的一个随机多边形：中心随机，产状按统计
    分布，边长有限；不再使用无限平面或圆盘。
    """
    nu, nv, nw = len(u), len(v), len(w)
    density = np.zeros((nu, nv, nw))
    cos2 = np.zeros((nu, nv, nw))
    sin2 = np.zeros((nu, nv, nw))
    block_mask = np.zeros((nu, nv, nw), dtype=bool)
    fractures = []

    for cs in cleats:
        count = int(cs.get("count", 40))
        theta0 = float(cs.get("angle_deg", 0.0))
        phi0 = float(cs.get("dip_deg", 90.0))
        theta_std = float(cs.get("angle_std", 8.0))
        phi_std = float(cs.get("dip_std", 8.0))
        lmean = float(cs.get("length_mean", 0.25))
        lstd = float(cs.get("length_std", 0.10))
        n_vertices = int(cs.get("n_vertices", 6))
        shape_std = float(cs.get("shape_std", 0.35))
        half = max(0.5 * float(cs.get("aperture", 0.003)), 0.5 * spacing)
        max_len = 2.0 * max(u.max() - u.min(), v.max() - v.min(),
                            w.max() - w.min())

        for _ in range(count):
            cu = rng.uniform(u.min(), u.max())
            cv = rng.uniform(v.min(), v.max())
            cw = rng.uniform(w.min(), w.max())
            theta = np.radians(theta0 + rng.normal(0.0, theta_std))
            phi = np.radians(np.clip(phi0 + rng.normal(0.0, phi_std), 0.0, 90.0))
            normal = np.array([
                -np.sin(theta) * np.cos(phi),
                np.cos(theta) * np.cos(phi),
                np.sin(phi),
            ])
            length = float(np.clip(rng.normal(lmean, lstd), 0.03, max_len))
            radius = 0.5 * length
            verts, shape_xy, area = _polygon_vertices(
                rng, (cu, cv, cw), normal, radius, n_vertices, shape_std)

            # 只在多边形包围盒内栅格化，避免每个裂隙都扫全体积。
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            i0 = max(0, int(np.floor((lo[0] - u[0]) / spacing)) - 1)
            i1 = min(nu - 1, int(np.ceil((hi[0] - u[0]) / spacing)) + 1)
            j0 = max(0, int(np.floor((lo[1] - v[0]) / spacing)) - 1)
            j1 = min(nv - 1, int(np.ceil((hi[1] - v[0]) / spacing)) + 1)
            k0 = max(0, int(np.floor((lo[2] - w[0]) / spacing)) - 1)
            k1 = min(nw - 1, int(np.ceil((hi[2] - w[0]) / spacing)) + 1)
            if i1 < i0 or j1 < j0 or k1 < k0:
                continue

            n = np.asarray(normal, float)
            n = n / (np.linalg.norm(n) + 1e-12)
            _, e1, e2 = _plane_basis(n)
            du = u[i0:i1 + 1, None, None] - cu
            dv = v[None, j0:j1 + 1, None] - cv
            dw = w[None, None, k0:k1 + 1] - cw
            pd = np.abs(n[0] * du + n[1] * dv + n[2] * dw)
            x = du * e1[0] + dv * e1[1] + dw * e1[2]
            y = du * e2[0] + dv * e2[1] + dw * e2[2]
            mask = _points_in_polygon(x, y, shape_xy) & (pd <= half)
            if not mask.any():
                continue

            sl = (slice(i0, i1 + 1), slice(j0, j1 + 1), slice(k0, k1 + 1))
            density[sl] += mask
            cos2[sl] += mask * np.cos(2 * theta)
            sin2[sl] += mask * np.sin(2 * theta)
            if cs.get("name") != "bedding":
                block_mask[sl] |= mask
            fractures.append(dict(
                center=(float(cu), float(cv), float(cw)),
                normal=tuple(float(x) for x in n),
                radius=float(radius),
                vertices=tuple(tuple(float(x) for x in p) for p in verts),
                area=float(area),
                n_vertices=int(n_vertices),
                shape="polygon",
                aperture=float(cs.get("aperture", 0.003)),
                set=cs.get("name", ""),
            ))

    return density, cos2, sin2, block_mask, fractures


def make_synthetic_volume(u, v, spacing, lab_cfg, nw=50, layer_dip_deg=15.0,
                          seed=0) -> SeamVolume:
    """用实验室参数生成三维煤层体。没有真实矿井数据时用它。"""
    rng = np.random.default_rng(seed)
    nu, nv = len(u), len(v)
    w = (np.arange(nw) + 0.5) * spacing
    uu, vv, ww = np.meshgrid(u, v, w, indexing="ij")
    shape = (nu, nv, nw)

    lc = lab_cfg.get("layers", {})
    count = int(lc.get("count", 6))
    vcfg = lab_cfg.get("volume", {})
    dip = np.radians(float(layer_dip_deg))
    score = vv + np.tan(dip) * ww
    cuts = np.sort(rng.uniform(score.min() + 0.05, score.max() - 0.05, count - 1))
    layer_id = np.digitize(score, cuts)
    base = rng.uniform(float(lc.get("fc_min", 8.0)),
                       float(lc.get("fc_max", 15.0)), count)
    fc = base[layer_id].astype(float)
    fc += gaussian_filter(rng.standard_normal(shape), (3, 3, 2), mode="reflect") * float(
        lc.get("noise_std", 0.8))

    # 固有湿度：每个分层一个标量，再加低分辨率 3D 起伏。
    mmin = float(vcfg.get("moisture_min", 0.02))
    mmax = float(vcfg.get("moisture_max", 0.08))
    if mmax < mmin:
        mmin, mmax = mmax, mmin
    rng_moist = np.random.default_rng(int(seed) + 1009)
    layer_moisture = np.clip(rng_moist.uniform(mmin, mmax, count), 0.0, 1.0)
    moisture = layer_moisture[layer_id].astype(float)
    # 湿度用独立随机流，避免改变后面 DFN 的随机序列。
    moisture += gaussian_filter(
        rng_moist.standard_normal(shape), (4, 4, 2), mode="reflect") * float(
            vcfg.get("moisture_noise", 0.005))
    moisture = np.clip(moisture, 0.0, 1.0)

    material_id = np.zeros(shape, dtype=int)
    reflectance = 0.08 + 0.02 * gaussian_filter(
        rng.standard_normal(shape), (3, 3, 2), mode="reflect")
    specular = np.zeros(shape)

    for band in lab_cfg.get("interlayers", []):
        bd = np.radians(float(band.get("dip_deg", layer_dip_deg)))
        bscore = vv + np.tan(bd) * ww
        half = 0.5 * float(band.get("thickness", 0.04))
        mask = np.abs(bscore - float(band.get("v_center", 0.0))) <= half
        material_id[mask] = 1
        fc[mask] = np.maximum(fc[mask], float(band.get("fc", 25.0)))
        reflectance[mask] = float(band.get("reflectance", 0.55))
        specular[mask] = float(band.get("specular", 0.25))

    density, cos2, sin2, block_mask, fractures = generate_dfn(
        u, v, w, spacing, lab_cfg.get("cleats", []), rng)

    labels, n_lab = label(~block_mask)
    min_cells = max(500, int(0.005 * nu * nv * nw))
    block_id = np.full(shape, -1, dtype=int)
    next_id = 0
    for lab in range(1, n_lab + 1):
        m = labels == lab
        if m.sum() >= min_cells:
            block_id[m] = next_id
            next_id += 1
    block_id[block_mask] = -1

    weaken = gaussian_filter(density.astype(float), (1.5, 1.5, 1.0), mode="reflect")
    fc -= 2.5 * np.clip(weaken, 0.0, 1.0)
    fc *= 1.0 - float(vcfg.get("moisture_strength_drop", 0.10)) * moisture
    fc = np.clip(fc, 6.0, 30.0)
    reflectance *= 1.0 - float(
        vcfg.get("moisture_reflectance_drop", 0.30)) * moisture
    reflectance = np.clip(reflectance, 0.02, 0.95)
    specular = np.clip(specular, 0.0, 1.0)
    reflectance[density > 0] = 0.03
    specular[density > 0] = 0.0
    removed = np.zeros(shape, dtype=bool)

    return SeamVolume(
        u=np.asarray(u), v=np.asarray(v), w=w, spacing=spacing,
        fc=fc, layer_id=layer_id, material_id=material_id,
        cleat_density=density, cleat_cos2=cos2, cleat_sin2=sin2,
        block_id=block_id, reflectance=reflectance, specular=specular,
        removed=removed, moisture=moisture, layer_moisture=layer_moisture,
        fractures=fractures,
    )


class VolumeSampler:
    """在煤壁当前深度 h 处采样三维体，更新表面字段。"""

    def __init__(self, volume: SeamVolume):
        self.vol = volume

    def update(self, wall, mask=None) -> None:
        """重采样表面。已初始化的表面可提供变动格掩码。"""
        f: WallField = wall.field
        vol = self.vol
        if mask is None:
            rows, cols = np.ogrid[:len(f.u), :len(f.v)]
            depth, through = f.h, f.through
        else:
            rows, cols = np.nonzero(mask)
            depth = f.h[rows, cols]
            through = depth >= f.h0[rows, cols] + f.thickness
        iw = np.clip((depth / vol.spacing).astype(int), 0, len(vol.w) - 1)
        index = (rows, cols, iw)
        removed = vol.removed[index] | through
        f.layer_boundaries = None
        fields = (
            ("fc", 0.0), ("layer_id", -1), ("cleat_density", 0.0),
            ("cleat_cos2", 0.0), ("cleat_sin2", 0.0), ("block_id", -2),
            ("material_id", -1), ("reflectance", 0.0), ("specular", 0.0), ("moisture", 0.0),
        )
        samples = [(name, np.where(removed, empty, getattr(vol, name)[index]))
                   for name, empty in fields]
        samples.extend((("block_state", removed.astype(int)), ("active", ~removed)))
        if f.fresh_surface is None:
            f.fresh_surface = np.zeros_like(f.h, dtype=float)
        if mask is None:
            for name, values in samples:
                setattr(f, name, values)
            f.fresh_surface[removed] = 0.0
        else:
            for name, values in samples:
                getattr(f, name)[rows, cols] = values
            f.fresh_surface[rows[removed], cols[removed]] = 0.0
