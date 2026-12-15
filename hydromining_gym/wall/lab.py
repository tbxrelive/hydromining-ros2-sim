"""实验室煤壁：宏观几何 + 粗糙度 + 层理/割理 + 分层强度。

输出仍是 CoalWall，但 field 里多了 active、layer_id、cleat_density、block_id。
"""

from __future__ import annotations

import numpy as np

from .coal_wall import CoalWall
from .field import WallField
from .roughness import rough_surface
from .structure import CleatSet, generate_structure


def make_lab_field(cfg: dict, seed: int = 0) -> WallField:
    fcfg = cfg["field"]
    spacing = float(fcfg["spacing"])
    width, height = float(fcfg["width"]), float(fcfg["height"])
    nu, nv = round(width / spacing), round(height / spacing)
    u = (np.arange(nu) + 0.5) * spacing - width / 2
    v = (np.arange(nv) + 0.5) * spacing - height / 2
    uu, vv = np.meshgrid(u, v, indexing="ij")

    rng = np.random.default_rng(seed)
    lab = cfg.get("lab", {})

    h0 = rough_surface(nu, nv, spacing, lab.get("roughness", {}), rng)

    cav = lab.get("cavity", {})
    if cav:
        depth = float(cav.get("depth", 0.02))
        sigma = float(cav.get("sigma", 0.08))
        cu = float(u.min() + 0.30 * width)
        cv = float(v.min() + 0.25 * height)
        h0 -= depth * np.exp(-((uu - cu) ** 2 + (vv - cv) ** 2) / (2 * sigma**2))

    sets = [CleatSet(**s) for s in lab.get("cleats", [])]
    struct = generate_structure(
        u, v, spacing, sets, lab.get("layers", {}), rng,
        interlayers=lab.get("interlayers", []),
        moisture=lab.get("moisture"),
    )

    h = np.zeros((nu, nv))
    active = np.ones((nu, nv), dtype=bool)
    return WallField(
        u=u, v=v, spacing=spacing, h0=h0,
        fc=struct["fc"], h=h,
        thickness=float(fcfg["thickness"]),
        active=active,
        layer_id=struct["layer_id"],
        layer_boundaries=struct["layer_boundaries"],
        cleat_density=struct["cleat_density"],
        cleat_cos2=struct["cleat_cos2"],
        cleat_sin2=struct["cleat_sin2"],
        block_id=struct["block_id"],
        block_state=np.zeros((nu, nv), dtype=int),
        reflectance=struct["reflectance"],
        specular=struct["specular"],
        moisture=np.zeros((nu, nv)),
        fresh_surface=np.zeros((nu, nv)),
        material_id=struct["material_id"],
    )


def make_lab_wall(cfg: dict, seed: int | None = None) -> CoalWall:
    """用同一配置生成复杂煤壁、三维材料场和破坏模型。"""
    return CoalWall(cfg, seed=seed)
