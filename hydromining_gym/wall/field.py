"""煤壁数据：初始表面 h0、已退缩深度 h、强度场 fc。

单位：长度 m，强度 MPa。w 方向为外法向；当前表面 w = h0 - h。
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class WallField:
    u: np.ndarray  # (nu,) 网格中心的 u 坐标
    v: np.ndarray  # (nv,)
    spacing: float
    h0: np.ndarray  # (nu, nv) 初始表面起伏
    fc: np.ndarray  # (nu, nv) 抗压强度，MPa；对智能体隐藏
    h: np.ndarray  # (nu, nv) 已退缩深度，真值；只给评价和奖励
    thickness: float  # 壁厚
    active: np.ndarray | None = None  # (nu, nv) 有效煤壁区域
    layer_id: np.ndarray | None = None  # (nu, nv) 分层编号
    layer_boundaries: np.ndarray | None = None  # (n_layers-1,) 分层边界 v 坐标
    cleat_density: np.ndarray | None = None  # (nu, nv) 割理密度/掩膜
    cleat_cos2: np.ndarray | None = None  # (nu, nv) 割理方向 cos(2θ) 加权
    cleat_sin2: np.ndarray | None = None  # (nu, nv) 割理方向 sin(2θ) 加权
    block_id: np.ndarray | None = None  # (nu, nv) 块体编号；-1 表示割理
    block_state: np.ndarray | None = None  # (nu, nv) 0=完整，1=已脱落
    reflectance: np.ndarray | None = None  # (nu, nv) 反射率 0..1
    specular: np.ndarray | None = None  # (nu, nv) 镜面反光强度 0..1
    moisture: np.ndarray | None = None  # (nu, nv) 煤体固有湿度 0..1
    fresh_surface: np.ndarray | None = None  # (nu, nv) 新暴露面标记 0/1
    material_id: np.ndarray | None = None  # (nu, nv) 0=煤，1=夹矸，2=岩石

    @property
    def surface(self) -> np.ndarray:
        return self.h0 - self.h

    @property
    def cell_area(self) -> float:
        return self.spacing**2

    def grid_uv(self) -> np.ndarray:
        uu, vv = np.meshgrid(self.u, self.v, indexing="ij")
        return np.stack([uu, vv], axis=-1)

    def points_local(self) -> np.ndarray:
        uv = self.grid_uv()
        return np.concatenate([uv, self.surface[..., None]], axis=-1)

    @property
    def depth_to_back(self):
        return self.h0 + self.thickness

    @property
    def through(self):
        return self.h >= self.depth_to_back

    def breakthrough(self) -> bool:
        return bool(self.through.any())
