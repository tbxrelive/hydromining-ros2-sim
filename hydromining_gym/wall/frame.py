"""煤壁坐标系：煤壁本地坐标 (u, v, w) 与世界坐标互转。

u：沿煤壁水平向右；v：沿煤壁向上（沿倾斜面）；w：垂直煤壁、指向机械臂一侧（外法向）。
倾角只在这里出现一次。
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WallFrame:
    origin: np.ndarray  # 煤壁中心点的世界坐标 (3,)
    dip_deg: float = 60.0  # 煤壁与水平面的夹角
    azimuth_deg: float = 0.0  # 煤壁"向上倾向"的水平方向，绕世界 z 轴；0 表示朝 +x 上升

    def __post_init__(self):
        object.__setattr__(self, "origin", np.asarray(self.origin, float))
        theta, az = np.radians(self.dip_deg), np.radians(self.azimuth_deg)
        a = np.array([np.cos(az), np.sin(az), 0.0])  # 水平上倾方向
        e_v = np.cos(theta) * a + np.sin(theta) * np.array([0.0, 0.0, 1.0])
        e_u = np.cross(e_v, np.array([0.0, 0.0, 1.0]))
        e_u /= np.linalg.norm(e_u)
        n = np.cross(e_u, e_v)  # 倾角 <90° 时，水平分量与上倾方向相反，指向机械臂
        object.__setattr__(self, "R", np.stack([e_u, e_v, n], axis=1))  # 列向量为本地轴

    @property
    def normal(self) -> np.ndarray:
        return self.R[:, 2]

    def to_world(self, local) -> np.ndarray:
        local = np.asarray(local, float)
        return local @ self.R.T + self.origin

    def to_local(self, world) -> np.ndarray:
        world = np.asarray(world, float)
        return (world - self.origin) @ self.R

    def dir_to_local(self, d) -> np.ndarray:
        return np.asarray(d, float) @ self.R

    def dir_to_world(self, d) -> np.ndarray:
        return np.asarray(d, float) @ self.R.T
