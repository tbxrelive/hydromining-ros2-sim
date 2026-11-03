"""实验接口的最小契约（鸭子类型即可，不做强制继承）。

Env 与 Gazebo 适配器实现 reset/step；决策策略实现 decide。实验脚本只依赖
这些方法，不区分 L0/L1/L2/真实仿真。
"""
from typing import Any, NamedTuple, Protocol, Sequence


class Env(Protocol):
    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple: ...

    def step(self, action) -> tuple: ...

    def close(self) -> None: ...


class Policy(Protocol):
    def reset_episode(self) -> None: ...

    def decide(self, *args: Any, **kwargs: Any) -> dict: ...


class DwellViewpoint(NamedTuple):
    """带停留时间的视点：（位姿, 停留时间）。

    pose: 视点位姿。约定为 (4, 4) 齐次变换矩阵，或 (位置(3), 四元数(4))；
        具体表示由实现方与调用方约定，接口不做强制。
    dwell_time_s: 在该视点的停留时间（秒）。停留越长，多帧积累越多，
        用于水雾中的噪声平均（见 E3v2 计划 3.2 节"动态水雾"）。
    """

    pose: Any
    dwell_time_s: float


class ViewPlanner(Protocol):
    """视点规划器接口（E3v2 计划第 7 节；E4.pre 只定义接口，不实现规划算法）。

    输入
    ----
    decision_map: 判决信息图。逐格的判决模糊度，例如 |δ − d_req|/σ 等。
        信息量只统计会改变达标判决的格（判决导向）。
    degradation: 退化与干扰估计。背景干扰等级/能见度、水雾状态（喷射中、
        停喷后时间）、光照（正常/昏暗）等在线可观测特征。
    arm_state: 机械臂当前状态（关节位姿、TCP 位姿等）。
    budget: 剩余预算（时间或观测次数，单位由调用方约定）。

    输出（二者之一）
    ------------------
    1. 单个视点：下一个视点位姿；
    2. 一串（位姿, 停留时间）：即 DwellViewpoint 序列，按执行顺序排列。

    与 TRACE 式遍历方法的区别（计划第 7 节）
    ----------------------------------------
    TRACE（arXiv 2608.02304）把主动重建表述为遍历覆盖问题：直接优化连续轨迹，
    轨迹在各区域的停留时间与信息量成正比；信息图由地图不确定性在线计算；
    已看过的区域按视野覆盖打折扣；轨迹满足动力学约束。它优化的是重建质量。
    本课题优化的是达标判决：信息量只计算会改变判决的格；并考虑自身喷射引起的
    动态水雾（水雾中多停留即多帧积累，故输出含停留时间）。
    可借用的两点：停留时间；视野覆盖打折（与序贯判决增益更新相同）。
    可选的"TRACE 式基线"（用本课题的判决信息图做遍历覆盖）属 E4.6，
    在 E4.3 完成后再决定；复用其开源代码前须检查许可证。
    """

    def plan(
        self,
        decision_map: Any,
        degradation: Any,
        arm_state: Any,
        budget: float,
    ) -> Any | Sequence[DwellViewpoint]: ...
