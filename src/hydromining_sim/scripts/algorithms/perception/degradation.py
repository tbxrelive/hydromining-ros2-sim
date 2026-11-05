"""在线退化特征（D2）：只用单帧快照的可观测量，绝不读取仿真标签。

背景（E3-v2 补正 F1/F11）：旧 `frame_degradation_features` 依赖 degrade_ranges
的真值标签（DROPPED / FALSE_RETURN），真实系统分不出假回波与真回波。本模块
改为从快照数据本身计算特征：

- 丢点率：任务区内、按上一帧预期有回波而本帧无回波（NaN）的比例；
- 近距回波率：距离 < NEAR_FALSE_RANGE_M 的回波比例（不区分真假）；
- 亮度/对比度、喷射状态、停喷后时间：从快照 `meta` 元数据读取（由实验层
  写入，管线不访问仿真器内部）。

口径说明（写入论文局限）：
- "预期有回波"掩码 = 任务区内、同视点上一帧的有效回波（首帧取末帧）；
  快照序列按静止视点采集，射线索引跨帧固定，该口径不依赖方向几何。
- 近距回波率与丢点率共用同一分母（任务区内预期有回波的射线数），
  与旧 `frame_degradation_features` 的 n_obs 约定一致。
- 相机亮度/对比度由 `camera_image_quality` 给出（代替真实图像统计，
  仿真无 RGB 通道）；LiDAR 无成像通道，强制传 1.0。
"""
import numpy as np

from .frames import backproject_depth
from .sensor_model import (NEAR_FALSE_RANGE_M, DegradationParams,
                           effective_sigma_gain)

# 喷雾因子时间常数（s），与 MistParams.tau_decay / frame_degradation_features 一致。
SPRAY_TAU_DECAY = 8.0


def snapshot_ranges(snapshot, sensor):
    """单帧快照的斜距（m）；无回波为 NaN。相机按内参反投影，LiDAR 取点范数。"""
    if sensor == 'depth':
        points = backproject_depth(snapshot['depth'], snapshot['K'])
        return np.linalg.norm(points, axis=-1)
    if sensor == 'lidar':
        points = np.asarray(snapshot['lidar_local'], float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('lidar must have shape (N, 3)')
        return np.linalg.norm(points, axis=-1)
    raise ValueError('unknown sensor')


def view_expected_masks(world, frame, radius):
    """同视点逐帧"预期有回波"掩码（丢点率/近距回波率的分母）。

    口径：任务区内、按上一帧有效回波预期的射线；首帧取同视点末帧。
    只用对齐后的世界点（可观测几何与回波），不读取仿真标签。单帧视点
    （len=1）时掩码退化为本帧任务区内有效回波，丢点率恒为 0。

    Args:
        world: 各帧对齐后的世界点数组列表（同视点同传感器，形状一致）。
        frame: 会话墙面坐标系（原点即任务中心）。
        radius: 任务圆半径（m，diameter/2）。
    Returns:
        布尔掩码列表，与 world 等长；True 表示该射线预期应有回波。
    """
    if not world:
        raise ValueError('world must contain at least one frame')
    frames = [np.asarray(points, float) for points in world]
    shape = frames[0].shape
    if any(points.shape != shape for points in frames):
        raise ValueError('frames of one viewpoint must share shape')
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('radius must be finite and positive')
    in_task = []
    for points in frames:
        valid = np.isfinite(points).all(axis=-1)
        local = frame.to_local(points)
        task = np.linalg.norm(local[..., :2], axis=-1) <= radius
        in_task.append(valid & task)
    # 以上一帧为预期源；首帧循环取末帧，使各帧丢点率口径一致。
    return [in_task[-1]] + in_task[:-1]


def observable_features(snapshot, sensor, expected, meta=None,
                        near_range=NEAR_FALSE_RANGE_M,
                        tau_decay=SPRAY_TAU_DECAY):
    """从单帧快照计算在线退化特征（只用可观测量，不读取仿真标签）。

    Args:
        snapshot: 快照字典；`meta` 键为实验层写入的元数据（可缺失，
            缺失时取中性默认：亮度/对比度 1.0、未喷射、t_off=inf）。
        sensor: 'depth' 或 'lidar'。
        expected: 本帧"预期有回波"掩码（见 view_expected_masks）。
        meta: 显式元数据；None 时读 `snapshot['meta']`。
        near_range: 近距回波判定阈值（m）。
        tau_decay: 喷雾因子时间常数（s）。
    Returns:
        dict：drop_rate、near_false_rate、brightness、contrast、spray_factor，
        键与 `frame_degradation_features` 一致，可直接喂 `effective_sigma_gain`。
    """
    ranges = snapshot_ranges(snapshot, sensor)
    expected = np.asarray(expected, bool)
    if expected.shape != ranges.shape:
        raise ValueError('expected mask shape must match ranges')
    if not np.isfinite(near_range) or near_range <= 0:
        raise ValueError('near_range must be finite and positive')
    if not np.isfinite(tau_decay) or tau_decay <= 0:
        raise ValueError('tau_decay must be finite and positive')
    observed = np.isfinite(ranges) & (ranges > 0)
    n = max(int(np.count_nonzero(expected)), 1)  # 无预期射线时速率记 0
    drop_rate = float(np.count_nonzero(expected & ~observed)) / n
    near = expected & observed & (ranges < near_range)
    near_false_rate = float(np.count_nonzero(near)) / n
    if meta is None:
        meta = snapshot.get('meta') or {}
    if sensor == 'depth':
        brightness = float(meta.get('brightness', 1.0))
        contrast = float(meta.get('contrast', 1.0))
    else:
        # LiDAR 无成像通道，光照特征不影响（与 environment.degrade_snapshot 一致）。
        brightness = contrast = 1.0
    if (not np.isfinite(brightness) or brightness < 0 or
            not np.isfinite(contrast) or contrast < 0):
        raise ValueError('brightness and contrast must be finite and nonnegative')
    spray_active = bool(meta.get('spray_active', False))
    t_off = float(meta.get('t_off', np.inf))
    if np.isnan(t_off) or t_off < 0:
        raise ValueError('t_off must be nonnegative or np.inf')
    if spray_active:
        spray_factor = 1.0
    elif np.isfinite(t_off):
        spray_factor = float(np.exp(-t_off / tau_decay))
    else:
        spray_factor = 0.0
    return {'drop_rate': drop_rate, 'near_false_rate': near_false_rate,
            'brightness': brightness, 'contrast': contrast,
            'spray_factor': spray_factor}


def degradation_params(config, sensor):
    """从 PerceptionConfig 的权重字段构造 DegradationParams（每传感器 4 个）。"""
    if sensor == 'depth':
        return DegradationParams(config.camera_w_drop, config.camera_w_false,
                                 config.camera_w_light, config.camera_w_spray)
    if sensor == 'lidar':
        return DegradationParams(config.lidar_w_drop, config.lidar_w_false,
                                 config.lidar_w_light, config.lidar_w_spray)
    raise ValueError('unknown sensor')


def sigma_gains(snapshots, sensor, aligned, frame, radius, params,
                near_range=NEAR_FALSE_RANGE_M, tau_decay=SPRAY_TAU_DECAY):
    """逐帧 σ 增益 g(特征)；特征只来自单帧快照、同视点可观测回波与元数据。

    Args:
        snapshots: 同视点逐帧快照列表。
        aligned: `alignment.aligned_sensor` 逐帧结果（取其世界点构造预期掩码）。
        frame/radius: 会话墙面坐标系与任务圆半径（m）。
        params: DegradationParams（见 degradation_params）。
    Returns:
        (F,) 增益数组；σ_有效 = σ_基础 × g。
    """
    if len(snapshots) != len(aligned):
        raise ValueError('snapshots and aligned must have equal lengths')
    if not isinstance(params, DegradationParams):
        raise ValueError('params must be a DegradationParams')
    expected = view_expected_masks([item[0] for item in aligned], frame, radius)
    gains = [effective_sigma_gain(
        observable_features(snapshot, sensor, expected[index],
                            near_range=near_range, tau_decay=tau_decay), params)
        for index, snapshot in enumerate(snapshots)]
    return np.asarray(gains, float)
