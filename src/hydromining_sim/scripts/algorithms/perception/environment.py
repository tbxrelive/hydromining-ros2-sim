"""对录制快照施加离线环境退化，不读取真值或依赖 ROS。"""
import hashlib

import numpy as np

from .frames import apply_range_measurements, backproject_depth
from .sensor_model import (
    DEGRADATION_PARAMS, DROPPED, FALSE_RETURN, INVALID, VALID, WaterMist,
    camera_image_quality, degrade_ranges, depth_sigma, effective_sigma_gain,
    extinction, frame_degradation_features, lidar_sigma, resolve_lighting)


def sensor_rng(seed, snapshot, sensor):
    """按快照和传感器派生随机流；跨工况共用随机数，不受遍历顺序影响。"""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    digest = hashlib.sha256(f'{seed}/{snapshot}/{sensor}'.encode('utf-8')).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], 'little'))


def _split_mist(mist):
    """把 mist 参数规整为 (mist_depth, mist_lidar)；单个 WaterMist 表示两传感器共系。"""
    if mist is None:
        return None, None
    if isinstance(mist, WaterMist):
        return mist, mist
    if isinstance(mist, (tuple, list)) and len(mist) == 2:
        for item in mist:
            if item is not None and not isinstance(item, WaterMist):
                raise ValueError('mist entries must be WaterMist or None')
        return mist[0], mist[1]
    raise ValueError('mist must be WaterMist, (mist_depth, mist_lidar) or None')


def _sensor_mist_od(mist, points, ranges, amplitude, t_on):
    """传感器系内的水雾光学厚度；points 为命中点，射线原点在传感器原点。"""
    if mist is None:
        return None
    ranges = np.asarray(ranges, dtype=float)
    points = np.asarray(points, dtype=float)
    flat_r = ranges.reshape(-1)
    flat_p = points.reshape(-1, 3)
    od = np.zeros(flat_r.shape)
    ok = np.isfinite(flat_r) & (flat_r > 0)
    if ok.any():
        p = flat_p[ok]
        rr = flat_r[ok]
        od[ok] = mist.optical_depth(np.zeros_like(p), p / rr[:, None], rr,
                                    amplitude=amplitude, t_on=t_on)
    return od.reshape(ranges.shape)


def degrade_snapshot(depth, intrinsics, lidar, visibility, noise_scale,
                     depth_rng, lidar_rng, r_min=0.1, *, lighting='normal',
                     mist=None, mist_amplitude=1.0, mist_t_on=0.0,
                     spray_active=False, t_off=np.inf,
                     lidar_false_return_gain=1.0, contrast_gain=1.0):
    """沿各自传感器射线退化，返回观测和独立的评估标签。

    相机深度为 +X 轴向距离；消光按斜距计算。轴向 sigma 必须先转换为
    斜距 sigma，最后再转回轴向深度，避免边缘像素的不确定性单位混用。
    此模型不模拟 RGB 昏暗、原生粒子或传感器系统偏差。

    v2 新增关键词参数（默认值下与旧版本逐位一致）：
    - lighting: 光照档（'normal'/'dim' 或 CameraLighting），只影响相机；
    - mist: WaterMist（两传感器共系）或 (mist_depth, mist_lidar) 二元组，
      雾团定义在对应传感器坐标系内（射线原点在传感器原点）；
    - mist_amplitude / mist_t_on: 雾团幅值 A(t) 与已喷时长（见 WaterMist）；
    - spray_active / t_off: 喷射状态与停喷后时间，供在线退化特征使用；
    - lidar_false_return_gain: 双回波假回波折减（Mid-70 配置传 0.3）；
    - contrast_gain: 雾帘对比度指数（E2.6b 敏感性旋钮，基准 1.0）。

    返回 dict 追加 v2 键：depth_features / lidar_features（逐帧在线退化
    特征）与 depth_sigma_gain / lidar_sigma_gain（σ_有效 = σ_基础 × g(特征)
    的增益，供下游 1/σ² 融合改 σ 来源；本函数不把它乘进合成噪声）。
    """
    depth = np.asarray(depth, dtype=float)
    lidar = np.asarray(lidar, dtype=float)
    if lidar.ndim != 2 or lidar.shape[1] != 3:
        raise ValueError('lidar must have shape (N, 3)')
    lighting = resolve_lighting(lighting)
    mist_depth, mist_lidar = _split_mist(mist)
    camera = backproject_depth(depth, intrinsics)
    camera_range = np.linalg.norm(camera, axis=-1)
    valid = np.isfinite(camera_range)
    ratio = np.ones(depth.shape)
    np.divide(camera_range, depth, out=ratio, where=valid)
    sigma = depth_sigma(np.where(valid, depth, 0.0), noise_scale) * ratio
    if lighting.noise_gain != 1.0:
        sigma = sigma * lighting.noise_gain
    depth_od = _sensor_mist_od(mist_depth, camera, camera_range,
                               mist_amplitude, mist_t_on)
    degraded_range, depth_labels = degrade_ranges(
        camera_range, sigma, visibility, depth_rng, r_min,
        mist_od=depth_od, drop_extra=lighting.drop_extra)
    degraded_depth = degraded_range / ratio
    lidar_range = np.linalg.norm(lidar, axis=-1)
    sigma = lidar_sigma(np.where(np.isfinite(lidar_range), lidar_range, 0.0),
                        noise_scale)
    lidar_od = _sensor_mist_od(mist_lidar, lidar, lidar_range,
                               mist_amplitude, mist_t_on)
    degraded_lidar_range, lidar_labels = degrade_ranges(
        lidar_range, sigma, visibility, lidar_rng, r_min,
        mist_od=lidar_od, false_return_gain=lidar_false_return_gain)
    degraded_lidar = apply_range_measurements(lidar, degraded_lidar_range)
    # 在线退化特征与 σ 增益（计划 3.1 节）；相机侧亮度/对比度由光照档与
    # 平均单程透过率推出，LiDAR 无成像通道传 1.0。
    beta = extinction(visibility)
    if valid.any():
        rr = camera_range[valid]
        od_row = depth_od[valid] if depth_od is not None else 0.0
        t_mean = float(np.mean(np.exp(-(beta * rr + od_row))))
    else:
        t_mean = 1.0
    brightness, contrast = camera_image_quality(lighting, t_mean, contrast_gain)
    depth_features = frame_degradation_features(
        depth_labels, degraded_range, brightness, contrast,
        spray_active, t_off)
    lidar_features = frame_degradation_features(
        lidar_labels, degraded_lidar_range, 1.0, 1.0, spray_active, t_off)
    return {
        'depth': degraded_depth,
        'lidar_local': degraded_lidar,
        'depth_labels': depth_labels,
        'lidar_labels': lidar_labels,
        'depth_features': depth_features,
        'lidar_features': lidar_features,
        'depth_sigma_gain': effective_sigma_gain(
            depth_features, DEGRADATION_PARAMS['camera']),
        'lidar_sigma_gain': effective_sigma_gain(
            lidar_features, DEGRADATION_PARAMS['lidar']),
    }


def label_counts(labels):
    """统计全视场射线标签，不将假回波当成可靠表面观测。"""
    return {name: int(np.count_nonzero(labels == value)) for name, value in (
        ('valid', VALID), ('dropped', DROPPED), ('false_return', FALSE_RETURN),
        ('invalid', INVALID))}
