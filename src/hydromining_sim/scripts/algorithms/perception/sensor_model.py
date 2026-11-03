"""传感器误差与煤矿环境退化模型（软件层，未经实测标定）。

规格来源（2026-10-27 核对公开规格书）：
- 深度相机取 Intel RealSense D435 级：Depth Quality 规范给出 RMS 误差 <= 2% Z
  （2 m 内、80% ROI），时间噪声 <= 1% Z。立体深度误差随 Z^2 增长，故取
  sigma = K_DEPTH * z^2，K_DEPTH=0.01 1/m 在 2 m 处恰为 2% Z，属规格上限。
- LiDAR 原取 Velodyne VLP-16 级（旧默认路径保留），v2 起改为 Livox Mid-70 级
  近距非重复扫描固态 LiDAR，见下方"传感器模型 v2"一节。
环境退化（粉尘/水雾）使用 Koschmieder 关系 beta = 3.912 / V，往返透过率
T = exp(-2 beta r)。丢点概率、噪声放大、近距散射假点的形式均为工程假设，
BACKSCATTER_GAIN 无实测依据，只用于压力测试，不得当作已标定参数。

传感器模型 v2（E3-v2 修订计划 3.1 / 3.2 节，2026-11-03）：
- 相机新增低光照退化（噪声放大 + 少量丢点）；D435 为红外主动双目，
  全暗环境深度仍可用，昏暗只按噪声放大建模，不夸大为失效。
- LiDAR 改为 Mid-70 级非重复扫描图案（软件层生成点，不再固定 16 线）。
- 新增动态水雾 WaterMist：β = β_背景 + β_水雾(x,t)，沿光线积分后并入
  degrade_ranges 的丢点/噪声放大/假回波规则。
- 新增在线退化特征与 σ_有效 = σ_基础 × g(特征)。
参数依据见 docs/文献/E2.6_传感器退化依据.md（E2.6a）：规格参数置信度高，
低光照与水雾数值均为"工程取值/工程推算"，不得写成文献标定；g() 权重为
初值，正式值由 E3.0 在验证集拟合。已知局限：镜头附着水滴不建模；
粉尘与水雾共用散射通道；煤在 905 nm 的反射率未检索到。
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import erf

K_DEPTH = 0.01
SIGMA_LIDAR = 0.03
BACKSCATTER_GAIN = 0.3
NOISE_AMPLIFY_CAP = 10.0
VALID, DROPPED, FALSE_RETURN, INVALID = 0, 1, 2, 3

ENV_PRESETS = {'clean': np.inf, 'dim_dust_light': 8.0,
               'dim_dust_heavy': 3.0, 'dim_dust_extreme': 1.5}


def depth_sigma(z, scale=1.0):
    """深度相机 1 sigma（m），随距离平方增长。"""
    _validate_scale(scale)
    if np.any(~np.isfinite(z)) or np.any(np.asarray(z) < 0):
        raise ValueError('depth must be finite and nonnegative')
    return scale * K_DEPTH * np.asarray(z, dtype=float) ** 2


def lidar_sigma(r, scale=1.0):
    """LiDAR 1 sigma（m），取规格典型精度作常数。"""
    _validate_scale(scale)
    if np.any(~np.isfinite(r)) or np.any(np.asarray(r) < 0):
        raise ValueError('range must be finite and nonnegative')
    return scale * SIGMA_LIDAR * np.ones_like(np.asarray(r, dtype=float))


def _validate_scale(scale):
    """拒绝会导致负方差或非有限噪声的参数。"""
    if not np.isscalar(scale) or not np.isfinite(scale) or scale < 0:
        raise ValueError('noise scale must be finite and nonnegative')


def extinction(visibility):
    """消光系数 beta（1/m）；能见度无穷大时为 0。"""
    if not visibility > 0:
        raise ValueError('visibility must be positive')
    return 0.0 if np.isinf(visibility) else 3.912 / visibility


def transmittance(r, visibility):
    """往返透过率。"""
    if np.any(~np.isfinite(r)) or np.any(np.asarray(r) < 0):
        raise ValueError('range must be finite and nonnegative')
    return np.exp(-2.0 * extinction(visibility) * np.asarray(r, dtype=float))


def degrade_ranges(ranges, sigma, visibility, rng, r_min=0.1, mist_od=None,
                   drop_extra=0.0, false_return_gain=1.0):
    """对逐射线距离施加环境退化。

    Args:
        ranges: 干净距离（m），NaN 表示本来无回波。
        sigma: 与 ranges 同形的 1 sigma（m）。
        visibility: 能见度（m），np.inf 表示洁净。
        rng: numpy Generator，保证可复现。
        mist_od: 可选逐光线水雾光学厚度（单程 ∫beta_mist ds，v2 新增）；
            总透过率 T = exp(-2(beta·r + od))，None 时与旧模型逐位一致。
        drop_extra: 环境丢点之外的额外丢点概率（低光照立体匹配失败等，v2 新增）。
        false_return_gain: 假回波率折减系数（双回波末次回波等，v2 新增）。
    Returns:
        (退化后距离, 标签)；原本无效的回波标记为 INVALID，不计作环境丢点。
    """
    r = np.asarray(ranges, dtype=float).copy()
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), r.shape)
    if not np.isfinite(r_min) or r_min <= 0:
        raise ValueError('r_min must be finite and positive')
    if np.any(~np.isfinite(sig)) or np.any(sig < 0):
        raise ValueError('sigma must be finite and nonnegative')
    if not 0 <= drop_extra < 1:
        raise ValueError('drop_extra must be in [0, 1)')
    if not np.isscalar(false_return_gain) or not np.isfinite(false_return_gain) \
            or false_return_gain < 0:
        raise ValueError('false_return_gain must be finite and nonnegative')
    od = None
    if mist_od is not None:
        od = np.broadcast_to(np.asarray(mist_od, dtype=float), r.shape)
        if np.any(~np.isfinite(od)) or np.any(od < 0):
            raise ValueError('mist_od must be finite and nonnegative')
        # 全零光学厚度按"无水雾"处理，保证幅值 0 时与旧路径逐位一致。
        if not bool(np.any(od > 0)):
            od = None
    labels = np.full(r.shape, VALID, dtype=np.int8)
    beta = extinction(visibility)
    has = np.isfinite(r) & (r >= r_min)
    original = np.where(has, r, 0.0)
    labels[~has] = INVALID
    r[~has] = np.nan
    if od is None:
        t = np.where(has, np.exp(-2.0 * beta * np.where(has, r, 0.0)), 1.0)
    else:
        t = np.where(has, np.exp(-2.0 * (beta * np.where(has, r, 0.0) + od)), 1.0)
    amplify = np.minimum(1.0 / np.sqrt(np.maximum(t, 1e-12)), NOISE_AMPLIFY_CAP)
    r[has] += rng.normal(0.0, 1.0, has.sum()) * (sig * amplify)[has]
    drop = has & (rng.random(r.shape) > t)
    r[drop] = np.nan
    labels[drop] = DROPPED
    if drop_extra > 0:
        extra = has & ~drop & (rng.random(r.shape) < drop_extra)
        r[extra] = np.nan
        labels[extra] = DROPPED
    if beta > 0 or (od is not None and bool(np.any(od > 0))):
        # 假回波率按光程总光学厚度计；位置采样在无雾时退化为旧的 beta 公式。
        if od is None:
            p_false = BACKSCATTER_GAIN * (1.0 - np.exp(-beta * original))
            p_false = p_false * false_return_gain
        else:
            optical = beta * original + od
            p_false = BACKSCATTER_GAIN * (1.0 - np.exp(-optical)) * false_return_gain
        false = has & ~drop & (rng.random(r.shape) < p_false)
        if false.any():
            upper = original[false]
            u = rng.random(false.sum())
            if od is None:
                span = 1.0 - np.exp(-beta * np.maximum(upper - r_min, 0.0))
                r[false] = r_min - np.log(1.0 - u * span) / beta
            else:
                # 沿光程的平均消光：beta + od/r，等效均匀消光做位置采样。
                rate = (beta * upper + od[false]) / upper
                span = 1.0 - np.exp(-rate * np.maximum(upper - r_min, 0.0))
                r[false] = r_min - np.log(1.0 - u * span) / rate
            labels[false] = FALSE_RETURN
    below_minimum = has & np.isfinite(r) & (r < r_min)
    r[below_minimum] = np.nan
    labels[below_minimum] = DROPPED
    return r, labels


# ====================== 传感器模型 v2（E3-v2 3.1 / 3.2） ======================

# v2 配置文件路径（与 configs/interference_levels.yaml 的新增小节对应）。
V2_CONFIG_PATH = Path(__file__).resolve().parents[5] / 'configs' / 'interference_levels.yaml'

# 近距假回波判定阈值（m）：短于该距离的假回波视为雾帘/近距鬼影。
NEAR_FALSE_RANGE_M = 0.5


@dataclass(frozen=True)
class CameraLighting:
    """相机光照条件；只影响相机，LiDAR 为主动测距不受光照影响。

    brightness/contrast 为相对正常光照的成像质量比例；noise_gain 是深度噪声
    放大系数 g_light；drop_extra 是立体匹配失败的额外丢点概率。
    依据 E2.6a 第一/第四节：昏暗 = 正常照度 1/10，g_light = sqrt(10) ≈ 3.2
    （光子散粒噪声推算，工程取值），D435 主动红外投射器使全暗下深度仍可用，
    只按噪声放大 + 少量丢点建模，不夸大为失效。
    """
    brightness: float = 1.0
    contrast: float = 1.0
    noise_gain: float = 1.0
    drop_extra: float = 0.0

    def __post_init__(self):
        for name in ('brightness', 'contrast', 'noise_gain', 'drop_extra'):
            value = getattr(self, name)
            if not np.isscalar(value) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.noise_gain < 1.0:
            raise ValueError('noise_gain must be >= 1')
        if not self.drop_extra < 1.0:
            raise ValueError('drop_extra must be in [0, 1)')


# 光照档：正常 / 昏暗（数值为工程取值，见 E2.6a 第四节）。
# 昏暗时深度图对比度基本保持（红外投射器提供纹理），主要退化是亮度下降。
LIGHTING_PRESETS = {
    'normal': CameraLighting(brightness=1.0, contrast=1.0,
                             noise_gain=1.0, drop_extra=0.0),
    'dim': CameraLighting(brightness=0.1, contrast=1.0,
                          noise_gain=3.2, drop_extra=0.02),
}


def resolve_lighting(lighting):
    """把 'normal'/'dim' 名称或 CameraLighting 实例统一为 CameraLighting。"""
    if isinstance(lighting, CameraLighting):
        return lighting
    if isinstance(lighting, str) and lighting in LIGHTING_PRESETS:
        return LIGHTING_PRESETS[lighting]
    raise ValueError(f'unknown lighting: {lighting!r}')


@dataclass(frozen=True)
class DegradationParams:
    """σ_有效 = σ_基础 × g(特征) 的权重；每个传感器恰好 4 个参数。

    g = 1 + w_drop·丢点率 + w_false·近距假回波率
        + w_light·(1 − (亮度+对比度)/2) + w_spray·喷雾因子。
    权重非负，g 对各退化特征单调不减。当前为工程初值（占位），
    正式值由 E3.0 在验证集拟合（计划 3.1 节）。
    """
    w_drop: float = 1.5
    w_false: float = 1.5
    w_light: float = 1.0
    w_spray: float = 0.5

    def __post_init__(self):
        for name in ('w_drop', 'w_false', 'w_light', 'w_spray'):
            value = getattr(self, name)
            if not np.isscalar(value) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')


# 相机与 LiDAR 的 g() 权重初值（工程初值，E3.0 拟合前不得当作标定结果）。
# LiDAR 的 w_light = 0：光照因素只影响相机（计划 3.1 节）。
DEGRADATION_PARAMS = {
    'camera': DegradationParams(w_drop=1.5, w_false=1.5, w_light=1.0, w_spray=0.5),
    'lidar': DegradationParams(w_drop=1.5, w_false=1.5, w_light=0.0, w_spray=0.3),
}


def frame_degradation_features(labels, ranges, brightness=1.0, contrast=1.0,
                               spray_active=False, t_off=np.inf,
                               near_range=NEAR_FALSE_RANGE_M, tau_decay=8.0):
    """每帧在线退化特征（只用可观测量，不含真值）。

    Args:
        labels: degrade_ranges 的逐射线标签。
        ranges: 退化后距离（m），用于判定近距假回波。
        brightness/contrast: 相机成像质量（见 camera_image_quality）；
            无相机侧信息的传感器传 1.0。
        spray_active: 当前是否在喷射。
        t_off: 停喷后经过时间（s）；喷射中或从未喷射传 np.inf。
        near_range: 近距假回波判定阈值（m）。
        tau_decay: 喷雾因子的时间常数（s），与 MistParams.tau_decay 一致。
    Returns:
        dict：drop_rate、near_false_rate、brightness、contrast、spray_factor。
    """
    labels = np.asarray(labels)
    ranges = np.asarray(ranges, dtype=float)
    if labels.shape != ranges.shape:
        raise ValueError('labels and ranges must have the same shape')
    if not np.isscalar(brightness) or not np.isfinite(brightness) or brightness < 0:
        raise ValueError('brightness must be finite and nonnegative')
    if not np.isscalar(contrast) or not np.isfinite(contrast) or contrast < 0:
        raise ValueError('contrast must be finite and nonnegative')
    if not np.isfinite(near_range) or near_range <= 0:
        raise ValueError('near_range must be finite and positive')
    if not np.isfinite(tau_decay) or tau_decay <= 0:
        raise ValueError('tau_decay must be finite and positive')
    t_off = float(t_off)
    if np.isnan(t_off) or t_off < 0:
        raise ValueError('t_off must be nonnegative or np.inf')
    observed = labels != INVALID
    n_obs = max(int(np.count_nonzero(observed)), 1)  # 无可观测射线时速率记 0
    drop_rate = float(np.count_nonzero(labels == DROPPED)) / n_obs
    near_false = (labels == FALSE_RETURN) & (ranges < near_range)
    near_false_rate = float(np.count_nonzero(near_false)) / n_obs
    if spray_active:
        spray_factor = 1.0
    elif np.isfinite(t_off):
        spray_factor = float(np.exp(-t_off / tau_decay))
    else:
        spray_factor = 0.0
    return {'drop_rate': drop_rate, 'near_false_rate': near_false_rate,
            'brightness': float(brightness), 'contrast': float(contrast),
            'spray_factor': spray_factor}


def effective_sigma_gain(features, params):
    """σ_有效 = σ_基础 × g(特征)；g 对各退化特征单调不减（权重非负）。

    亮度/对比度以 max(0, 1 − (B+C)/2) 进入（B、C 截断到 [0, 1]）。
    """
    if not isinstance(params, DegradationParams):
        raise ValueError('params must be a DegradationParams')
    required = ('drop_rate', 'near_false_rate', 'brightness', 'contrast',
                'spray_factor')
    missing = [key for key in required if key not in features]
    if missing:
        raise ValueError(f'missing features: {missing}')
    d = float(features['drop_rate'])
    f = float(features['near_false_rate'])
    b = float(features['brightness'])
    c = float(features['contrast'])
    s = float(features['spray_factor'])
    if any(not np.isfinite(v) for v in (d, f, b, c, s)):
        raise ValueError('features must be finite')
    if not 0.0 <= d <= 1.0 or not 0.0 <= f <= 1.0 or not 0.0 <= s <= 1.0:
        raise ValueError('drop_rate/near_false_rate/spray_factor must be in [0, 1]')
    dark = max(0.0, 1.0 - 0.5 * (np.clip(b, 0.0, 1.0) + np.clip(c, 0.0, 1.0)))
    return float(1.0 + params.w_drop * d + params.w_false * f
                 + params.w_light * dark + params.w_spray * s)


def camera_image_quality(lighting, mean_transmittance, contrast_gain=1.0):
    """水雾/粉尘后的成像质量（雾帘机理的工程简化，E2.6a 第一节第 4 条）。

    亮度 B' = B_light·T̄，对比度 C' = C_light·T̄^contrast_gain（C'≈C·T+C_fog
    中的加性雾幕项并入指数，未做常数项建模）。contrast_gain 为 E2.6b
    敏感性旋钮（基准 1.0，范围 0.5/1.0/2.0，工程取值）。
    """
    lighting = resolve_lighting(lighting)
    t = float(mean_transmittance)
    if not np.isfinite(t) or not 0.0 <= t <= 1.0:
        raise ValueError('mean_transmittance must be in [0, 1]')
    if not np.isscalar(contrast_gain) or not np.isfinite(contrast_gain) \
            or contrast_gain < 0:
        raise ValueError('contrast_gain must be finite and nonnegative')
    return (float(lighting.brightness * t),
            float(lighting.contrast * t ** contrast_gain))


# Livox Mid-70 级规格（E2.6a 第二节，官方规格，置信度高）。
MID70_FOV_DEG = 70.4          # 圆形视场（°）
MID70_POINT_RATE_HZ = 100000  # 单回波点频（点/s）
MID70_SIGMA_M = 0.03          # 测距 1σ（m）；30% 反射率规格值，煤反射率未知（乐观）
MID70_MIN_RANGE_M = 0.05      # 最小探测距离（m），0.05–0.2 m 精度不保证
# 非重复扫描（Rosette 花瓣形）图案参数：官方无扫描曲线，以下为工程取值，
# 仅保证"圆形视场 + 中心比边缘更密"这两条规格特性。
MID70_ROSE_K = 2.5            # 花瓣角频率
MID70_ROSE_P = 1.0            # 花瓣径向指数（越大越集中于中心）
MID70_REV_PERIOD_S = 0.1      # 图案旋转周期（s）


def mid70_directions(n_points=None, duration_s=1.0,
                     point_rate_hz=MID70_POINT_RATE_HZ,
                     fov_deg=MID70_FOV_DEG, rose_k=MID70_ROSE_K,
                     rose_p=MID70_ROSE_P, rev_period_s=MID70_REV_PERIOD_S):
    """Mid-70 级非重复扫描（Rosette）的单位方向点迹，+X 为视轴。

    图案：相位 t（rad）随时间匀速推进，方位角 phi = t，
    径向 rho = |cos(rose_k·t)|^rose_p，极角 alpha = rho·fov/2（圆形视场）。
    rho 在 0 附近取值密集（径向分布为 arcsin 型），中心密度高于均匀分布，
    与规格的"中心更密"一致。生成完全确定：同参数必得同点迹。
    """
    if not np.isscalar(point_rate_hz) or not np.isfinite(point_rate_hz) \
            or point_rate_hz <= 0:
        raise ValueError('point_rate_hz must be finite and positive')
    if not np.isscalar(duration_s) or not np.isfinite(duration_s) or duration_s < 0:
        raise ValueError('duration_s must be finite and nonnegative')
    if not 0.0 < fov_deg < 180.0:
        raise ValueError('fov_deg must be in (0, 180)')
    if not np.isfinite(rose_k) or rose_k <= 0:
        raise ValueError('rose_k must be finite and positive')
    if not np.isfinite(rose_p) or rose_p <= 0:
        raise ValueError('rose_p must be finite and positive')
    if not np.isfinite(rev_period_s) or rev_period_s <= 0:
        raise ValueError('rev_period_s must be finite and positive')
    if n_points is None:
        n_points = int(round(float(duration_s) * float(point_rate_hz)))
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)) \
            or n_points < 1:
        raise ValueError('n_points must be a positive integer')
    omega = 2.0 * np.pi / rev_period_s
    t = np.arange(int(n_points)) * (omega / float(point_rate_hz))
    rho = np.abs(np.cos(rose_k * t)) ** rose_p
    alpha = rho * np.radians(fov_deg) / 2.0
    directions = np.stack((np.cos(alpha),
                           np.sin(alpha) * np.cos(t),
                           np.sin(alpha) * np.sin(t)), axis=-1)
    return directions.astype(float)


@dataclass(frozen=True)
class MistParams:
    """动态水雾参数（E2.6a 第三节）。

    beta_peak/tau_build/tau_decay/s_l/s_n 为工程取值/工程推算（E2.6b 敏感性）；
    sigma_f/growth/jet_weight/frame_dt/grid_spacing 为结构参数的工程取值；
    d_ve_m 为雾滴体积中位径（信息性，未进入模型数值）。
    """
    beta_peak: float = 0.1      # 雾团峰值消光（1/m），工程推算 LWC/d_ve 量级
    s_l: float = 0.3            # 横向尺度（m），工程取值
    s_n: float = 0.15           # 法向尺度（m），工程取值
    tau_build: float = 1.5      # 喷射中幅值建立时间常数（s），工程取值
    tau_decay: float = 8.0      # 停喷后衰减时间常数（s），工程推算（沉降）
    tau_c: float = 0.5          # 起伏 AR(1) 相关时间（s），工程取值
    sigma_f: float = 0.3        # 对数正态起伏 std（无量纲），工程取值
    growth: float = 0.5         # 雾团沿射流方向随喷射时间的增长（m/s），工程取值
    jet_weight: float = 0.3     # 沿射流方向分量的权重，工程取值
    frame_dt: float = 1.0       # 帧间隔（s），AR(1) 时间推进用
    grid_spacing: float = 0.15  # 起伏粗网格间距（m），工程取值
    d_ve_m: float = 50e-6       # 雾滴体积中位径（m），工程取值（信息性）

    def __post_init__(self):
        for name in ('beta_peak', 's_l', 's_n', 'tau_build', 'tau_decay',
                     'tau_c', 'sigma_f', 'growth', 'jet_weight', 'frame_dt',
                     'grid_spacing', 'd_ve_m'):
            value = getattr(self, name)
            if not np.isscalar(value) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('s_l', 's_n', 'tau_build', 'tau_decay', 'tau_c',
                     'frame_dt', 'grid_spacing'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')


def _orthonormal_frame(axis):
    """给定非零轴向量，返回 (3, 3) 正交基（列为基向量，首列为归一化轴）。"""
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError('axis must be a finite 3-vector')
    norm = np.linalg.norm(axis)
    if norm == 0.0:
        raise ValueError('axis must be nonzero')
    a = axis / norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    p1 = np.cross(a, ref)
    p1 = p1 / np.linalg.norm(p1)
    p2 = np.cross(a, p1)
    return np.stack((a, p1, p2), axis=1)


def gaussian_line_integral(origins, directions, ranges, center, axes, stds):
    """各向异性高斯雾团沿光线的解析线积分（erf 闭式，计划 3.2 节 ④）。

    计算 I = ∫_0^L exp(−½ Σ_i ((x(s)−c)·u_i / σ_i)²) ds，x(s) = o + s·d。
    令 o' = o − c、a = Σ(d·u_i)²/σ_i²、b = Σ(d·u_i)(o'·u_i)/σ_i²、
    c0 = Σ(o'·u_i)²/σ_i²，则
    I = exp(½(b²/a − c0))·sqrt(π/(2a))·[erf((aL+b)/sqrt(2a)) − erf(b/sqrt(2a))]。
    Args:
        origins/directions: (N, 3) 射线原点与方向（方向会归一化）。
        ranges: (N,) 积分上限 L（沿单位方向的距离，m）；NaN 记 0。
        center: (3,) 雾团中心。
        axes: (3, 3) 正交基（列向量）。
        stds: (3,) 各基向量上的高斯标准差（均 > 0）。
    Returns:
        (N,) 非负积分值。
    """
    o = np.asarray(origins, dtype=float).reshape(-1, 3)
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    length = np.asarray(ranges, dtype=float).reshape(-1)
    center = np.asarray(center, dtype=float)
    axes = np.asarray(axes, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if o.shape != d.shape or o.shape[0] != length.shape[0]:
        raise ValueError('origins/directions/ranges shapes do not match')
    if center.shape != (3,) or axes.shape != (3, 3) or stds.shape != (3,):
        raise ValueError('center/axes/stds shapes do not match')
    if not np.isfinite(o).all() or not np.isfinite(d).all() \
            or not np.isfinite(center).all() or not np.isfinite(axes).all():
        raise ValueError('origins/directions/center/axes must be finite')
    if not np.isfinite(stds).all() or np.any(stds <= 0):
        raise ValueError('stds must be finite and positive')
    length = np.where(np.isnan(length), 0.0, length)
    if np.any(~np.isfinite(length)) or np.any(length < 0):
        raise ValueError('ranges must be nonnegative (NaN allowed)')
    norm = np.linalg.norm(d, axis=1)
    if np.any(norm == 0.0):
        raise ValueError('directions must be nonzero')
    d = d / norm[:, None]
    shift = o - center
    comp_d = d @ axes           # (N, 3) 方向在各基轴上的投影
    comp_o = shift @ axes       # (N, 3) 原点偏移在各基轴上的投影
    inv_var = 1.0 / stds ** 2
    a = np.sum(comp_d ** 2 * inv_var, axis=1)
    b = np.sum(comp_d * comp_o * inv_var, axis=1)
    c0 = np.sum(comp_o ** 2 * inv_var, axis=1)
    root = np.sqrt(2.0 * a)
    integral = (np.exp(0.5 * (b ** 2 / a - c0)) * np.sqrt(np.pi / (2.0 * a))
                * (erf((a * length + b) / root) - erf(b / root)))
    return np.maximum(integral, 0.0)


class WaterMist:
    """动态水雾场：各向异性高斯雾团 + 沿射流方向分量 + 粗网格对数正态起伏。

    beta_mist(x, t) = beta_peak·A(t)·shape(x)·f(格(x), t)：
    - shape 为雾团（中心在冲击点沿法向偏移 s_n 处，横向 s_l、法向 s_n）与
      射流分量（沿 jet_dir，延展 s_l + growth·t_on）的加权和；
    - A(t) 见 amplitude()；f 为粗网格（grid_spacing）上的对数正态 AR(1)
      起伏，相关时间 tau_c，种子由 (seed, 帧序号, 格) 派生，可复现。
    光学厚度 od = ∫ beta_mist ds 沿光线用 erf 解析解积分（gaussian_line_integral），
    再并入 degrade_ranges 的丢点/噪声放大/假回波规则。
    局限（E2.6a 第六节）：镜头附着水滴不建模；粉尘与水雾共用散射通道。
    """

    def __init__(self, impact, normal, jet_dir=None, params=None, seed=0):
        """Args:
        impact: (3,) 射流冲击点。
        normal: (3,) 墙面法向（指向传感器侧，雾团沿它偏移 s_n）。
        jet_dir: 可选 (3,) 射流方向（喷嘴指向冲击点）；None 时不建射流分量。
        params: MistParams（默认值为 E2.6a 工程取值）。
        seed: 非负整数，起伏随机流的根种子。
        """
        impact = np.asarray(impact, dtype=float)
        if impact.shape != (3,) or not np.isfinite(impact).all():
            raise ValueError('impact must be a finite 3-vector')
        frame_n = _orthonormal_frame(normal)
        self.params_ = MistParams() if params is None else params
        if not isinstance(self.params_, MistParams):
            raise ValueError('params must be a MistParams')
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        self.impact_ = impact.copy()
        self.normal_frame_ = frame_n
        # 雾团中心：冲击点沿墙法向偏移一个法向尺度（计划 3.2 节 ①）。
        self.center_ = impact + self.params_.s_n * frame_n[:, 0]
        self.jet_frame_ = None if jet_dir is None else _orthonormal_frame(jet_dir)
        self.seed_ = int(seed)
        self.frame_ = 0
        self._cell_state = {}

    def amplitude(self, t_on, t_off=None):
        """雾团幅值 A(t)（计划 3.2 节 ②）。

        喷射中 A = 1 − exp(−t_on/tau_build)（t_off=None）；
        停喷后 A = A_stop·exp(−t_off/tau_decay)，t_off=0 时与停喷瞬间连续。
        """
        t_on = float(t_on)
        if not np.isfinite(t_on) or t_on < 0:
            raise ValueError('t_on must be finite and nonnegative')
        a_stop = 1.0 - np.exp(-t_on / self.params_.tau_build)
        if t_off is None:
            return float(a_stop)
        t_off = float(t_off)
        if np.isnan(t_off) or t_off < 0:
            raise ValueError('t_off must be nonnegative or np.inf')
        return float(a_stop * np.exp(-t_off / self.params_.tau_decay))

    def set_frame(self, frame):
        """设置查询帧序号；起伏场按 (seed, frame) 派生，任意访问顺序可复现。"""
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) \
                or frame < 0:
            raise ValueError('frame must be a nonnegative integer')
        self.frame_ = int(frame)

    def _innovation(self, cell, frame):
        """(种子, 帧, 格) 派生的标准正态新息；与调用顺序无关。"""
        digest = hashlib.sha256(
            f'{self.seed_}/mist/{frame}/{cell[0]}/{cell[1]}/{cell[2]}'
            .encode('utf-8')).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:16], 'little'))
        return float(rng.standard_normal())

    def _cell_value(self, cell):
        """格上的 AR(1) 值 z(frame_)，由缓存状态增量推进（O(Δ帧)）。

        帧序号回退时从头重放，保证任意访问顺序都可复现。
        """
        rho = np.exp(-self.params_.frame_dt / self.params_.tau_c)
        cached = self._cell_state.get(cell)
        if cached is not None and cached[0] == self.frame_:
            return cached[1]
        if cached is not None and cached[0] < self.frame_:
            z = cached[1]
            start = cached[0]
        else:
            z = self._innovation(cell, 0)
            start = 0
        for step in range(start + 1, self.frame_ + 1):
            z = rho * z + np.sqrt(1.0 - rho * rho) * self._innovation(cell, step)
        self._cell_state[cell] = (self.frame_, z)
        return z

    def _fluctuation(self, points):
        """粗网格对数正态起伏 f = exp(sigma_f·z − sigma_f²/2)。

        同一粗网格格子只需算一次 AR(1) 值，按格去重后向量化回填。
        """
        cells = np.floor(np.asarray(points, dtype=float)
                         / self.params_.grid_spacing).astype(np.int64)
        unique, inverse = np.unique(cells, axis=0, return_inverse=True)
        values = np.empty(len(unique))
        for index, cell in enumerate(unique):
            z = self._cell_value((int(cell[0]), int(cell[1]), int(cell[2])))
            values[index] = np.exp(self.params_.sigma_f * z
                                   - 0.5 * self.params_.sigma_f ** 2)
        return values[inverse]

    def _shape_integral(self, origins, directions, ranges, t_on):
        """shape 沿光线的积分：雾团高斯 + jet_weight·射流高斯。"""
        total = gaussian_line_integral(origins, directions, ranges,
                                       self.center_, self.normal_frame_,
                                       (self.params_.s_n, self.params_.s_l,
                                        self.params_.s_l))
        if self.jet_frame_ is not None:
            # 射流分量延展随喷射时间增长（计划 3.2 节 ①，工程取值）。
            s_jet = self.params_.s_l + self.params_.growth * float(t_on)
            jet = gaussian_line_integral(origins, directions, ranges,
                                         self.impact_, self.jet_frame_,
                                         (s_jet, self.params_.s_l,
                                          self.params_.s_l))
            total = total + self.params_.jet_weight * jet
        return total

    def optical_depth(self, origins, directions, ranges, amplitude=1.0, t_on=0.0):
        """逐光线的水雾单程光学厚度 od = ∫ beta_mist ds。

        Args:
            origins/directions: (N, 3) 射线原点与方向（自动归一化）。
            ranges: (N,) 积分上限（沿单位方向的距离，m）；NaN 记 0。
            amplitude: 雾团幅值 A(t)，见 amplitude()。
            t_on: 已喷射时长（s），决定射流分量的延展。
        Returns:
            (N,) 非负光学厚度；与 degrade_ranges 的 mist_od 约定一致
            （总透过率 T = exp(−2(beta·r + od))）。
        """
        o = np.asarray(origins, dtype=float).reshape(-1, 3)
        d = np.asarray(directions, dtype=float).reshape(-1, 3)
        length = np.asarray(ranges, dtype=float).reshape(-1)
        if o.shape != d.shape or o.shape[0] != length.shape[0]:
            raise ValueError('origins/directions/ranges shapes do not match')
        if not np.isscalar(amplitude) or not np.isfinite(amplitude) \
                or not 0.0 <= amplitude <= 1.0:
            raise ValueError('amplitude must be in [0, 1]')
        if not np.isscalar(t_on) or not np.isfinite(t_on) or t_on < 0:
            raise ValueError('t_on must be finite and nonnegative')
        # 无回波（inf/NaN）射线不参与积分，按 0 处理。
        length = np.where(np.isfinite(length), length, 0.0)
        if np.any(length < 0):
            raise ValueError('ranges must be nonnegative')
        if amplitude == 0.0 or self.params_.beta_peak == 0.0:
            return np.zeros(len(o))
        norm = np.linalg.norm(d, axis=1)
        if np.any(norm == 0.0):
            raise ValueError('directions must be nonzero')
        unit = d / norm[:, None]
        shape_integral = self._shape_integral(o, unit, length, t_on)
        # 起伏：沿光线取 4 个采样点，按 shape 加权平均（粗网格近似，工程取值）。
        weights = np.zeros((len(o), 4))
        fluct = np.zeros((len(o), 4))
        for index, fraction in enumerate((0.15, 0.38, 0.62, 0.85)):
            sample = o + unit * (fraction * length)[:, None]
            weights[:, index] = self._point_shape(sample, t_on)
            fluct[:, index] = self._fluctuation(sample)
        weight_sum = weights.sum(axis=1)
        mean_fluct = np.where(weight_sum > 1e-12,
                              (weights * fluct).sum(axis=1)
                              / np.maximum(weight_sum, 1e-12), 1.0)
        od = (self.params_.beta_peak * float(amplitude)
              * shape_integral * mean_fluct)
        return np.maximum(od, 0.0)

    def _point_shape(self, points, t_on):
        """shape 在离散点上的取值（雾团 + 射流分量），用于起伏加权。"""
        def gaussian(values, frame, stds):
            comp = (np.asarray(points, float) - values) @ frame
            return np.exp(-0.5 * np.sum((comp / stds) ** 2, axis=1))

        total = gaussian(self.center_, self.normal_frame_,
                         (self.params_.s_n, self.params_.s_l, self.params_.s_l))
        if self.jet_frame_ is not None:
            s_jet = self.params_.s_l + self.params_.growth * float(t_on)
            total = total + self.params_.jet_weight * gaussian(
                self.impact_, self.jet_frame_,
                (s_jet, self.params_.s_l, self.params_.s_l))
        return total


def load_v2_config(path=None):
    """读取 interference_levels.yaml 的 v2 小节（光照/退化权重/扫描/水雾）。

    默认读 V2_CONFIG_PATH；返回原始 dict，供参数核对与实验脚本使用。
    """
    import yaml  # 延迟导入：算法库核心路径不依赖 PyYAML。

    path = V2_CONFIG_PATH if path is None else Path(path)
    with open(path, 'r', encoding='utf-8') as stream:
        data = yaml.safe_load(stream)
    return data
