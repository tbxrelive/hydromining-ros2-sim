"""感知配置与资源边界；阈值为待验收工程值，不宣称实测标定。"""
from dataclasses import dataclass, fields

import numpy as np

# 非数值字段：不参与有限性与正数校验。
_TEXT_FIELDS = ('sensors', 'filter_mode', 'assessment_mode', 'sigma_source',
                'model_variance_mode')
_FLAG_FIELDS = ('calibrated',)
# g() 权重字段：允许 0（如 lidar_w_light 默认 0），仍要求非负。
_GAIN_WEIGHTS = ('camera_w_drop', 'camera_w_false', 'camera_w_light', 'camera_w_spray',
                 'lidar_w_drop', 'lidar_w_false', 'lidar_w_light', 'lidar_w_spray')


@dataclass(frozen=True)
class PerceptionConfig:
    """算法参数集中定义，ROS 适配层与离线实验共用同一份配置。"""

    extent: float = 0.5
    resolution: float = 0.01
    diameter: float = 0.2
    required_depth: float = 0.02
    required_fraction: float = 0.9
    confidence_k: float = 1.645
    reference_padding: float = 0.05
    noise_scale: float = 1.0
    systematic_sigma: float = 0.0015
    registration_sigma: float = 0.001
    minimum_observations: int = 2
    maximum_sigma: float = 0.01
    temporal_support: int = 2
    temporal_k: float = 3.5
    temporal_noise_floor: float = 0.003
    foreground_gap: float = 0.015
    maximum_skew_s: float = 0.6
    stationary_translation: float = 0.002
    stationary_rotation: float = 0.01
    coal_density: float = 1400.
    external_retreat: float = 0.01
    maximum_frames_per_view: int = 30
    maximum_views: int = 8
    # ---- 阶段 3 新增：消融开关与 σ 校准（默认值保持改动前行为） ----
    # 使用哪些传感器：depth 对应 RGB-D 相机；'both' 为默认，与原管线一致。
    sensors: str = 'both'
    # 滤波模式：temporal 为默认跨帧时序滤波；single_frame 为逐帧统计滤波基线；
    # none 为完全不做瞬态剔除（E3.2 消融）。
    filter_mode: str = 'temporal'
    # 判决模式：sigma 用置信下界 δ−kσ（默认）；fixed 用固定阈值 δ≥required（E3.2 消融）。
    assessment_mode: str = 'sigma'
    # σ 校准系数（E3.0 拟合）：报告与判决使用 sigma_scale·σ。
    sigma_scale: float = 1.0
    # 报告字段：σ 是否已经过 E3.0 独立验收。默认 False（改动前行为）。
    calibrated: bool = False
    # ---- E3-v2.1 新增：退化感知 σ 来源（5.D，D1–D3） ----
    # 'fixed'（默认）= σ_基础，改动前行为、旧结果逐位不变；
    # 'degradation' = σ_基础 × g(可观测特征)，见 perception/degradation.py。
    sigma_source: str = 'fixed'
    # g() 权重（每传感器恰好 4 个，默认取 configs/interference_levels.yaml 的
    # degradation_gain 初值；LiDAR 无成像通道，w_light=0）。非负保证 g 单调不减。
    camera_w_drop: float = 1.5
    camera_w_false: float = 1.5
    camera_w_light: float = 1.0
    camera_w_spray: float = 0.5
    lidar_w_drop: float = 1.5
    lidar_w_false: float = 1.5
    lidar_w_light: float = 0.0
    lidar_w_spray: float = 0.3
    # 模型不确定性语义（E3-v2.1，代理 C 诊断 2）：
    # 'legacy'（默认）= 逐格残差方差直接记入 model_variance（含测量噪声，旧结果
    # 逐位不变）；'noise_aware' = 只记残差方差中超出测量方差的部分，消除
    # "点多→残差≈噪声→σ 被抬过 maximum_sigma→有效格对丢点率反向敏感"的伪象。
    model_variance_mode: str = 'legacy'

    def __post_init__(self):
        if self.sensors not in ('camera', 'lidar', 'both'):
            raise ValueError('sensors must be camera, lidar or both')
        if self.filter_mode not in ('temporal', 'single_frame', 'none'):
            raise ValueError('filter_mode must be temporal, single_frame or none')
        if self.assessment_mode not in ('sigma', 'fixed'):
            raise ValueError('assessment_mode must be sigma or fixed')
        if self.sigma_source not in ('fixed', 'degradation'):
            raise ValueError('sigma_source must be fixed or degradation')
        if self.model_variance_mode not in ('legacy', 'noise_aware'):
            raise ValueError('model_variance_mode must be legacy or noise_aware')
        if not isinstance(self.calibrated, bool):
            raise ValueError('calibrated must be a boolean')
        numeric = [field for field in fields(self)
                   if field.name not in _TEXT_FIELDS + _FLAG_FIELDS]
        values = [getattr(self, field.name) for field in numeric]
        if not np.isfinite(values).all():
            raise ValueError('perception parameters must be finite')
        nonnegative = ('noise_scale', 'registration_sigma') + _GAIN_WEIGHTS
        for field in numeric:
            value = getattr(self, field.name)
            if value < 0 or (value == 0 and field.name not in nonnegative):
                raise ValueError(f'{field.name} must be positive')
        if (self.diameter > self.extent or self.required_fraction > 1 or
                not 0.002 <= self.resolution <= 0.02 or
                self.extent / self.resolution > 150 or
                not np.isclose(round(self.extent / self.resolution) * self.resolution, self.extent)):
            raise ValueError('invalid region or bounded map dimensions')
        for name in ('minimum_observations', 'temporal_support',
                     'maximum_frames_per_view', 'maximum_views'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f'{name} must be an integer')
        if self.maximum_frames_per_view > 30 or self.maximum_views > 8:
            raise ValueError('observation storage exceeds resource budget')

    @classmethod
    def from_dict(cls, values):
        """拒绝拼错字段，避免配置悄悄退回默认值。"""
        allowed = {field.name for field in fields(cls)}
        if not isinstance(values, dict) or set(values) - allowed:
            raise ValueError('unknown perception configuration field')
        return cls(**values)
