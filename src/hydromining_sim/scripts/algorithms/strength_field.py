"""非均质煤体强度场接口（E3-v2 修订计划 3.3 节，阶段 5 的 E2.2 前哨）。

默认**不启用**：L0 与 Level Set 的破煤路径在 `strength_field=None` 时与当前
结果逐位一致。启用后 R_c 乘以空间强度场（对数正态起伏 + 相关长度 + 硬块/
夹矸），用于阶段 5 的"强度未知、非均质煤体"实验。语义为**破煤速率乘子**：
>1 破得更快（煤更软），<1 更难破（如夹矸）。

场定义（局部墙面坐标，u,v 沿墙、z 指向观察者）：
    multiplier(x) = exp(σ_f · g(x)) · Π(1 − 硬块掩码 + 硬块强度·硬块掩码)
g(x) 为若干随机 Fourier 模叠加，截断到 0 附近（近似对数正态），相关长度由
波数尺度给出；同一种子必得同一场。硬块为轴对齐盒，strength 为该处的破煤
速率乘子（>1 更软、破得更快；<1 更硬、更难破）。
"""
import numpy as np


class StrengthField:
    """确定性的空间强度乘子场；调用 `field(points)` 返回逐点乘子。"""

    def __init__(self, seed=0, correlation_length=.15, sigma=.3, modes=24,
                 inclusions=(), location=(0., 0.)):
        """Args:
            seed: 非负整数根种子。
            correlation_length: 相关长度（m），越大起伏越平缓。
            sigma: 对数正态起伏的标准差（0 表示均质）。
            modes: Fourier 模数。
            inclusions: 硬块列表，每项 (u0, v0, half_u, half_v, strength)，
                strength 为破煤速率乘子（>1 更软、破得更快；<1 更硬、更难破）。
            location: 场的平移（便于不同墙面对齐）。
        """
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if not np.isfinite(correlation_length) or correlation_length <= 0:
            raise ValueError('correlation_length must be finite and positive')
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError('sigma must be finite and nonnegative')
        if isinstance(modes, bool) or not isinstance(modes, (int, np.integer)) or modes < 1:
            raise ValueError('modes must be a positive integer')
        self.sigma_ = float(sigma)
        self.location_ = np.asarray(location, float)
        rng = np.random.default_rng(seed)
        k_max = 2.*np.pi/float(correlation_length)
        angles = rng.uniform(0., 2.*np.pi, modes)
        magnitudes = k_max*rng.uniform(.25, 1., modes)
        self.waves_ = np.stack((magnitudes*np.cos(angles),
                                magnitudes*np.sin(angles)), axis=1)
        self.phases_ = rng.uniform(0., 2.*np.pi, modes)
        self.amplitudes_ = rng.normal(size=modes)/np.sqrt(modes)
        self.inclusions_ = []
        for item in inclusions:
            if len(item) != 5:
                raise ValueError('each inclusion must be (u0, v0, half_u, half_v, strength)')
            u0, v0, half_u, half_v, strength = item
            if half_u <= 0 or half_v <= 0 or strength <= 0 or not np.isfinite(strength):
                raise ValueError('invalid inclusion geometry or strength')
            self.inclusions_.append((float(u0), float(v0), float(half_u),
                                     float(half_v), float(strength)))

    def _smooth(self, uv):
        """标准化到单位方差的 Fourier 叠加（截断到 ±3 防止极端值）。"""
        phase = np.einsum('ni,mi->nm', uv, self.waves_)
        values = (np.cos(phase + self.phases_[None, :]) *
                  self.amplitudes_[None, :]).sum(axis=1)
        return np.clip(values, -3., 3.)

    def __call__(self, points):
        """points: (..., 3) 或 (..., 2) 的局部坐标；返回同形状前缀的乘子。"""
        points = np.asarray(points, float)
        shape = points.shape[:-1]
        uv = points.reshape(-1, points.shape[-1])[:, :2] - self.location_
        multiplier = np.exp(self.sigma_*self._smooth(uv)) \
            if self.sigma_ > 0 else np.ones(len(uv))
        for u0, v0, half_u, half_v, strength in self.inclusions_:
            inside = ((np.abs(uv[:, 0]-u0) <= half_u) &
                      (np.abs(uv[:, 1]-v0) <= half_v))
            multiplier = np.where(inside, multiplier*strength, multiplier)
        return multiplier.reshape(shape)
