"""水射流连续冲蚀模型，长度用 m、压力及强度用 MPa。"""

from dataclasses import dataclass

import numpy as np

D_MIN_MM = 2.28  # ln(0.00404 d - 0.00921) 的定义域下限


def jet_hydraulics(p_mpa, d_m, cv=0.95, cd=0.9, rho=1000.0):
    """基本物理关系：返回射流速度 v0 (m/s)、流量 Q (m^3/s)、水力功率 (W)。"""
    p = np.asarray(p_mpa, float) * 1e6
    v0 = cv * np.sqrt(2 * p / rho)
    q = cd * np.pi * d_m**2 / 4 * np.sqrt(2 * p / rho)
    return v0, q, p * q


def eq64_depth_mm(d_mm, p_mpa, x_over_d, fc_mpa):
    """报告式 (6-4)。d: mm；P: MPa；x_over_d: 靶距除以喷嘴直径；fc: MPa。

    仅供报告对照。x_over_d=400 表示 400 个喷嘴直径（d=3 mm 时为 1.2 m）。
    返回 (深度 mm, 有效标志)。超出定义域的位置深度为 nan，有效标志为 False。
    """
    d, p, x_over_d, fc = np.broadcast_arrays(*(np.asarray(a, float) for a in (d_mm, p_mpa, x_over_d, fc_mpa)))
    small = d < 4
    b = p + np.where(small, 0.02015 * np.exp(1.09173 * d) - 6.64999,
                     380.18742 * np.exp(-1.41647 * d) - 6.37829)
    inner = 0.00404 * d - 0.00921
    valid = ((d > D_MIN_MM) & (inner > 0) & (b > 0) & (fc > 0)
             & np.isfinite(x_over_d) & (x_over_d >= 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (2.2798 * d - 9.5662 - np.log(inner) * np.log(b)
             - (0.00209 * d + 0.00181) * (x_over_d - 400))
        depth = 6.875 * a + 207.47 * fc ** -0.63 - 109.09
    return np.where(valid, depth, np.nan), valid


def footprint(r, radius):
    """径向足迹权重：中心为 1，r >= radius 为 0。"""
    xi = np.clip(np.asarray(r) / radius, 0.0, 1.0)
    return (1.0 - xi**2) ** 2


@dataclass
class Kernel:
    """cfg 为 wall_lab.yaml 中的 kernel 段。"""

    cfg: dict

    def dry_rate(self, d_m, p_mpa, standoff_m, fc_mpa):
        """返回无水垫的轴心退缩速率 (m/s) 和有效标志。"""
        c = self.cfg
        d, pressure, distance, strength = np.broadcast_arrays(
            *(np.asarray(a, float) for a in (d_m, p_mpa, standoff_m, fc_mpa)))
        f = strength / 10.0
        threshold = c["critical_k_mpa"] * f
        valid = (np.isfinite(d) & np.isfinite(pressure) & np.isfinite(distance)
                 & np.isfinite(f) & (d > 0.0) & (distance >= 0.0) & (f > 0.0)
                 & (pressure > threshold) & (c["ref_p_mpa"] > threshold))
        f_safe = np.where(valid, f, c["ref_f"])
        pressure_factor = np.where(valid, pressure - threshold, 0.0)
        pressure_factor /= np.where(valid, c["ref_p_mpa"] - threshold, 1.0)
        range_factor = self.range_factor(np.where(valid, distance, 0.0))
        dry = (c["rate_m_per_s"] * pressure_factor ** c["pressure_exponent"]
               * (c["ref_f"] / f_safe) ** c["hardness_exponent"]
               * (np.where(valid, d, 0.0) / (c["ref_d_mm"] / 1000.0))
               * range_factor)
        return dry, valid

    def range_factor(self, standoff_m):
        """近靶距为平滑核心段，远靶距按幂律衰减。"""
        c = self.cfg
        return 1.0 / (1.0 + (np.asarray(standoff_m) / c["range_core_m"]) ** c["range_exponent"])

    def cushion_factor(self, water_m):
        """水垫层厚度 (m) 到相对冲蚀速率的映射。"""
        c = self.cfg
        excess = np.maximum(np.asarray(water_m) - c["cushion_critical_mm"] / 1000.0, 0.0)
        return self._cushion_attenuation(excess / (c["cushion_scale_mm"] / 1000.0),
                                         c["cushion_exponent"])

    @staticmethod
    def _cushion_attenuation(excess_over_scale, exponent):
        return 1.0 / (1.0 + excess_over_scale ** exponent)

    def advance(self, h, dry_rate, dt):
        """按中点法推进，调用端传入已乘足迹、入射角等修正的速率。"""
        c = self.cfg
        dt = np.maximum(dt, 0.0)
        steps = max(1, int(np.ceil(np.max(dt) / c["max_step_s"])))
        opt_m = c["cushion_opt_mm"] / 1000.0
        kappa = c["cushion_kappa"]
        h, dose = np.broadcast_arrays(h, dry_rate * dt)
        dry_result = np.array(h + dose)
        # G=1 的格在整个时间段内速率恒定，无需逐子步推进。
        critical_m = c["cushion_critical_mm"] / 1000.0
        wet = (kappa * np.maximum(np.maximum(h, dry_result) - opt_m, 0.0) > critical_m) & (dose != 0.0)
        if not np.any(wet):
            return dry_result

        wet_h = np.asarray(h[wet], dtype=dry_result.dtype)
        dry_dh = dose[wet] / steps
        half_dh = 0.5 * dry_dh
        waterline = opt_m + critical_m / kappa
        scale = kappa / (c["cushion_scale_mm"] / 1000.0)
        exponent = c["cushion_exponent"]
        attenuation = self._cushion_attenuation
        for _ in range(steps):
            excess = np.maximum((wet_h - waterline) * scale, 0.0)
            midpoint = wet_h + half_dh * attenuation(excess, exponent)
            excess_mid = np.maximum((midpoint - waterline) * scale, 0.0)
            wet_h += dry_dh * attenuation(excess_mid, exponent)
        dry_result[wet] = wet_h
        return dry_result

    def footprint_radius(self, d_m, standoff_m=None):
        """采用书 p46 射流扩散式，按假设的坑径/射流直径比放大。"""
        d = np.asarray(d_m, float)
        distance = 0.0 if standoff_m is None else np.maximum(np.asarray(standoff_m), 0.0)
        diameter = self.cfg["jet_spread_slope"] * distance + d
        return 0.5 * self.cfg["crater_diameter_ratio"] * diameter
