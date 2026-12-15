"""自仿射表面：用频谱合成生成粗糙度，参数对应 Hurst 指数和相关长度。

参考 pySimFrac 的思路：白噪声 -> 频谱滤波 -> 逆变换 -> 归一化。
这里不依赖 pySimFrac，运行时只生成高度场。
"""

from __future__ import annotations

import numpy as np


def self_affine_surface(
    nu: int,
    nv: int,
    spacing: float,
    std: float,
    corr_u: float,
    corr_v: float,
    hurst: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """返回 (nu, nv) 的零均值、标准差为 std 的自仿射表面，单位 m。"""
    z = rng.standard_normal((nu, nv))
    ku = np.fft.fftfreq(nu, d=spacing)
    kv = np.fft.fftfreq(nv, d=spacing)
    KU, KV = np.meshgrid(ku, kv, indexing="ij")
    # 用相关长度归一化波数，再用 Hurst 指数控制频谱斜率
    k2 = (KU * corr_u) ** 2 + (KV * corr_v) ** 2
    filt = (1.0 + k2) ** (-(hurst + 1.0) / 2.0)
    z = np.fft.ifft2(np.fft.fft2(z) * filt).real
    z -= z.mean()
    z /= z.std() + 1e-12
    return z * std


def rough_surface(nu, nv, spacing, cfg, rng):
    """粗糙度 + 大尺度起伏。cfg 为 wall_lab.yaml 的 lab.roughness 段。"""
    h = self_affine_surface(
        nu, nv, spacing,
        float(cfg.get("std", 0.006)),
        float(cfg.get("corr_u", 0.04)),
        float(cfg.get("corr_v", 0.08)),
        float(cfg.get("hurst", 0.75)),
        rng,
    )
    h += self_affine_surface(
        nu, nv, spacing,
        float(cfg.get("macro_std", 0.008)),
        float(cfg.get("macro_corr", 0.30)),
        float(cfg.get("macro_corr", 0.30)),
        float(cfg.get("macro_hurst", 0.9)),
        rng,
    )
    return h
