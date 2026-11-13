#!/usr/bin/env python3
"""用公开钻孔数据生成煤壁：真实厚度作高度与起伏，Perlin 补局部粗糙度。

数据来源见 `data/external/coal_seam/README.md`。用法：

    python scripts/build_measured_coal_wall.py --seed 0 --width 3.0 --output ...

生成的水密网格可直接被 `CoalWallGenerator` 的下游流程使用（同样的 OBJ 导出）。
默认尺寸沿用现有 3 m × 3 m，`--height-from-thickness` 用真实平均厚度 4.18 m。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/external/coal_seam'

# 真实煤层统计量（由 boreholes.npy 复算，见 README）
MEAN_THICKNESS_M = 4.18
THICKNESS_CV = .259


def load_boreholes():
    path = DATA/'boreholes.npy'
    if not path.exists():
        raise SystemExit(f'缺钻孔数据 {path}；先按 README 下载原始表并解析')
    return np.load(path)


def thickness_window(boreholes, window_m=3.0, corner=0):
    """取一个真实厚度窗口，返回 (window_m × window_m) 的标准化起伏场 [-1,1]。

    corner 选窗口在数据集中的位置（0 = 左下角，1 = 右上角），用于取不同
    地层条件；窗口超出范围时夹到边界内。
    """
    xy = boreholes[:, :2] - boreholes[:, :2].min(axis=0)
    thick = boreholes[:, 4]
    span = xy.max(axis=0)
    if window_m > min(span):
        raise ValueError(f'窗口 {window_m} m 超过数据范围 {span.round(1).tolist()} m')
    offset = np.clip(np.asarray(corner, float)*np.maximum(span-window_m, 0), 0,
                     np.maximum(span-window_m, 0))
    rbf = RBFInterpolator(xy, thick, kernel='thin_plate_spline', smoothing=1.0)
    grid = np.linspace(0., window_m, 61)
    gx, gy = np.meshgrid(grid, grid, indexing='ij')
    field = rbf(np.column_stack([gx.ravel(), gy.ravel()]) + offset).reshape(gx.shape)
    # 标准化到单位标准差，再夹到 ±2 防止极端插值
    normalized = (field-field.mean())/(field.std()+1e-9)
    return np.clip(normalized/2., -1., 1.)


def fractal_noise(shape, seed, scales=(6, 12, 24, 48)):
    """多尺度高斯随机场：低频大起伏 + 高频细节，标准差归一化到 1。"""
    from scipy.ndimage import zoom, gaussian_filter
    rng = np.random.default_rng(seed)
    out = np.zeros(shape)
    for s in scales:
        if s > min(shape)*2:
            continue
        coarse = rng.normal(size=(s, s))
        up = zoom(coarse, (shape[0]/s, shape[1]/s), order=3)
        up = up[:shape[0], :shape[1]]
        if up.shape != shape:
            pad = [(0, shape[i]-up.shape[i]) for i in range(2)]
            up = np.pad(up, pad, mode='reflect')
        out += up/(np.std(up)+1e-9)
    return out/(np.std(out)+1e-9)


def measured_surface(width, height, resolution, roughness, seed, window_m=3.0,
                     corner=(.5, .5), use_thickness_height=False):
    """合成高度图：真实厚度起伏（低频）+ Perlin（高频）。

    真实钻孔间距 5.3 m，在 0.72 m 作业窗口内厚度几乎不变，所以它只提供
    低频项；高频粗糙度仍由 Perlin 给，两者相加时低频幅度按真实 CV 缩放。
    """
    nx = resolution
    ny = max(1, int(round(resolution*height/width)))
    # 低频：真实厚度起伏，按真实变异系数缩放到粗糙度尺度
    low = thickness_window(load_boreholes(), window_m=window_m, corner=corner)
    from scipy.ndimage import zoom
    low_resized = zoom(low, (ny/low.shape[0], nx/low.shape[1]), order=1)
    # 真实厚度起伏（宏观地质，3 m 尺度）映射到 ±0.15 m 表面起伏；
    # 毫米级粗糙度仍由高频项给。厚度 CV=26% 是相对整个煤层厚度的，
    # 不能直接当表面粗糙度用——那会放大到 0.7 m。
    thickness_amplitude = .15
    # 高频：多尺度高斯随机场（不用 perlin_numpy，避免它对形状整除的要求）
    perlin = fractal_noise((ny, nx), seed)
    height_map = thickness_amplitude*low_resized + .05*perlin
    return height_map


def build(width=3.0, height=None, thickness=.4, resolution=100, roughness=.15,
          seed=42, window_m=3.0, corner=(.5, .5)):
    """返回 (vertices, faces) 的闭合煤壁网格。"""
    if height is None:
        height = MEAN_THICKNESS_M
    nx = resolution
    ny = max(1, int(round(resolution*height/width)))
    height_map = measured_surface(width, height, resolution, roughness, seed,
                                  window_m=window_m, corner=corner)
    # 与 CoalWallGenerator 一致：网格以原点为中心（下游的 source_coal_pose
    # 假设煤壁居中），否则高度采样会全部落到网格外变成 NaN。
    x = np.linspace(-width/2, width/2, nx)
    y = np.linspace(-height/2, height/2, ny)
    X, Y = np.meshgrid(x, y)
    front = np.stack([X.ravel(), Y.ravel(), height_map.ravel()], axis=1)
    back = front.copy()
    back[:, 2] -= thickness
    n = nx*ny
    index = np.arange(n).reshape(ny, nx)
    a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    c, d = index[1:, :-1].ravel(), index[1:, 1:].ravel()
    top = np.vstack((np.stack((a, b, c), axis=1), np.stack((b, d, c), axis=1)))
    bottom = top[:, ::-1]+n
    edge = np.r_[index[0, :], index[1:, -1], index[-1, -2::-1], index[-2:0:-1, 0]]
    following = np.roll(edge, -1)
    sides = np.vstack((np.stack((edge+n, following+n, edge), axis=1),
                       np.stack((following+n, following, edge), axis=1)))
    return np.vstack((front, back)), np.vstack((top, bottom, sides))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--width', type=float, default=3.0)
    parser.add_argument('--height', type=float, default=None,
                        help='省略时用真实平均煤层厚度 4.18 m')
    parser.add_argument('--thickness', type=float, default=.4)
    parser.add_argument('--resolution', type=int, default=100)
    parser.add_argument('--roughness', type=float, default=.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--window-m', type=float, default=3.0)
    parser.add_argument('--corner', type=float, nargs=2, default=(.5, .5))
    args = parser.parse_args()
    vertices, faces = build(args.width, args.height, args.thickness,
                            args.resolution, args.roughness, args.seed,
                            args.window_m, tuple(args.corner))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices(digits_vertex=7)
    mesh.fix_normals()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output, file_type='obj', include_normals=True)
    print(f'写入 {output}（{len(mesh.vertices)} 顶点，封闭={mesh.is_watertight}，'
          f'高度 {mesh.extents[1]:.2f} m）')


if __name__ == '__main__':
    main()
