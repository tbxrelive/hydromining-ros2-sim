"""仅验收时使用的网格真值度量，禁止从感知运行链路导入。"""
import warnings

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation


def block_mean(field, factor=2):
    """块均值重采样：把细真值网格（如 0.005 m）降到感知网格（0.01 m）。

    感知网格格心与细网格的 factor×factor 块中心对齐（0.5 m 范围下
    0.005→0.01 即 2×2 块），因此直接用块均值即得到同格心的真值高度。
    全 NaN 的块保持 NaN，表示该格没有真值覆盖。
    """
    values = np.asarray(field, float)
    if factor < 1 or values.ndim != 2:
        raise ValueError('invalid block factor or field dimensions')
    if values.shape[0] % factor or values.shape[1] % factor:
        raise ValueError('field shape is not divisible by block factor')
    if factor == 1:
        return values.copy()
    rows, cols = values.shape[0]//factor, values.shape[1]//factor
    blocks = values.reshape(rows, factor, cols, factor).transpose(0, 2, 1, 3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(blocks.reshape(rows, cols, factor*factor), axis=-1)


def mesh_heights(mesh_path, mesh_pose, frame, extent, resolution, ray_start=0.6,
                 return_normals=False):
    """沿固定初始法向光线求交，返回最靠近观测侧的真实表面高度。"""
    pose = np.asarray(mesh_pose, float)
    if pose.shape != (6,) or not np.isfinite(pose).all() or ray_start <= 0:
        raise ValueError('invalid mesh pose or ray start')
    mesh = trimesh.load(mesh_path, process=False, force='mesh')
    vertices = mesh.vertices @ Rotation.from_euler('xyz', pose[3:]).as_matrix().T + pose[:3]
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(mesh.faces, np.uint32)))
    local = frame.grid(extent, resolution)
    local[..., 2] = ray_start
    starts = frame.to_world(local)
    direction = np.broadcast_to(-frame.axes[:, 2], starts.shape)
    rays = np.concatenate((starts, direction), axis=-1).astype(np.float32)
    result = scene.cast_rays(o3d.core.Tensor(rays), nthreads=1)
    hits = result['t_hit'].numpy()
    heights = np.where(np.isfinite(hits), ray_start - hits, np.nan)
    if not return_normals:
        return heights
    normals = result['primitive_normals'].numpy().astype(float)
    flip = normals @ frame.axes[:, 2] < 0
    normals[flip] *= -1
    normals[~np.isfinite(hits)] = np.nan
    return heights, normals


def truth_change(before, after, frame, extent, resolution, radius, threshold, fraction, allow_missing=False):
    """真值类别沿固定法向计算，另外记录无交点，禁止填补无真值区域。"""
    local = frame.grid(extent, resolution)
    region = np.linalg.norm(local[..., :2], axis=-1) <= radius
    valid = np.isfinite(before) & np.isfinite(after)
    delta = np.asarray(before) - np.asarray(after)
    count = int(np.count_nonzero(region))
    if not count:
        raise ValueError('truth does not cover the entire task region')
    if not valid[region].all():
        if not allow_missing:
            raise ValueError('truth does not cover the entire task region')
        return {'status': 'unknown', 'fraction_ge_threshold': None,
                'sampled_area_m2': count * resolution ** 2, 'removed_volume_m3': None,
                'maximum_retreat_m': None, 'resolution_m': resolution,
                'valid_fraction': float(np.count_nonzero(valid & region)/count)}
    passed_fraction = float(np.mean(delta[region] >= threshold))
    area = resolution ** 2
    return {
        'status': 'achieved' if passed_fraction >= fraction else 'not_achieved',
        'fraction_ge_threshold': passed_fraction, 'sampled_area_m2': count * area,
        'removed_volume_m3': float(np.maximum(delta[region], 0).sum() * area),
        'maximum_retreat_m': float(delta[region].max()),
        'resolution_m': resolution,
    }
