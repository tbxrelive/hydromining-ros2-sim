"""E2.6b 传感器与水雾参数敏感性：融合是否稳定优于单传感器。

修订计划 3.7 节：在 E2.6a 给出的参数范围内（LiDAR σ ×1.5/×2、双回波折减、
水雾 τ/β/尺度、低光照 g_light、雾帘对比度指数），检查"退化感知融合的格级
不确定度低于任一单传感器"这一结论是否稳定。

做法（不跑感知管线）：平面墙 0.8 m，相机与 Mid-70 点云各退化一次，按 1 cm
格做逆方差聚合得到格级 σ；融合 = 两传感器的格级精度相加。指标为任务圆盘内
格级 σ 的中位数。判据：融合中位数 < 0.95 × 单传感器较优者。

命令：
    python experiments/ch2_simulation/e2_6b_sensor_sensitivity.py
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.environment import degrade_snapshot, sensor_rng  # noqa: E402
from algorithms.perception.frames import backproject_depth  # noqa: E402
from algorithms.perception.sensor_model import (  # noqa: E402
    CameraLighting, MistParams, WaterMist, depth_sigma, lidar_sigma,
    mid70_directions, resolve_lighting)
from experiments.common.interference import load_levels  # noqa: E402

SEED = 20261103
CELL_M = .01
TASK_RADIUS = .2
FUSION_GAIN_THRESHOLD = .95


def scene():
    focal = 320/(2*np.tan(.75))
    intrinsics = np.array([[focal, 0., 160.], [0., focal, 120.], [0., 0., 1.]])
    depth = np.full((240, 320), .8)
    directions = mid70_directions(duration_s=1.0)
    forward = directions[:, 0] > 1e-6
    ranges = np.full(len(directions), np.nan)
    ranges[forward] = .8/directions[forward, 0]
    lidar = np.where(forward[:, None], directions*ranges[:, None], np.nan)
    return intrinsics, depth, lidar


def cell_precision(points, sigma, mask):
    """任务圆盘内按 1 cm 格累加逆方差；返回 {格键: 精度}。"""
    points = np.asarray(points, float).reshape(-1, 3)
    sigma = np.asarray(sigma, float)
    mask = np.asarray(mask, bool).reshape(-1)
    sigma = np.broadcast_to(sigma, (len(points),)) if sigma.ndim == 0 else sigma.reshape(-1)
    keep = mask & np.isfinite(sigma) & (sigma > 0) & np.isfinite(points).all(axis=1)
    points, sigma = points[keep], sigma[keep]
    inside = ((np.abs(points[:, 1]) <= TASK_RADIUS) &
              (np.abs(points[:, 2]) <= TASK_RADIUS))
    points, sigma = points[inside], sigma[inside]
    cells = np.floor((points[:, 1:3] + TASK_RADIUS)/CELL_M).astype(int)
    keys = cells[:, 0]*100000 + cells[:, 1]
    precision = {}
    for key, value in zip(keys, 1./sigma**2):
        precision[key] = precision.get(key, 0.) + float(value)
    return precision


def _median_sigma(precision):
    return float(np.median([1./np.sqrt(value) for value in precision.values()])) \
        if precision else None


def evaluate(levels, mist_params, lidar_scale, false_gain, lighting,
             level_name, t_on, t_off, contrast_gain=1.0):
    intrinsics, depth, lidar = scene()
    level = levels[level_name]
    mist = WaterMist(impact=(.8, 0., 0.), normal=(-1., 0., 0.),
                     jet_dir=(1., 0., 0.), params=mist_params, seed=SEED)
    amplitude = 0. if t_on is None else mist.amplitude(t_on, t_off)
    snapshot = degrade_snapshot(
        depth, intrinsics, lidar, level.visibility_m, level.noise_scale,
        sensor_rng(SEED, 'sensitivity', 'depth'),
        sensor_rng(SEED, 'sensitivity', 'lidar'), lighting=lighting,
        mist=None if t_on is None else mist, mist_amplitude=amplitude,
        mist_t_on=t_on or 0., spray_active=t_on is not None and t_off is None,
        t_off=np.inf if t_off is None else t_off,
        lidar_false_return_gain=false_gain, contrast_gain=contrast_gain)
    settings = resolve_lighting(lighting)
    points = backproject_depth(depth, intrinsics)
    ranges = np.linalg.norm(points, axis=-1)
    ratio = ranges/np.where(np.isfinite(depth), depth, np.nan)
    camera_sigma = (depth_sigma(depth, level.noise_scale)*ratio *
                    settings.noise_gain*snapshot['depth_sigma_gain'])
    camera = cell_precision(points, camera_sigma,
                            snapshot['depth_labels'] == 0)  # VALID
    lidar_value = (lidar_sigma(np.full(1, .8), level.noise_scale) *
                   lidar_scale*snapshot['lidar_sigma_gain'])
    lidar_points = np.asarray(snapshot['lidar_local'])
    lidar_cells = cell_precision(
        lidar_points, float(np.asarray(lidar_value).ravel()[0]),
        snapshot['lidar_labels'] == 0)
    # 公平比较：只取两传感器都有有效点的格（否则中位数落在不同总体）。
    common = set(camera) & set(lidar_cells)
    if not common:
        return {'camera_median_sigma': None, 'lidar_median_sigma': None,
                'fused_median_sigma': None, 'common_cells': 0,
                'camera_cells': len(camera), 'lidar_cells': len(lidar_cells)}
    def sigma_of(precision):
        return float(np.median([1./np.sqrt(precision[key]) for key in common]))
    fused_precision = {key: camera[key] + lidar_cells[key] for key in common}
    return {'camera_median_sigma': sigma_of(camera),
            'lidar_median_sigma': sigma_of(lidar_cells),
            'fused_median_sigma': sigma_of(fused_precision),
            'common_cells': len(common),
            'camera_cells': len(camera), 'lidar_cells': len(lidar_cells)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',
                        default=str(ROOT/'results/thesis/E2.6b/sensitivity'))
    args = parser.parse_args()
    levels = load_levels()
    base = MistParams()
    conditions = (('medium', 'normal', None, None),
                  ('medium', 'dim', 10.0, None),
                  ('high', 'normal', 10.0, None),
                  ('high', 'dim', 10.0, 2.0))
    ranges = {
        'lidar_sigma_scale': (1.0, 1.5, 2.0),
        'false_return_gain': (.1, .3, .5, 1.0),
        'tau_build': (.5, 1.5, 3.0),
        'tau_decay': (3.0, 8.0, 20.0),
        'beta_peak': (.03, .1, .3),
        'mist_scale': (.5, 1.0, 2.0),
        'g_light': (1.0, 2.0, 3.2, 5.0),
        'veiling_gain': (.5, 1.0, 2.0),
    }
    rows = []
    for level_name, lighting, t_on, t_off in conditions:
        condition = f'{level_name}|{lighting}|{t_on}|{t_off}'
        rows.append({'condition': condition, 'parameter': 'baseline', 'value': None,
                     **evaluate(levels, base, 1.0, .3, lighting, level_name,
                                t_on, t_off)})
        for name, values in ranges.items():
            for value in values:
                params, lidar_scale, gain, light, contrast = base, 1.0, .3, lighting, 1.0
                if name == 'lidar_sigma_scale':
                    lidar_scale = value
                elif name == 'false_return_gain':
                    gain = value
                elif name in ('tau_build', 'tau_decay', 'beta_peak'):
                    params = replace(base, **{name: value})
                elif name == 'mist_scale':
                    params = replace(base, s_l=base.s_l*value, s_n=base.s_n*value)
                elif name == 'g_light':
                    if lighting != 'dim':
                        continue
                    preset = resolve_lighting('dim')
                    light = CameraLighting(brightness=preset.brightness,
                                           contrast=preset.contrast,
                                           noise_gain=value,
                                           drop_extra=preset.drop_extra)
                elif name == 'veiling_gain':
                    contrast = value
                result = evaluate(levels, params, lidar_scale, gain, light,
                                  level_name, t_on, t_off, contrast_gain=contrast)
                row = {'condition': condition, 'parameter': name, 'value': value,
                       **result}
                if row.get('common_cells', 0):
                    single = min(row['camera_median_sigma'], row['lidar_median_sigma'])
                    row['fusion_better'] = bool(
                        row['fused_median_sigma'] < FUSION_GAIN_THRESHOLD*single)
                rows.append(row)
    for row in rows:
        if 'fusion_better' not in row and row.get('common_cells', 0):
            single = min(row['camera_median_sigma'], row['lidar_median_sigma'])
            row['fusion_better'] = bool(
                row['fused_median_sigma'] < FUSION_GAIN_THRESHOLD*single)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {'experiment': 'E2.6b',
               'criterion': '融合中位数 < 0.95 × 单传感器较优者',
               'rows': rows, 'stable': bool(all(row['fusion_better'] for row in rows if 'fusion_better' in row))}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({'rows': len(rows), 'stable': summary['stable'],
                      'failed': [row for row in rows if not row['fusion_better']][:3]},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
