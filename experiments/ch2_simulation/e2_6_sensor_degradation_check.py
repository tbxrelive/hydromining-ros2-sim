"""E2.6 传感器退化模式检查：背景等级 × 光照 × 动态水雾阶段。

目的（E3-v2 修订计划 3.1/3.2 节）：在软件层确认两种传感器的退化通道不同——
相机受光照与水雾对比度影响，LiDAR 只受消光/假回波影响；并给出各背景等级与
动态阶段下的丢点率与任务区格点密度，供论文图与 E2.6b 敏感性分析。

场景：平面墙位于传感器前方 0.8 m；相机 240×320（focal=320/(2·tan 0.75)，
与 E2.3b 同款）；LiDAR 用 mid70_directions 积累 1 s（10 万点）。

命令：
    python experiments/ch2_simulation/e2_6_sensor_degradation_check.py
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.environment import degrade_snapshot, sensor_rng  # noqa: E402
from algorithms.perception.sensor_model import (  # noqa: E402
    INVALID, VALID, WaterMist, mid70_directions)
from experiments.common.interference import load_levels  # noqa: E402

SURFACE, TEXT, TEXT_SECONDARY, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#d9d8d4'
LEVEL_COLORS = {'none': '#2a78d6', 'low': '#eb6834',
                'medium': '#1baf7a', 'high': '#eda100'}
LEVEL_LABELS = {'none': '无（inf）', 'low': '低（120 m）',
                'medium': '中（30 m）', 'high': '高（8 m）'}
PHASES = (('static', None, None), ('spray', 10.0, None),
          ('stop_0', 10.0, 0.0), ('stop_2', 10.0, 2.0),
          ('stop_5', 10.0, 5.0), ('stop_10', 10.0, 10.0),
          ('stop_20', 10.0, 20.0))
PHASE_LABELS = {'static': '静态', 'spray': '喷射中', 'stop_0': '停喷 0 s',
                'stop_2': '停喷 2 s', 'stop_5': '停喷 5 s',
                'stop_10': '停喷 10 s', 'stop_20': '停喷 20 s'}
SEED = 20261103
CELL_M = .01
TASK_RADIUS = .2


def _font():
    for name in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei'):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            return name
    return 'DejaVu Sans'


def scene():
    """平面墙 0.8 m：干净相机深度与 Mid-70 点云。"""
    focal = 320/(2*np.tan(.75))
    intrinsics = np.array([[focal, 0., 160.], [0., focal, 120.], [0., 0., 1.]])
    depth = np.full((240, 320), .8)
    directions = mid70_directions(duration_s=1.0)
    forward = directions[:, 0] > 1e-6
    ranges = np.full(len(directions), np.nan)
    ranges[forward] = .8/directions[forward, 0]
    lidar = np.where(forward[:, None], directions*ranges[:, None], np.nan)
    return intrinsics, depth, lidar


def dropout_rate(labels):
    observed = int(np.count_nonzero(labels != INVALID))
    dropped = int(np.count_nonzero(labels == 1))  # DROPPED
    return dropped/max(observed, 1)


def disc_density(points, mask):
    """任务圆盘内 1 cm 格的平均存活点数（含零值格）。"""
    points = np.asarray(points, float).reshape(-1, 3)
    mask = np.asarray(mask, bool).reshape(-1)
    points = points[mask]
    points = points[np.isfinite(points).all(axis=1)]
    inside = (np.abs(points[:, 1]) <= TASK_RADIUS) & \
        (np.abs(points[:, 2]) <= TASK_RADIUS)
    cells = int(np.pi*TASK_RADIUS**2/CELL_M**2)
    return float(inside.sum()/max(cells, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',
                        default=str(ROOT/'results/thesis/E2.6/degradation_check'))
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    levels = load_levels()
    intrinsics, depth, lidar = scene()
    mist = WaterMist(impact=(.8, 0., 0.), normal=(-1., 0., 0.),
                     jet_dir=(1., 0., 0.), seed=SEED)
    rows = []
    for level_name, level in levels.items():
        for lighting in ('normal', 'dim'):
            for phase, t_on, t_off in PHASES:
                amplitude = 0. if phase == 'static' else mist.amplitude(t_on, t_off)
                for repeat in range(max(1, args.repeats)):
                    key = f'{level_name}_{lighting}_{phase}_{repeat}'
                    snapshot = degrade_snapshot(
                        depth, intrinsics, lidar, level.visibility_m,
                        level.noise_scale, sensor_rng(SEED, key, 'depth'),
                        sensor_rng(SEED, key, 'lidar'), lighting=lighting,
                        mist=None if phase == 'static' else mist,
                        mist_amplitude=amplitude, mist_t_on=t_on or 0.,
                        spray_active=phase == 'spray', t_off=np.inf if t_off is None
                        else t_off)
                    rows.append({
                        'level': level_name, 'lighting': lighting, 'phase': phase,
                        'amplitude': amplitude, 'repeat': repeat,
                        'depth_dropout': dropout_rate(snapshot['depth_labels']),
                        'lidar_dropout': dropout_rate(snapshot['lidar_labels']),
                        'depth_density': disc_density(
                            _depth_points(snapshot['depth'], intrinsics),
                            snapshot['depth_labels'] == VALID),
                        'lidar_density': disc_density(
                            snapshot['lidar_local'],
                            snapshot['lidar_labels'] == VALID),
                        'depth_sigma_gain': snapshot['depth_sigma_gain'],
                        'lidar_sigma_gain': snapshot['lidar_sigma_gain'],
                    })
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {'experiment': 'E2.6', 'purpose': '传感器退化模式检查（软件层）',
               'seed': SEED, 'repeats': args.repeats, 'rows': rows}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (output/'manifest.json').write_text(json.dumps({
        'experiment': 'E2.6', 'scene': '平面墙 0.8 m，相机 240×320，LiDAR Mid-70 1 s',
        'code_sha256': hashlib.sha256(
            (ROOT/'experiments/ch2_simulation/e2_6_sensor_degradation_check.py')
            .read_bytes()).hexdigest(), 'seed': SEED}, indent=2, ensure_ascii=False))
    _plot(rows, output/'figures')
    print(json.dumps({'rows': len(rows), 'output': str(output)}, indent=2))


def _depth_points(depth, intrinsics):
    from algorithms.perception.frames import backproject_depth
    return backproject_depth(depth, intrinsics).reshape(-1, 3)


def _plot(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    font = _font()
    plt.rcParams['font.sans-serif'] = [font]
    plt.rcParams['axes.unicode_minus'] = False
    metrics = (('dropout', '丢点率'), ('density', '任务区格点密度（点/格）'))
    sensors = (('depth', '相机'), ('lidar', 'LiDAR'))
    figure, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))
    figure.patch.set_facecolor(SURFACE)
    positions = np.arange(len(PHASES))
    for row_index, (sensor, sensor_label) in enumerate(sensors):
        for col_index, (metric, metric_label) in enumerate(metrics):
            axis = axes[row_index, col_index]
            axis.set_facecolor(SURFACE)
            for level in LEVEL_COLORS:
                for lighting, style in (('normal', '-'), ('dim', '--')):
                    values = [np.mean([r[f'{sensor}_{metric}'] for r in rows
                                       if r['level'] == level and
                                       r['lighting'] == lighting and
                                       r['phase'] == phase])
                              for phase, _, _ in PHASES]
                    axis.plot(positions, values, style, color=LEVEL_COLORS[level],
                              linewidth=2, marker='o' if lighting == 'normal'
                              else 's', markersize=7, markeredgecolor=SURFACE,
                              markeredgewidth=1.1,
                              label=LEVEL_LABELS[level] if lighting == 'normal'
                              else None)
            axis.set_xticks(positions, [PHASE_LABELS[phase] for phase, _, _ in PHASES],
                            rotation=35, ha='right')
            axis.grid(True, axis='y', color=GRID, linewidth=.6, alpha=.7)
            axis.set_axisbelow(True)
            for side in ('top', 'right'):
                axis.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                axis.spines[side].set_color(GRID)
            axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)
            axis.set_title(f'{sensor_label}：{metric_label}', color=TEXT,
                           fontsize=10, loc='left')
            if col_index == 0:
                axis.set_ylabel(metric_label, color=TEXT_SECONDARY, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='upper center', ncol=4, frameon=False,
                  fontsize=8, bbox_to_anchor=(.5, .955))
    figure.suptitle('背景等级（颜色） × 光照（实线正常 / 虚线昏暗） × 动态水雾阶段',
                    color=TEXT, fontsize=10, y=.995)
    figure.tight_layout(rect=(0, 0, 1, .90))
    figure.savefig(directory/'degradation_modes.png', dpi=200)
    plt.close(figure)


if __name__ == '__main__':
    main()
