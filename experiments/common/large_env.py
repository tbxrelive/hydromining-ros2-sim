"""Shared task construction and disjoint wall sets for user-run experiments."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))
from algorithms.perception.kinematics import look_at
from algorithms.perception.metrics import mesh_heights
from algorithms.perception.wall_frame import WallFrame
from algorithms.planning.fast_heightfield import FastHeightfieldEnv, TRAIN_SCENARIOS, TEST_SCENARIOS
from algorithms.perception.kinematics import Chain
from algorithms.planning.rl_env import HydrominingSurrogateEnv
from algorithms.planning.surrogate import SurrogateWorld
from algorithms.task_spec import TaskSpec
from scipy.spatial.transform import Rotation

from .splits import LEGACY_WALL_SEEDS

TASK = Path('src/hydromining_robot/config/phase7_large_task.yaml')
# 旧基线使用的墙面子集；完整划分见 experiments/common/splits.py。
TRAIN_SEEDS = LEGACY_WALL_SEEDS['train']
TEST_SEEDS = LEGACY_WALL_SEEDS['test']


def fidelity_signature():
    """Bind the L0 gate to the task, original wall and numerical implementations."""
    root = Path('src/hydromining_sim/scripts/algorithms')
    paths = [TASK, Path('src/hydromining_sim/models/coal_wall/meshes/coal_wall.obj'),
             root/'planning/fast_heightfield.py', root/'heightfield_erosion.py',
             root/'perception/visibility.py', root/'erosion_model.py', root/'level_set_evolver.py',
             root/'local_spray_simulation.py', root/'spray_simulation.py', root/'voxel_grid.py']
    return hashlib.sha256(b''.join(path.read_bytes() for path in paths)).hexdigest()


def prepare_meshes(directory, seeds=None):
    """生成互不相同的墙面网格；seeds 省略时只生成旧基线用的 6 面。"""
    from generate_coal_wall import CoalWallGenerator
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for seed in (seeds if seeds is not None else (*TRAIN_SEEDS, *TEST_SEEDS)):
        path = directory/f'coal_{seed}.obj'
        if not path.exists():
            mesh = CoalWallGenerator(roughness=.12, seed=seed).generate()
            mesh.merge_vertices(digits_vertex=7, merge_norm=True, merge_tex=True)
            if not mesh.is_watertight:
                raise ValueError(f'Generated wall is not watertight: {path}')
            mesh.export(path, file_type='obj', include_normals=True)


def make_fast_env(directory, seed=0, split='train', noise_scale=0., kernel=None,
                  wall_seeds=None, scenarios=None, pressure_override=None,
                  standoff_override=None):
    """L0 从网格采样高度场，并输出同一套 v3 观测；kernel 省略时用任务配置的核。

    pressure_override/standoff_override 供敏感性分析扰动任务量；
    都是 None 时与任务配置完全一致。
    """
    spec = TaskSpec.from_yaml(TASK)
    task = spec.as_dict()
    if pressure_override is not None:
        task['pressure_mpa'] = float(pressure_override)
    if standoff_override is not None:
        task['standoff_m'] = float(standoff_override)
    frame = WallFrame.from_normal(task['region_center_world'], task['wall_normal_world'])
    mesh_seeds = (tuple(wall_seeds) if wall_seeds is not None
                  else (TRAIN_SEEDS if split == 'train' else TEST_SEEDS))
    heights = [mesh_heights(str(Path(directory)/f'coal_{s}.obj'), task['source_coal_pose'],
                            frame, task['patch_extent_m'], .005) for s in mesh_seeds]
    cameras = [look_at(np.array(task['viewpoints'][name]['camera_position_world']), frame.origin)
               for name in ('front_0p8', 'left_0p8', 'right_0p8')]
    focal = 320/(2*np.tan(.75))
    K = np.array([[focal, 0., 160.], [0., focal, 120.], [0., 0., 1.]])
    scenarios = (scenarios if scenarios is not None
                 else (TRAIN_SCENARIOS if split == 'train' else TEST_SCENARIOS))
    return FastHeightfieldEnv(heights, frame, cameras, K, (240, 320),
                              pressure=task['pressure_mpa'], standoff=task['standoff_m'],
                              kernel=spec.erosion_kernel() if kernel is None else kernel,
                              max_steps=task['max_steps'], noise_scale=noise_scale,
                              seed=seed, scenarios=scenarios, patch_extent=task['patch_extent_m'],
                              diameter=task['diameter'], required_depth=task['required_depth'],
                              required_fraction=task['required_fraction'], wall_thickness=task['wall_thickness_m'])


def make_reference_env(directory, mesh_index, fidelity, seed=0, noise_scale=0., visibility=np.inf,
                       wall_seed=None, scenarios=None, perception_config=None,
                       local_patch_extent=None):
    """L1/L2 使用同一份精细几何与任务参数，但保留各自的传感器管线。

    wall_seed 省略时沿用 TEST_SEEDS[mesh_index]（旧基线口径）；阶段 3 传入
    测试划分的 20–25 号墙面。scenarios/perception_config 用于场景库与消融配置。

    local_patch_extent 只覆盖局部模拟补丁大小（默认沿用任务配置 0.72 m）。
    阶段 3 取 0.70 m：25 号粗糙墙面在 0.72 m 下体素超过 3M 上限；0.70 m 仍
    完整覆盖任务圆 ±0.2 m 与 0.5 m 靶距下的射流半宽 0.111 m，核在边界外为零。
    """
    spec = TaskSpec.from_yaml(TASK)
    task = spec.as_dict()
    if local_patch_extent is not None:
        task = {**task, 'patch_extent_m': float(local_patch_extent)}
    wall = TEST_SEEDS[mesh_index] if wall_seed is None else int(wall_seed)
    mesh = Path(directory)/f'coal_{wall}.obj'
    world = SurrogateWorld(str(mesh), local_task=task, tcp_erosion_offset=.05,
                           local_output=f'/tmp/hydromining_ref_{os.getpid()}_{wall}',
                           kernel=spec.erosion_kernel())
    robot = Path('src/hydromining_robot/urdf/panda_with_water_gun.urdf.xacro')
    urdf = subprocess.run(['xacro', str(robot)], capture_output=True, text=True, check=True).stdout
    camera = Chain(urdf, 'panda_link0', 'camera_link')
    lidar = Chain(urdf, 'panda_link0', 'lidar_link')
    lidar_pose = lidar.fk([])
    focal = 320/(2*np.tan(.75))
    K = np.array([[focal, 0., 160.], [0., focal, 120.], [0., 0., 1.]])
    specs = {}
    for name, view in task['viewpoints'].items():
        depth_pose = camera.fk(view['joints'])
        specs[name] = {'K': K, 'image_shape': (240, 320),
            'tf_depth': np.r_[depth_pose[:3, 3], Rotation.from_matrix(depth_pose[:3, :3]).as_quat()],
            'tf_lidar': np.r_[lidar_pose[:3, 3], Rotation.from_matrix(lidar_pose[:3, :3]).as_quat()],
            'joints': view['joints']}
    return HydrominingSurrogateEnv(world, specs, task, fidelity=fidelity, noise_scale=noise_scale,
        seed=seed, max_steps=task['max_steps'],
        scenarios=TEST_SCENARIOS if scenarios is None else scenarios,
        visibility=visibility,
        cache_dir=str(Path(directory)/'.reference_cache'/str(wall)) if fidelity == 'L1' else None,
        perception_config=perception_config)
