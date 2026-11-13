"""强度场接线单测（阶段 5）：SurrogateWorld / LocalSpraySimulation /
SpraySimulation 的 strength_field 参数默认 None 逐位不变，开启后才生效；
L1/L2 的 reset/spray 路径都能带场。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parents[3]))

from algorithms import heightfield_erosion  # noqa: E402
from algorithms.erosion_model import (  # noqa: E402
    DefaultErosionKernel, ErosionKernel, SprayAction)
from algorithms.local_spray_simulation import (  # noqa: E402
    LocalSpraySimulation, surface_mesh)
from algorithms.planning.surrogate import SurrogateWorld  # noqa: E402
from algorithms.spray_simulation import SpraySimulation  # noqa: E402
from algorithms.strength_field import StrengthField  # noqa: E402
from experiments.common.crater import flat_plate, measure  # noqa: E402


@pytest.fixture
def box_file(tmp_path):
    """小立方体网格：40x40x24 体素下几秒内跑完一发。"""
    path = tmp_path / 'box.obj'
    trimesh.creation.box(extents=[1, 1, 0.4]).export(path)
    return path


@pytest.fixture
def plate_file(tmp_path):
    """小平板网格：覆盖 0.24 m 局部补丁（含旋转角落余量）。"""
    coordinates = np.linspace(-.18, .18, 37)
    path = tmp_path / 'plate.obj'
    surface_mesh(coordinates, coordinates, np.zeros((37, 37)), .2).export(path)
    return path


def kernel(radius=.18):
    """常数核：R_c=0.015 m/s、b=radius；局部补丁测试用小于补丁半宽的半径，
    避免 surface_depth 的足迹射线擦过补丁边界造成假贯穿。"""
    return ErosionKernel(lambda p, s: .015, lambda p, s: radius)


def jet_action(position=(0., 0., 1.), duration=4., pressure=10.):
    return SprayAction(np.array(position), np.array([0., 0., -1.]),
                       pressure, duration)


def tcp_matrix(translation=(0., 0., 1.)):
    """绕 x 轴转 pi 的 TCP 位姿：+z 朝向煤壁（-z 方向）。"""
    T = np.eye(4)
    T[:3, :3] = np.diag([1., -1., -1.])
    T[:3, 3] = translation
    return T


def test_spray_simulation_default_none_bit_identical(box_file):
    """省略 strength_field 与显式 None 完全相等（φ 与统计逐位）。"""
    omitted = SpraySimulation(str(box_file), (40, 40, 24), dt=.2, kernel=kernel())
    explicit = SpraySimulation(str(box_file), (40, 40, 24), dt=.2, kernel=kernel(),
                               strength_field=None)
    phi_a, stats_a = omitted.simulate(jet_action())
    phi_b, stats_b = explicit.simulate(jet_action())
    np.testing.assert_array_equal(phi_a, phi_b)
    assert stats_a == stats_b


def test_spray_simulation_field_reproducible_and_distinct(box_file):
    """同种子两次运行 φ 逐位相等；异种子与无场均不同。"""
    def run(seed):
        sim = SpraySimulation(str(box_file), (40, 40, 24), dt=.2, kernel=kernel(),
                              strength_field=StrengthField(seed=seed, sigma=.5,
                                                           correlation_length=.2))
        return sim.simulate(jet_action())[0]
    first, second, other = run(7), run(7), run(8)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    base = SpraySimulation(str(box_file), (40, 40, 24), dt=.2,
                           kernel=kernel()).simulate(jet_action())[0]
    assert not np.array_equal(first, base)


def test_local_spray_simulation_wiring(plate_file, tmp_path):
    """LocalSpraySimulation（Level Set 局部分支）接线：默认逐位不变、开启生效。"""
    def run(name, **field_kw):
        sim = LocalSpraySimulation(
            str(plate_file), (0., 0., 0., 0., 0., 0.), (0., 0., 0.), (0., 0., 1.),
            str(tmp_path / name), spacing=.01, patch_extent=.24, wall_thickness=.2,
            kernel=kernel(.06), **field_kw)
        return sim.simulate(jet_action((0., 0., .3), duration=2.))[0]
    omitted = run('omit')                                # 参数整体省略
    explicit = run('none', strength_field=None)          # 显式 None
    varied = run('field', strength_field=StrengthField(seed=3, sigma=.5))
    np.testing.assert_array_equal(omitted, explicit)
    assert not np.array_equal(omitted, varied)


def test_surrogate_world_nonlocal_reset_and_spray(box_file):
    """SurrogateWorld 非局部分支：默认逐位不变；reset+spray 重放确定。"""
    def make(**field_kw):
        return SurrogateWorld(str(box_file), resolution=(40, 40, 24),
                              mesh_pose=(0., 0., 0., 0., 0., 0.), kernel=kernel(),
                              **field_kw)
    a, b = make(), make(strength_field=None)
    a.spray_tcp(tcp_matrix(), pressure=10., duration=4.)
    b.spray_tcp(tcp_matrix(), pressure=10., duration=4.)
    np.testing.assert_array_equal(a.snapshot_phi(), b.snapshot_phi())
    c = make(strength_field=StrengthField(seed=5, sigma=.5))
    c.spray_tcp(tcp_matrix(), pressure=10., duration=4.)
    assert not np.array_equal(a.snapshot_phi(), c.snapshot_phi())
    # reset 后重放同一喷射：场仍生效且结果可复现（reset/spray 路径带场）
    first = c.snapshot_phi().copy()
    c.reset()
    c.spray_tcp(tcp_matrix(), pressure=10., duration=4.)
    np.testing.assert_array_equal(first, c.snapshot_phi())


def test_surrogate_world_local_branch_wiring(plate_file, tmp_path):
    """SurrogateWorld 局部分支（L1/L2 实际路径）：默认逐位不变、开启生效。"""
    task = {'source_coal_pose': (0., 0., 0., 0., 0., 0.),
            'region_center_world': (0., 0., 0.), 'wall_normal_world': (0., 0., 1.),
            'geometry_spacing_m': .01, 'patch_extent_m': .24,
            'wall_thickness_m': .2}

    def run(name, **field_kw):
        world = SurrogateWorld(str(plate_file), kernel=kernel(.06),
                               local_task=task, local_output=str(tmp_path / name),
                               **field_kw)
        world.spray_tcp(tcp_matrix((0., 0., .3)), pressure=10., duration=2.)
        return world.snapshot_phi()
    np.testing.assert_array_equal(run('omit'), run('none', strength_field=None))
    assert not np.array_equal(run('base'),
                              run('field', strength_field=StrengthField(seed=3, sigma=.5)))


def test_heightfield_multiplier_direction_and_sigma0():
    """常数乘子方向：>1 破得更快更深、<1 更浅；sigma=0 与 None 逐位相等。"""
    heights, grid, _ = flat_plate(.72, .005)

    def run(multiplier):
        result = heights.copy()
        field = (lambda points: np.full(len(points), multiplier)) \
            if multiplier is not None else None
        heightfield_erosion.spray_heightfield(result, grid, .0, .0, 2., 30., .5,
                                              DefaultErosionKernel(), .005, .72,
                                              strength_field=field)
        return measure(heights, result, .005, center=(0., 0.))['depth_center_m']
    assert run(2.) > run(1.) > run(.5)
    none_run = heights.copy()
    sigma0_run = heights.copy()
    heightfield_erosion.spray_heightfield(none_run, grid, .0, .0, 2., 30., .5,
                                          DefaultErosionKernel(), .005, .72)
    heightfield_erosion.spray_heightfield(sigma0_run, grid, .0, .0, 2., 30., .5,
                                          DefaultErosionKernel(), .005, .72,
                                          strength_field=StrengthField(seed=3, sigma=0.))
    np.testing.assert_array_equal(none_run, sigma0_run)
