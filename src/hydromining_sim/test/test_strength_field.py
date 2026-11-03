"""非均质强度场接口的单测（E3-v2 3.3 节）：默认关闭逐位一致，开启后才生效。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parents[3]))

from algorithms import heightfield_erosion  # noqa: E402
from algorithms.erosion_model import DefaultErosionKernel, ErosionModel  # noqa: E402
from algorithms.strength_field import StrengthField  # noqa: E402
from experiments.common.crater import flat_plate, measure  # noqa: E402


def test_strength_field_deterministic_positive_and_inclusions():
    rng = np.random.default_rng(0)
    points = rng.uniform(-.2, .2, (50, 3))
    first = StrengthField(seed=7)
    second = StrengthField(seed=7)
    np.testing.assert_array_equal(first(points), second(points))
    assert np.all(first(points) > 0)
    assert not np.allclose(first(points), StrengthField(seed=8)(points))
    inside = np.array([[0., 0., 0.]])
    with_block = StrengthField(seed=7, inclusions=[(0., 0., .05, .05, 2.0)])
    base = StrengthField(seed=7)
    assert with_block(inside)[0] == pytest.approx(2.0*base(inside)[0])


def test_erosion_model_default_has_no_strength_field():
    model = ErosionModel(DefaultErosionKernel())
    assert model.strength_field is None
    with pytest.raises(ValueError):
        ErosionModel(DefaultErosionKernel(), strength_field=1.0)


def test_heightfield_default_is_bit_identical():
    heights, grid, _ = flat_plate(.72, .005)
    before = heights.copy()
    explicit = before.copy()
    omitted = before.copy()
    heightfield_erosion.spray_heightfield(omitted, grid, .0, .0, 2., 30., .5,
                                          DefaultErosionKernel(), .005, .72)
    heightfield_erosion.spray_heightfield(explicit, grid, .0, .0, 2., 30., .5,
                                          DefaultErosionKernel(), .005, .72,
                                          strength_field=None)
    np.testing.assert_array_equal(omitted, explicit)
    varied = before.copy()
    heightfield_erosion.spray_heightfield(varied, grid, .0, .0, 2., 30., .5,
                                          DefaultErosionKernel(), .005, .72,
                                          strength_field=StrengthField(seed=1))
    assert not np.array_equal(omitted, varied)
    # 强度场只缩放 R_c：开启后孔深与关闭时同量级，不会出现数量级跳变
    base = measure(before, omitted, .005, center=(0., 0.))
    field = measure(before, varied, .005, center=(0., 0.))
    assert 0.2 < field['depth_center_m']/base['depth_center_m'] < 5.
