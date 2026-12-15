"""Standalone unit tests for waterjet erosion kernel and footprint."""

from pathlib import Path

import numpy as np
import yaml

from wall.kernel import Kernel, footprint, jet_hydraulics

WALL_LAB_CFG = Path(__file__).resolve().parents[1] / "configs" / "wall_lab.yaml"


def test_jet_hydraulics_positive():
    v0, q, power = jet_hydraulics(p_mpa=15.0, d_m=0.003)
    assert v0 > 0.0
    assert q > 0.0
    assert power > 0.0


def test_footprint_radial_decay():
    r = np.array([0.0, 0.03, 0.06, 0.10])
    weights = footprint(r, radius=0.06)
    assert np.isclose(weights[0], 1.0)
    assert 0.0 < weights[1] < 1.0
    assert np.isclose(weights[2], 0.0)
    assert np.isclose(weights[3], 0.0)


def test_kernel_dry_rate_monotonicity():
    cfg = yaml.safe_load(WALL_LAB_CFG.read_text(encoding="utf-8"))["wall"]["kernel"]
    kernel = Kernel(cfg)
    r_low, v_low = kernel.dry_rate(d_m=0.003, p_mpa=15.0, standoff_m=0.4, fc_mpa=10.0)
    r_high, v_high = kernel.dry_rate(d_m=0.003, p_mpa=25.0, standoff_m=0.4, fc_mpa=10.0)
    r_far, v_far = kernel.dry_rate(d_m=0.003, p_mpa=15.0, standoff_m=1.2, fc_mpa=10.0)
    assert bool(v_low) and bool(v_high) and bool(v_far)
    assert float(r_high) > float(r_low) > 0.0
    assert float(r_low) > float(r_far) > 0.0
