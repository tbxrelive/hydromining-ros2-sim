"""统一指标的验收和边界测试。"""

from copy import deepcopy

import numpy as np
import pytest

from eval.metrics import evaluate_metrics, load_task_config, protection_mask


@pytest.fixture
def config():
    return load_task_config()


def scores(config, depth, events=(), protected=None, **kwargs):
    depth = np.asarray(depth, dtype=float)
    mask = np.zeros_like(depth, dtype=bool) if protected is None else protected
    return evaluate_metrics(depth, events, mask, config, cell_area_m2=0.01,
                            spray_time_s=10.0, pressure_mpa=20.0, **kwargs)


def event(cell, thickness, before):
    return {"cells": [cell], "thickness_m": thickness,
            "depth_before_m": [before], "depth_after_m": [before + thickness]}


def test_all_in_spec_including_limits(config):
    result = scores(config, [[0.04, 0.05, 0.06]])
    assert result["legacy"] == {"good": 1, "under": 0, "over": 0, "unknown": 0}
    assert result["rule_d"]["mined_rate"] == 1.0
    assert result["rule_d"]["score"] == 1.0


def test_all_under(config):
    result = scores(config, [[0, 0.02, 0.0399]])
    assert result["legacy"]["under"] == result["rule_d"]["under_rate"] == 1.0
    assert result["rule_d"]["mined_rate"] == result["rule_d"]["score"] == 0.0


def test_nine_cm_accepts_documented_detachment(config):
    result = scores(config, [[0.09]], [event([0, 0], 0.04, 0.045)])
    assert result["legacy"]["over"] == 1.0
    assert result["rule_d"]["mined_rate"] == 1.0
    assert result["rule_d"]["overcut_rate"] == 0.0

    over_limit = scores(config, [[0.1001]], [event([0, 0], 0.04, 0.045)])
    assert over_limit["rule_d"]["detached_overcut_rate"] == 1.0


def test_seven_cm_direct_jet_is_overcut(config):
    result = scores(config, [[0.07]])
    assert result["legacy"]["over"] == result["rule_d"]["jet_overcut_rate"] == 1.0
    assert result["rule_d"]["score"] == -5.0


def test_protected_excavation_has_priority(config):
    depth = [[0.09, 0.05, 0.0]]
    result = scores(config, depth, [event([0, 0], 0.04, 0.045)],
                    protected=[[True, False, True]])
    rule = result["rule_d"]
    assert rule["protected_overcut_rate"] == 1.0
    assert rule["score"] == -4.0
    assert rule["mined_rate"] == 1.0
    assert rule["jet_overcut_rate"] == rule["detached_overcut_rate"] == rule["under_rate"] == 0
    preexisting = scores(config, [[0.02]], protected=[[True]], initial_depth_m=[[0.02]])
    assert preexisting["rule_d"]["protected_overcut_rate"] == 0.0
    assert preexisting["rule_d"]["mined_rate"] == 0.0
    assert preexisting["rule_d"]["under_rate"] == 0.0
    assert preexisting["rule_d"]["unobserved_rate"] == 0.0


def test_nan_counts_as_unobserved_and_does_not_add_volume(config):
    result = scores(config, [[np.nan, 0.05, np.inf]])
    assert result["legacy"]["unknown"] == result["rule_d"]["unobserved_rate"] == 2 / 3
    assert result["rule_d"]["mined_rate"] == 1 / 3
    assert result["efficiency"]["removed_volume_m3"] == pytest.approx(0.0005)
    assert result["efficiency"]["volume_observed_rate"] == 1 / 3


def test_efficiency_uses_net_volume_and_units(config):
    result = scores(config, [[0.05, 0.01]], initial_depth_m=[[0.04, 0.015]],
                    flow_m3_s=0.001, productive_time_s=4, work_time_s=20, stage_travel_m=0.6)
    efficiency = result["efficiency"]
    assert efficiency["mined_volume_m3"] == pytest.approx(0.0001)
    assert efficiency["mined_mass_t"] == pytest.approx(0.000135)
    assert efficiency["hydraulic_power_w"] == pytest.approx(20_000)
    assert efficiency["water_coal_m3_per_t"] == pytest.approx(0.01 / 0.000135)
    assert efficiency["specific_energy_mj_per_t"] == pytest.approx(0.2 / 0.000135)
    assert efficiency["water_gun_utilization"] == 0.2
    assert efficiency["stage_travel_m"] == 0.6

    dry = scores(config, [[0.0]], work_time_s=20)["efficiency"]
    assert dry["flow_m3_s"] * 60_000 == pytest.approx(80.58, abs=0.01)
    assert dry["hydraulic_power_w"] == pytest.approx(26860, abs=5)
    assert dry["water_coal_m3_per_t"] is None
    assert dry["specific_energy_mj_per_t"] is None
    assert dry["water_gun_utilization"] is None


def test_only_latest_thickness_sets_limit_and_all_volume_is_classified(config):
    events = [event([0, 0], 0.04, 0.025), event([0, 0], 0.02, 0.065)]
    result = scores(config, [[0.085]], events)
    assert result["rule_d"]["detached_overcut_rate"] == 1.0
    legacy_accounting = scores(config, [[0.075]], [event([0, 0], 0.04, 0.025)],
                               detach_accounting="overcut")
    assert legacy_accounting["rule_d"]["detached_overcut_rate"] == 1.0
    assert legacy_accounting["efficiency"]["removed_volume_m3"] == pytest.approx(0.00075)
    assert legacy_accounting["efficiency"]["mined_volume_m3"] == pytest.approx(0.00035)


def test_protection_coordinates_are_inclusive(config):
    config = deepcopy(config)
    config["protection"].update(roof_min_v_m=0.4, floor_max_v_m=-0.4)
    assert protection_mask([-0.4, 0.0, 0.4], config).tolist() == [True, False, True]


def test_reject_outside_grid_log(config):
    with pytest.raises(ValueError, match="格网外"):
        scores(config, [[0.09]], [event([1, 0], 0.04, 0.045)])


def test_protected_grid_never_dilutes_target_rate_even_if_unobserved(config):
    result = scores(config, [[0.05, 0.02, np.nan, 0.08]],
                    protected=[[False, False, True, True]])
    rule = result["rule_d"]
    assert rule["mined_rate"] == 0.5
    assert rule["under_rate"] == 0.5
    assert rule["unobserved_rate"] == 0
    assert rule["protected_overcut_rate"] == 0.5
    assert rule["score"] == pytest.approx(0.5 - 5 * 0.5)
