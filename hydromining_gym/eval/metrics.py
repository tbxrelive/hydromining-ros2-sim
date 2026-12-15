"""按统一的格网、米和秒计量采煤结果。"""

from pathlib import Path

import numpy as np
import yaml

from wall.kernel import jet_hydraulics

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "task.yaml"


def load_task_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _depth_grid(depth_m):
    grid = np.asarray(depth_m, dtype=float)
    if grid.ndim != 2 or grid.size == 0:
        raise ValueError("采深必须为非空二维格网。")
    return grid


def _initial_depth(initial_depth_m, shape):
    if initial_depth_m is None:
        return np.zeros(shape, dtype=float)
    initial = _depth_grid(initial_depth_m)
    if initial.shape != shape:
        raise ValueError("初始采深与最终采深的格网形状必须相同。")
    return initial


def legacy_rates(depth_m, config):
    """旧版相机格网统计，非有限深度算未观测，分母为全部格子。"""
    depth = _depth_grid(depth_m)
    low = config["legacy"]["min_depth_m"]
    high = config["legacy"]["max_depth_m"]
    observed = np.isfinite(depth)
    return {
        "good": float(np.mean(observed & (low <= depth) & (depth <= high))),
        "under": float(np.mean(observed & (depth < low))),
        "over": float(np.mean(observed & (high < depth))),
        "unknown": float(np.mean(~observed)),
    }


def protection_mask(v_m, config):
    """由墙面竖向坐标生成保护区掩码，坐标网格的索引与采深图一致。"""
    vertical = np.asarray(v_m, dtype=float)
    rules = config["protection"]
    roof, floor = rules["roof_min_v_m"], rules["floor_max_v_m"]
    mask = np.zeros_like(vertical, dtype=bool)
    if roof is not None:
        mask |= vertical >= roof
    if floor is not None:
        mask |= vertical <= floor
    return mask


def _detachment_maps(detach_log, shape):
    """按日志顺序保留各格最后一次脱落的标称厚度并累加实际增深。"""
    latest_thickness = np.zeros(shape)
    detached_depth = np.zeros(shape)
    for event in detach_log:
        cells = np.asarray(event["cells"])
        if cells.ndim != 2 or cells.shape[1] != 2 or cells.dtype.kind not in "iu":
            raise ValueError("脱落日志的 cells 必须是二维整数格坐标。")
        if np.any(cells < 0) or np.any(cells >= shape):
            raise ValueError("脱落日志包含格网外坐标。")
        before = np.asarray(event["depth_before_m"], dtype=float)
        after = np.asarray(event["depth_after_m"], dtype=float)
        if before.shape != (len(cells),) or after.shape != before.shape:
            raise ValueError("每个脱落格必须对应一个脱落前深度和一个脱落后深度。")
        thickness = _nonnegative("thickness_m", event["thickness_m"])
        delta = after - before
        if thickness == 0 or not np.isfinite(delta).all() or np.any(delta < 0):
            raise ValueError("脱落厚度须为正数，逐格退缩量须为有限非负数。")
        i, j = cells[delta > 0].T
        latest_thickness[i, j] = thickness
        np.add.at(detached_depth, (i, j), delta[delta > 0])
    return latest_thickness, detached_depth


def rule_d_upper(thickness, config):
    rules = config["metrics"]
    return np.where(thickness > 0,
                    rules["detached_target_depth_m"] + thickness + rules["detached_tolerance_m"],
                    rules["jet_max_depth_m"])


def rule_d_masks(depth, initial, protected, thickness, config, detach_accounting):
    if detach_accounting not in ("mined", "overcut"):
        raise ValueError("detach_accounting 须为 mined 或 overcut。")
    measured = np.isfinite(depth)
    working = measured & ~protected
    protected_over = measured & np.isfinite(initial) & protected & (depth > initial)

    upper = rule_d_upper(thickness, config)
    detached = thickness > 0
    jet_over = working & ~detached & (depth > upper)
    detached_over = working & detached & (
        (detach_accounting == "overcut") | (depth > np.nextafter(upper, np.inf)))
    over = jet_over | detached_over | protected_over
    under = working & ~over & (depth < config["metrics"]["d_min_m"])
    mined = working & ~over & ~under
    return under, mined, over, jet_over, detached_over, protected_over


def _rule_d_rates(depth, initial, protected, thickness, config, detach_accounting):
    under, mined, over, jet_over, detached_over, protected_over = rule_d_masks(
        depth, initial, protected, thickness, config, detach_accounting)
    targets = np.count_nonzero(~protected)
    mined_rate, overcut_rate, under_rate, unobserved_rate, jet_rate, detached_rate, protected_rate = (
        np.count_nonzero(mask) / targets if targets else 0.0
        for mask in (mined, over, under, ~np.isfinite(depth) & ~protected,
                     jet_over, detached_over, protected_over))
    return {
        "mined_rate": mined_rate,
        "overcut_rate": overcut_rate,
        "under_rate": under_rate,
        "unobserved_rate": unobserved_rate,
        "jet_overcut_rate": jet_rate,
        "detached_overcut_rate": detached_rate,
        "protected_overcut_rate": protected_rate,
        "score": mined_rate - config["metrics"]["overcut_penalty"] * overcut_rate,
    }


def _nonnegative(name, value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} 须为有限非负数。")
    return value


def efficiency_metrics(depth_m, config, *, cell_area_m2, spray_time_s, pressure_mpa,
                       flow_m3_s=None, productive_time_s=None, work_time_s=None,
                       stage_travel_m=None, initial_depth_m=None,
                       excluded_depth_m=None, nozzle_diameter_m=None):
    """按开局至收尾的正退缩量积分，缺失的统计分母以 None 表示。"""
    depth = _depth_grid(depth_m)
    initial = _initial_depth(initial_depth_m, depth.shape)
    area = _nonnegative("cell_area_m2", cell_area_m2)
    if area == 0:
        raise ValueError("cell_area_m2 须大于零。")
    spray_time = _nonnegative("spray_time_s", spray_time_s)
    pressure = _nonnegative("pressure_mpa", pressure_mpa)
    hydraulics = config["hydraulics"]
    if flow_m3_s is None:
        diameter = (hydraulics["nozzle_diameter_m"] if nozzle_diameter_m is None
                    else _nonnegative("nozzle_diameter_m", nozzle_diameter_m))
        _, flow_m3_s, _ = jet_hydraulics(
            pressure, diameter, cd=hydraulics["discharge_coefficient"],
            rho=hydraulics["water_density_kg_m3"])
    flow = _nonnegative("flow_m3_s", flow_m3_s)

    observed = np.isfinite(depth) & np.isfinite(initial)
    delta = np.maximum(np.where(observed, depth, 0.0) - np.where(observed, initial, 0.0), 0.0)
    removed = float(delta.sum() * area)
    if excluded_depth_m is not None:
        excluded = _depth_grid(excluded_depth_m)
        if excluded.shape != depth.shape or not np.isfinite(excluded).all() or np.any(excluded < 0):
            raise ValueError("不计入采出的深度须为形状一致的有限非负格网。")
        delta = np.maximum(delta - excluded, 0.0)
    mined = float(delta.sum() * area)
    density = hydraulics["coal_density_t_m3"]
    mass = mined * density
    water = flow * spray_time
    power = pressure * 1e6 * flow
    energy = power * spray_time / 1e6

    productive = (None if productive_time_s is None
                  else _nonnegative("productive_time_s", productive_time_s))
    work = None if work_time_s is None else _nonnegative("work_time_s", work_time_s)
    if productive is not None and work is not None and productive > work:
        raise ValueError("落煤时间须小于或等于总工作时间。")
    utilization = productive / work if productive is not None and work else None
    return {
        "removed_volume_m3": removed,
        "removed_mass_t": removed * density,
        "mined_volume_m3": mined,
        "mined_mass_t": mass,
        "volume_observed_rate": float(np.mean(observed)),
        "spray_time_s": spray_time,
        "flow_m3_s": flow,
        "pressure_mpa": pressure,
        "hydraulic_power_w": power,
        "water_m3": water,
        "hydraulic_energy_mj": energy,
        "water_coal_m3_per_t": water / mass if mass else None,
        "specific_energy_mj_per_t": energy / mass if mass else None,
        "water_gun_utilization": utilization,
        "stage_travel_m": (None if stage_travel_m is None
                           else _nonnegative("stage_travel_m", stage_travel_m)),
    }


def evaluate_metrics(depth_m, detach_log, protected_mask, config, *, cell_area_m2,
                     spray_time_s, pressure_mpa, flow_m3_s=None, productive_time_s=None,
                     work_time_s=None, stage_travel_m=None, initial_depth_m=None,
                     detach_accounting="mined", nozzle_diameter_m=None):
    """统一入口。所有格网及脱落日志必须使用同一个二维索引顺序。"""
    depth = _depth_grid(depth_m)
    initial = _initial_depth(initial_depth_m, depth.shape)
    protected = np.asarray(protected_mask, dtype=bool)
    if protected.shape != depth.shape:
        raise ValueError("保护区掩码与采深格网的形状必须相同。")
    thickness, detached_depth = _detachment_maps(detach_log, depth.shape)
    return {
        "legacy": legacy_rates(depth, config),
        "rule_d": _rule_d_rates(depth, initial, protected, thickness, config, detach_accounting),
        "efficiency": efficiency_metrics(
            depth, config, cell_area_m2=cell_area_m2, spray_time_s=spray_time_s,
            pressure_mpa=pressure_mpa, flow_m3_s=flow_m3_s, productive_time_s=productive_time_s,
            work_time_s=work_time_s, stage_travel_m=stage_travel_m, initial_depth_m=initial,
            excluded_depth_m=detached_depth if detach_accounting == "overcut" else None,
            nozzle_diameter_m=nozzle_diameter_m),
    }
