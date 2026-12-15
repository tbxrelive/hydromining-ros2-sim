"""基于标定煤壁的无渲染 Gymnasium 快速环境。"""

from copy import deepcopy
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml

from eval.metrics import (evaluate_metrics, legacy_rates, load_task_config, protection_mask,
                          rule_d_masks, rule_d_upper)
from wall.coal_wall import DEFAULT_CONFIG as WALL_CONFIG
from wall.kernel import footprint, jet_hydraulics
from waterjet.jet import JetState
from work.wall_pool import ROOT, WallPool

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fast_env.yaml"


def _merge_wall(original, override, path="wall"):
    """Merge dictionaries; replace lists after checking their element schema."""
    if isinstance(original, dict):
        if not isinstance(override, dict):
            raise ValueError(f"{path} 必须为字典")
        result = deepcopy(original)
        for key, value in override.items():
            if key not in original:
                raise KeyError(f"未知煤壁参数 {path}.{key}")
            result[key] = _merge_wall(original[key], value, f"{path}.{key}")
        return result
    if isinstance(original, list):
        if not isinstance(override, list):
            raise ValueError(f"{path} 必须为列表")
        for i, value in enumerate(override):
            if original:
                _merge_wall(original[0], value, f"{path}[{i}]")
        return deepcopy(override)
    if isinstance(override, (dict, list)):
        raise ValueError(f"{path} 必须为标量")
    return override


class FastMiningEnv(gym.Env):
    """动作是煤壁坐标增量及喷时，理想 IK 用末端笛卡尔落点表示。"""

    metadata = {"render_modes": []}

    def __init__(self, area="small", *, config_path=DEFAULT_CONFIG, task_path=None,
                 wall_path=WALL_CONFIG, config=None, budget_s=None, use_formal_budget=True,
                 no_progress_steps=None, safety_max_steps=None, wall_overrides=None):
        super().__init__()
        if config is None:
            with open(config_path, encoding="utf-8") as handle:
                config = yaml.safe_load(handle)
        self.config = deepcopy(config)
        if area not in self.config["areas"]:
            raise ValueError(f"未知作业区 {area!r}")
        self.area = self.config["areas"][area]
        self.area_name = area
        self.task_config = load_task_config() if task_path is None else load_task_config(task_path)
        with open(wall_path, encoding="utf-8") as handle:
            self.wall_config = yaml.safe_load(handle)["wall"]
        if wall_overrides is not None:
            self.wall_config = _merge_wall(self.wall_config, wall_overrides)
        self.speed_m_s = float(self.task_config["motion"]["end_effector_speed_m_s"])
        formal = self.task_config.get("episode_budget", {}).get("by_area_s", {})
        configured_budget = formal.get(area, self.area["budget_s"]) if use_formal_budget else self.area["budget_s"]
        self.budget_s = float(configured_budget if budget_s is None else budget_s)
        if not (np.isfinite(self.speed_m_s) and self.speed_m_s > 0
                and np.isfinite(self.budget_s) and self.budget_s > 0):
            raise ValueError("末端速度和总工作预算须为有限正数。")
        self.no_progress_steps = no_progress_steps
        if safety_max_steps is not None:
            self.config["max_episode_steps"] = safety_max_steps
        self.window_cells = self.config["window_cells"]
        if self.window_cells < 1 or self.window_cells % 2 != 1:
            raise ValueError("局部观测窗口必须是正奇数。")
        self.area_center = np.asarray(self.area["center_uv_m"])
        half = np.array([self.area["width_m"], self.area["height_m"]]) / 2.0
        self.uv_low, self.uv_high = self.area_center - half, self.area_center + half
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_config = settings = self.config["observation"]
        self.reward_config = self.config["reward"]
        shape = (5, self.window_cells, self.window_cells)
        low = np.zeros(shape, dtype=np.float32)
        high = np.ones(shape, dtype=np.float32)
        low[1] = -1.0
        high[0] = settings["depth_clip"]
        self.global_rows, self.global_cols = settings["global_shape"]
        self.observation_space = spaces.Dict({
            "local": spaces.Box(low, high, dtype=np.float32),
            "global": spaces.Box(0.0, 1.0, shape=(3, self.global_rows, self.global_cols),
                                 dtype=np.float32),
            "landing_uv_norm": spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32),
            "last_action": spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
            "remaining_budget": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
        })
        self.pool_root = ROOT / Path(self.config["wall_pool_dir"])
        self.wall_pool = WallPool(self.pool_root, self.wall_config)
        self.wall = None
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options
        wall_seed = options.get("wall_seed")
        first, last = self.task_config["seeds"]["train"]
        if wall_seed is None:
            wall_seed = self.np_random.integers(first, last + 1)
        wall_seed = int(wall_seed)
        if not self.wall_pool.path(wall_seed).is_file():
            if first <= wall_seed <= last:
                raise FileNotFoundError(
                    f"训练煤壁 {wall_seed} 缺失，请先运行 python -m tools.build_wall_pool。")
            # 显式验证种子和历史对照种子只在首次使用时补存。
            self.wall_pool.build(wall_seed)
        self.wall = self.wall_pool.load(wall_seed)
        f = self.wall.field
        self.u_grid, self.v_grid = f.u[:, None], f.v[None, :]
        starts = [int(np.searchsorted(axis, lo, side="left")) for axis, lo in
                  zip((f.u, f.v), self.uv_low)]
        stops = [int(np.searchsorted(axis, hi, side="right")) for axis, hi in
                 zip((f.u, f.v), self.uv_high)]
        self.roi = tuple(slice(start, stop) for start, stop in zip(starts, stops))
        if any(stop <= start for start, stop in zip(starts, stops)):
            raise ValueError("指定作业区没有煤壁格。")

        protective = {"protection": dict(self.task_config["protection"])}
        bounds = protective["protection"]
        wall_half_height = self.wall_config["field"]["height"] / 2.0
        edge = self.config["edge_protection_m"]
        if edge and bounds["roof_min_v_m"] is None:
            bounds["roof_min_v_m"] = wall_half_height - edge
        if edge and bounds["floor_max_v_m"] is None:
            bounds["floor_max_v_m"] = -wall_half_height + edge
        self.protected = np.broadcast_to(protection_mask(self.v_grid, protective), f.h.shape)
        self.initial_depth = f.h.copy()
        self.progress_cells = ~self.protected[self.roi]
        self.unsprayable = np.ones(f.h.shape, dtype=bool)
        self.unsprayable[self.roi] = self.protected[self.roi]
        self.detached_thickness = np.zeros_like(f.h)
        self.upper = rule_d_upper(self.detached_thickness, self.task_config)
        rows, cols = f.h[self.roi].T.shape
        if rows % self.global_rows or cols % self.global_cols:
            raise ValueError("作业格网尺寸必须能被全局观测尺寸整除。")
        self.pool_shape = (self.global_rows, rows // self.global_rows,
                           self.global_cols, cols // self.global_cols)
        assessment = self.protected.copy()
        assessment[self.roi] = True
        indices = np.flatnonzero(assessment)
        self.eval_index = np.full(f.h.shape, -1, dtype=int)
        self.eval_index.ravel()[indices] = np.arange(len(indices))
        self.eval_cells = slice(None) if len(indices) == f.h.size else indices
        self.eval_protected = self.protected.ravel()[self.eval_cells, None]
        self.eval_initial = self.initial_depth.ravel()[self.eval_cells, None]
        self.same_legacy_area = len(indices) == f.h[self.roi].size
        self.shots = np.zeros(f.h.shape, dtype=np.int32)
        self.target_uv = self.area_center.copy()
        self.actuator_uv = self.target_uv.copy()
        self.landing_uv = self.target_uv.copy()
        self.last_action = np.zeros(3, dtype=np.float32)
        self.elapsed_s = self.spray_s = self.movement_s = self.travel_m = self.productive_s = 0.0
        self.steps = 0
        self.steps_without_progress = 0
        self.done = False
        self.log_cursor = 0
        self.eval_detach_log = []
        self.nozzle_m = self.wall_config["nozzle"]["d_mm"] / 1000.0
        nozzle = self.wall_config["nozzle"]
        self.jet_v, self.flow, self.power = map(float, jet_hydraulics(
            self.config["pressure_mpa"], self.nozzle_m, nozzle.get("cv", 0.95), nozzle.get("cd", 0.9)))
        self.metrics = self._score()
        self.potential = self._potential()
        self.global_observation = self._global_observation()
        return self._observation(), self._info(0.0, 0.0, dict.fromkeys(
            ("fill", "mined", "over", "excess", "time"), 0.0))

    def _score(self):
        events = self.wall.detach_log[self.log_cursor:]
        for event in events:
            cells = np.asarray(event["cells"])
            increased = np.asarray(event["depth_after_m"]) > np.asarray(event["depth_before_m"])
            self.detached_thickness[tuple(cells[increased].T)] = event["thickness_m"]
            indices = self.eval_index[cells[:, 0], cells[:, 1]]
            selected = indices >= 0
            if selected.any():
                self.eval_detach_log.append(event | {
                    "cells": np.column_stack((indices[selected], np.zeros(selected.sum(), int))).tolist(),
                    "depth_before_m": np.asarray(event["depth_before_m"])[selected].tolist(),
                    "depth_after_m": np.asarray(event["depth_after_m"])[selected].tolist(),
                })
        if events:
            self.upper = rule_d_upper(self.detached_thickness, self.task_config)
        self.log_cursor = len(self.wall.detach_log)
        depth = self.wall.field.h
        metrics = evaluate_metrics(
            depth.ravel()[self.eval_cells, None], self.eval_detach_log, self.eval_protected,
            self.task_config, cell_area_m2=self.wall.field.cell_area, spray_time_s=self.spray_s,
            pressure_mpa=self.config["pressure_mpa"], flow_m3_s=self.flow,
            productive_time_s=self.productive_s, work_time_s=self.elapsed_s,
            initial_depth_m=self.eval_initial, detach_accounting=self.wall.detach_accounting)
        # 旧口径和历史回放只比较原作业区。规则 d 另外评价整面墙的保护格。
        if not self.same_legacy_area:
            metrics["legacy"] = legacy_rates(depth[self.roi], self.task_config)
        return metrics

    def _potential(self):
        reward = self.reward_config
        working = self.progress_cells
        metrics = self.metrics["rule_d"]
        depth = self.wall.field.h[self.roi][working]
        upper = self.upper[self.roi][working]
        target = reward["fill_target_m"]
        fill = np.minimum(depth, target).mean() / target if depth.size else 0.0
        excess = (np.clip((depth - upper) / reward["excess_scale_m"], 0, 1).mean()
                  if depth.size else 0.0)
        return {
            "fill": reward["fill_w"] * fill,
            "mined": reward["mined_w"] * metrics["mined_rate"],
            "over": -reward["over_w"] * metrics["overcut_rate"],
            "excess": -reward["excess_w"] * excess,
        }

    @property
    def remaining_s(self):
        return max(0.0, self.budget_s - self.elapsed_s)

    def _track(self, duration):
        tau = self.config["tracking_tau_s"]
        gain = -np.expm1(-duration / tau) if tau > 0 else 1.0
        self.actuator_uv += gain * (self.target_uv - self.actuator_uv)

    def _jet(self):
        """以理想法向喷嘴生成足迹，调用煤壁的原有冲蚀和脱落更新。"""
        f = self.wall.field
        standoff = self.config["standoff_m"] - f.surface
        radial = np.hypot(self.u_grid - self.landing_uv[0], self.v_grid - self.landing_uv[1])
        radius = self.wall.kernel.footprint_radius(self.nozzle_m, standoff)
        mask = (standoff > 0.0) & (radial < radius) & f.active
        weight = np.zeros_like(standoff)
        weight[mask] = footprint(radial[mask], radius[mask])
        # 理想法向和无遮挡是快速几何近似，破煤仍由 CoalWall.apply_jet 执行。
        return JetState(bool(mask.any()), self.flow, self.jet_v, self.power, self.nozzle_m,
                        self.config["pressure_mpa"], 1.0, standoff, weight, None, mask, None)

    def _spray_center(self):
        return self.landing_uv

    def _inside_protection(self, uv):
        f = self.wall.field
        index = np.rint((uv - [f.u[0], f.v[0]]) / f.spacing).astype(int)
        return bool(np.all(index >= 0) and np.all(index < f.h.shape)
                    and self.protected[tuple(index)])

    def step(self, action):
        if self.done:
            raise RuntimeError("请先 reset() 开始回合。")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("动作必须是范围 [-1, 1] 内的三个有限值。")
        before_potential = self.potential
        commanded = np.clip(self.target_uv + action[:2] * self.config["move_limit_m"],
                            self.uv_low, self.uv_high)
        delta = commanded - self.target_uv
        distance = float(np.linalg.norm(delta))
        requested_move_s = distance / self.speed_m_s
        move_s = min(requested_move_s, self.remaining_s)
        if requested_move_s > 0.0:
            self.target_uv += delta * (move_s / requested_move_s)
        self.elapsed_s += move_s
        self.movement_s += move_s
        self.travel_m += move_s * self.speed_m_s
        self.wall.apply_jet(None, move_s)
        self._track(move_s)
        self.landing_uv = self.actuator_uv.copy()

        request = (float(action[2]) + 1.0) * 0.5 * self.config["max_spray_s"]
        spray_s = min(request, self.remaining_s) if request > self.config["spray_deadzone_s"] else 0.0
        unsafe = False
        progress = False
        if spray_s > 0.0:
            noise = self.np_random.normal(0.0, self.config["landing_sigma_m"], size=2)
            self.landing_uv = np.clip(self.landing_uv + noise, self.uv_low, self.uv_high)
            unsafe = self._inside_protection(self._spray_center())
            if unsafe:
                spray_s = 0.0
            else:
                target_depth = self.wall.field.h[self.roi]
                before = target_depth.copy() if self.no_progress_steps is not None else None
                jet = self._jet()
                result = self.wall.apply_jet(jet, spray_s, localize_volume_update=True)
                self.shots[jet.mask] += 1
                self.spray_s += spray_s
                self.elapsed_s += spray_s
                if result["removed_m3"] > 0.0:
                    self.productive_s += spray_s
                if before is not None:
                    delta = self.config["progress_min_delta_m"]
                    progress = bool(np.any(self.progress_cells & (before < self.upper[self.roi])
                                           & (target_depth > before + delta)))
                self._track(spray_s)

        if spray_s > 0.0 or move_s > 0.0:
            self.metrics = self._score()
        if spray_s > 0.0:
            self.potential = self._potential()
            self.global_observation = self._global_observation()
        complete = self.metrics["rule_d"]["mined_rate"] == 1.0
        self.steps += 1
        self.steps_without_progress = 0 if progress else self.steps_without_progress + 1
        stalled = (self.no_progress_steps is not None
                   and self.steps_without_progress >= self.no_progress_steps)
        budget_used = self.remaining_s <= 1e-12
        terminated = unsafe or complete or stalled or budget_used
        truncated = self.steps >= self.config["max_episode_steps"] and not terminated
        self.done = terminated or truncated
        scale = self.reward_config["scale"]
        components = {name: scale * (after - before_potential[name])
                      for name, after in self.potential.items()}
        components["time"] = -scale * self.reward_config["time_w"] * (move_s + spray_s) / self.budget_s
        reward = sum(components.values())
        self.last_action = action.copy()
        info = self._info(move_s, spray_s, components)
        info["outcome"] = ("protected" if unsafe else "complete" if complete else
                           "no_progress" if stalled else "budget" if budget_used else
                           "step_limit" if truncated else "running")
        return self._observation(), float(reward), bool(terminated), bool(truncated), info

    def _info(self, move_s, spray_s, components):
        band = int((self.uv_high[1] - self.landing_uv[1]) /
                   self.area["height_m"] * self.area["bands"])
        return {
            "wall_seed": self.wall.seed, "band": min(self.area["bands"], band + 1),
            "target_uv_m": self.target_uv.copy(), "movement_s": move_s, "spray_s": spray_s,
            "step_time_s": move_s + spray_s, "elapsed_s": self.elapsed_s,
            "total_spray_s": self.spray_s, "total_movement_s": self.movement_s,
            "steps_without_progress": self.steps_without_progress,
            "travel_m": self.travel_m, "metrics": self.metrics,
            "reward_components": components,
        }

    def _global_observation(self):
        roi = self.roi
        masks = rule_d_masks(self.wall.field.h[roi], self.initial_depth[roi], self.protected[roi],
                             self.detached_thickness[roi], self.task_config,
                             self.wall.detach_accounting)[:3]
        return np.stack([mask.T.reshape(self.pool_shape).mean(axis=(1, 3), dtype=np.float32)
                         for mask in masks])

    def _observation(self):
        f = self.wall.field
        n = self.window_cells
        center = np.rint((self.landing_uv - [f.u[0], f.v[0]]) / f.spacing).astype(int)
        first = center - n // 2
        start = np.maximum(0, first)
        stop = np.minimum(f.h.shape, first + n)
        source = tuple(slice(lo, hi) for lo, hi in zip(start, stop))
        target = tuple(slice(lo, hi) for lo, hi in zip(start - first, stop - first))
        settings = self.observation_config
        local = np.zeros((5, n, n), dtype=np.float32)
        local[2].fill(1.0)
        noise = self.np_random.normal(0.0, self.config["depth_sigma_m"], size=f.h[source].shape)
        measured_depth = f.h[source] + noise
        local[0][target] = np.clip(measured_depth / settings["depth_scale_m"], 0, settings["depth_clip"])
        local[1][target] = np.clip((self.upper[source] - measured_depth)
                                   / settings["headroom_scale_m"], -1, 1)
        local[2][target] = self.unsprayable[source]
        ids = f.block_id
        if ids is not None:
            valid = (ids >= 0) & f.active
            counts = np.bincount(ids[valid])
            if counts.size:
                threshold = self.wall_config["detach"]["depth_threshold"]
                eroded = np.bincount(ids[valid & (f.h > threshold)], minlength=counts.size)
                local_ids = ids[source]
                active_local = (local_ids >= 0) & f.active[source]
                current = local_ids[active_local]
                local[3][target][active_local] = eroded[current] / counts[current]
        local[4][target] = np.minimum(self.shots[source], settings["shot_cap"]) / settings["shot_cap"]
        landing = 2 * (self.landing_uv - self.uv_low) / (self.uv_high - self.uv_low) - 1
        return {
            "local": local, "global": self.global_observation.copy(),
            "landing_uv_norm": landing.astype(np.float32),
            "last_action": self.last_action.copy(),
            "remaining_budget": np.array([self.remaining_s / self.budget_s], dtype=np.float32),
        }
