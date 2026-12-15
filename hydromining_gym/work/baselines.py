"""第 5 步的固定蛇形扫描和逐点测深闭环控制。"""

from itertools import chain, cycle, product
from pathlib import Path

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/baselines.yaml"


def load_baseline_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def fixed_candidates(config):
    options = config["fixed"]
    return [dict(row_pitch_m=g, passes=n, spray_s=t) for g, n, t in product(
        options["row_pitches_m"], options["passes"], options["spray_s"])]


def _axis_points(values, pitch, spacing):
    stride = max(1, int(round(pitch / spacing)))
    return values[np.unique(np.r_[np.arange(0, len(values), stride), len(values) - 1])]


def scan_grid(env, horizontal_pitch, row_pitch, guard_standoff):
    f = env.wall.field
    u, v = f.u[env.roi[0]], f.v[env.roi[1]]
    # 与相邻顶底板保持余量，绝不放宽环境里的保护区终止条件。
    guarded = f.v[np.any(env.protected, axis=0)]
    if guarded.size:
        v = v[(np.abs(v[:, None] - guarded) >= guard_standoff - 1e-12).all(axis=1)]
    if v.size == 0:
        raise ValueError("保护区余量排除了所有扫描行。")
    columns = _axis_points(u, horizontal_pitch, f.spacing)
    rows = _axis_points(v, row_pitch, f.spacing)
    return np.array([(a, b) for i, b in enumerate(rows)
                     for a in (columns if i % 2 == 0 else columns[::-1])])


class FixedScan:
    """每遍按蛇形依次到达所有格点，各点使用同一喷时。"""

    def __init__(self, env, config, parameters):
        grid = scan_grid(env, config["horizontal_pitch_m"], parameters["row_pitch_m"],
                         config["guard_standoff_m"])
        self.grid = grid
        self.shots_issued = 0
        self.points = iter((layer, point) for layer in range(parameters["passes"])
                           for point in (grid if layer % 2 == 0 else grid[::-1]))
        self.env = env
        self.command = env.area_center.copy()
        self.point = None
        self.move_limit = env.config["move_limit_m"]
        self.spray_limit = env.config["max_spray_s"]
        self.spray_time = parameters["spray_s"]

    def _action(self, delta=(0.0, 0.0), seconds=0.0):
        move = (np.asarray(delta) / self.move_limit).clip(-1, 1)
        self.command += move * self.move_limit
        return np.asarray([*move, 2.0 * min(seconds, self.spray_limit) / self.spray_limit - 1.0], dtype=np.float32)

    def act(self, obs):
        if self.point is None:
            self.layer, self.point = next(self.points)
        delta = self.point - self.command
        if np.max(np.abs(delta)) > 1e-6:
            return self._action(delta=delta)
        self.point = None
        self.shots_issued += 1
        return self._action(seconds=self.spray_time)


class AdaptiveScan(FixedScan):
    """分层扫描，在每个位置按观测欠挖量及递推速率估计补喷。"""

    def __init__(self, env, config):
        params = config["adaptive"]
        super().__init__(env, config, {"row_pitch_m": params["row_pitch_m"],
                                     "passes": len(params["layers_m"]), "spray_s": 0.0})
        self.params = params
        self.targets = params["layers_m"]
        last_layer = len(self.targets) - 1
        repeat = (self.grid if last_layer % 2 else self.grid[::-1])
        # 完成预设层后继续复测末层，统一由环境判定连续无新增采深。
        self.points = chain(self.points, ((last_layer, point) for grid in cycle((repeat, repeat[::-1]))
                                         for point in grid))
        self.tolerance = config["similar_depth_m"]
        self.limit = env.task_config["metrics"]["d_min_m"]
        self.rates = np.asarray(params["prior_rate_m_s"], dtype=float)
        self.information = np.full_like(self.rates, params["initial_information_s2"])
        self.depth_scale = env.config["observation"]["depth_scale_m"]
        self.origin = np.array([env.wall.field.u[0], env.wall.field.v[0]])
        self.spacing = env.wall.field.spacing
        self.repeats = 0
        self.last_depth = self.last_pulse = None

    def _depth(self, obs):
        local = obs["local"]
        landing = np.rint((self.env.landing_uv - self.origin) / self.spacing).astype(int)
        point = np.rint((self.point - self.origin) / self.spacing).astype(int)
        i, j = point - landing + local.shape[1] // 2
        if 0 <= i < local.shape[1] and 0 <= j < local.shape[2] and not local[2, i, j]:
            return float(local[0, i, j]) * self.depth_scale
        return None

    def _update_rate(self, depth):
        rate = self.rates[self.layer]
        pulse = self.last_pulse
        increment = depth - self.last_depth
        if (depth < self.limit - self.tolerance
                and self.tolerance < increment <= pulse * self.params["max_rate_m_s"]):
            info = self.params["forgetting_factor"] * self.information[self.layer] + pulse**2
            self.information[self.layer] = info
            self.rates[self.layer] = np.clip(rate + pulse * (increment - pulse * rate) / info,
                                             self.params["min_rate_m_s"], self.params["max_rate_m_s"])
        self.last_depth = self.last_pulse = None

    def act(self, obs):
        while True:
            if self.point is None:
                self.layer, self.point = next(self.points)
                self.repeats = 0
            delta = self.point - self.command
            if np.max(np.abs(delta)) > 1e-6:
                return self._action(delta=delta)
            depth = self._depth(obs)
            if depth is not None and self.last_pulse is not None:
                self._update_rate(depth)
            self.last_depth = self.last_pulse = None
            if depth is not None:
                remaining = self.targets[self.layer] - depth
                if remaining > self.tolerance and self.repeats < self.params["max_repeat_pulses"]:
                    seconds = np.clip(self.params["rate_safety"] * remaining / self.rates[self.layer],
                                      self.params["min_pulse_s"], min(self.params["max_pulse_s"], self.spray_limit))
                    self.last_depth, self.last_pulse = depth, float(seconds)
                    self.repeats += 1
                    return self._action(seconds=seconds)
            self.point = None
