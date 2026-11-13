"""Fast normal-incidence task environment for training and fidelity comparisons.

The height field approximates the level-set solver, not measured coal behavior.
Policy observations are synthesized measurements; true heights stay inside the
simulator and are used only to evolve geometry and independently score results.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.ndimage import map_coordinates

from .. import heightfield_erosion
from ..erosion_model import DefaultErosionKernel
from ..jet_effects import jet_hydraulics
from ..perception.assessment import assess, circle_fractions
from ..perception.config import PerceptionConfig
from ..perception import visibility
from ..perception.wall_frame import WallFrame
from .decision import RulePolicy
from .observations import depth_progress, encode_observation, potential_reward


# Independent initial spray layouts for training and test; wall meshes are split too.
TRAIN_SCENARIOS = {
    'empty': {'shots': []},
    'center': {'shots': [((0., 0.), 8.)]},
    'horizontal_pair': {'shots': [((-.07, 0.), 8.), ((.07, 0.), 8.)]},
    'triangle': {'shots': [((-.07, -.04), 6.), ((.07, -.04), 6.), ((0., .07), 6.)]},
}
TEST_SCENARIOS = {
    'test_empty': {'shots': []},
    'test_offset': {'shots': [((.04, -.05), 7.)]},
    'test_vertical_pair': {'shots': [((0., -.08), 6.), ((0., .08), 6.)]},
    'test_triangle': {'shots': [((-.08, .04), 7.), ((.08, .04), 7.), ((0., -.08), 7.)]},
}


class FastHeightfieldEnv(gym.Env):
    """Gym environment for the 40 cm local task, with measured-state inputs."""

    metadata = {'render_modes': []}

    def __init__(self, initial_heights, frame, camera_poses, intrinsics, image_shape, *,
                 pressure, standoff, kernel=None, noise_scale=0., seed=0, max_steps=128,
                 scenario_names=None, scenarios, patch_extent=.72, diameter=.4,
                 required_depth=.05, required_fraction=.9, wall_thickness=.4, strength_field=None,
                 cost_spray_per_s=.3, terminal_reward=10., through_cut_penalty=5.,
                 false_achieved_penalty=5., duration_range=(2., 8.),
                 include_safety_obs=False, geometry_spacing=.005, map_extent=.5,
                 map_spacing=.01, repel_radius=None, repel_decay=.5, rule_rate=None,
                 elementwise_standoff=False):
        # pressure/standoff 必填，由 TaskSpec 提供；kernel 省略时用默认冲蚀核。
        # 其余默认值属于任务形状，调用方应显式传入（1.3 统一为必填）。
        # E5.0：奖励常量改为可配置参数，默认值与旧常量逐位一致；安全失败惩罚见
        # planning/residual_policy.safe_failure_penalty。
        self.frame_ = frame
        heights = np.asarray(initial_heights, dtype=np.float64)
        self.initial_surfaces_ = heights[None, ...] if heights.ndim == 2 else heights
        self.initial_ = self.initial_surfaces_[0].copy()
        # 网格参数可配：默认 (5 mm 几何, 0.5 m 感知范围, 1 cm 感知栅格)
        # 与旧行为逐位一致；宽任务（作业区 80 cm）必须放大 map_extent。
        self.extent_, self.spacing_ = patch_extent, float(geometry_spacing)
        self.map_extent_ = float(map_extent)
        self.map_spacing_, self.diameter_, self.required_depth_ = float(map_spacing), diameter, required_depth
        self.required_fraction_ = required_fraction
        self.wall_thickness_ = wall_thickness
        self.pressure_, self.standoff_, self.noise_scale_ = pressure, standoff, noise_scale
        self.camera_poses_, self.K_, self.image_shape_ = camera_poses, intrinsics, image_shape
        self.max_steps_ = max_steps
        self.rng_ = np.random.default_rng(seed)
        self.rule_ = RulePolicy(PerceptionConfig(
            diameter=diameter, required_depth=required_depth,
            required_fraction=required_fraction, extent=self.map_extent_),
            max_duration=duration_range[1], duration_range=duration_range)
        self.scenarios_ = scenarios
        self.scenario_names_ = list(self.scenarios_) if scenario_names is None else list(scenario_names)
        self.surface_grid_ = frame.grid(self.extent_, self.spacing_)
        self.map_grid_ = frame.grid(self.map_extent_, self.map_spacing_)
        self.area_ = circle_fractions(self.map_grid_, self.map_spacing_, self.diameter_/2) * self.map_spacing_**2
        self.kernel_ = kernel if kernel is not None else DefaultErosionKernel()
        # E3-v2 3.3：可选空间强度场；None 时与当前结果逐位一致。
        self.strength_field_ = strength_field
        # E5.0：奖励常量（默认值 = 旧硬编码常量，行为逐位不变）。
        self.cost_spray_per_s_, self.terminal_reward_ = cost_spray_per_s, terminal_reward
        self.through_cut_penalty_, self.false_achieved_penalty_ = through_cut_penalty, false_achieved_penalty
        # 单次喷射时长范围：默认 (2, 8) 与旧行为逐位一致；细射流任务必须收窄，
        # 否则近距破煤 87 mm/s × 8 s 会直接打穿 40 cm 壁厚。
        self.duration_range_ = tuple(float(v) for v in duration_range)
        # 防重复喷射（sim-v2.5 新增，默认关闭）：对最近喷点附近的缺口按距离
        # 衰减，避免规则反复冲击同一点、把 0.4 m 壁打穿。repel_radius=None 时
        # 与旧行为逐位一致。
        self.repel_radius_ = None if repel_radius is None else float(repel_radius)
        self.repel_decay_ = float(repel_decay)
        self.recent_targets_ = []
        # sim-v2.5：规则时长按蚀除核的中心速率换算（s = 缺口 / R_c）。
        # None 时沿用旧口径 6·缺口/要求深度，既有任务逐位不变。
        self.rule_rate_ = None if rule_rate is None else float(rule_rate)
        # sim-v2.5：逐格靶距（默认 False = 旧行为，逐位不变）。
        self.elementwise_standoff_ = bool(elementwise_standoff)
        self.action_space = spaces.Box(-1., 1., shape=(3,), dtype=np.float32)
        # include_safety_obs 追加「最深处/壁厚」标量；默认 False 时维度不变。
        self.include_safety_obs_ = bool(include_safety_obs)
        obs_dim = 3756 + (1 if self.include_safety_obs_ else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.reset(seed=seed)

    def _map_heights(self, heights):
        """Average the four 5 mm surface cells in each 1 cm observation cell."""
        start = round((self.extent_-self.map_extent_)/(2*self.spacing_))
        # 每个感知格覆盖 ratio×ratio 个几何格；ratio=2 时与旧的 2x2 平均逐位一致。
        ratio = int(round(self.map_spacing_/self.spacing_))
        cells = int(round(self.map_extent_/self.map_spacing_))
        patch = heights[start:start+cells*ratio, start:start+cells*ratio]
        return patch.reshape(cells, ratio, cells, ratio).mean(axis=(1, 3))

    def _visibility(self, heights):
        """Project the surface into the cameras and reject height-field occlusion."""
        grid = self.map_grid_.copy()
        grid[..., 2] = self._map_heights(heights)
        world = self.frame_.to_world(grid)
        visible = np.zeros(grid.shape[:2], bool)
        for pose in self.camera_poses_:
            inside = visibility.camera_inside(
                visibility.sensor_points(world, pose), self.K_, self.image_shape_)
            blocked = visibility.march_blocked(
                heights, self.frame_.to_local(visibility.pose_matrix(pose)[:3, 3]), grid,
                (.8, .9, .95, .98), self.spacing_, self.extent_, order=1, tolerance=.002)
            visible |= inside & ~blocked
        return visible

    def _spray(self, u, v, duration):
        """Integrate the shared radial kernel on the local surface."""
        return heightfield_erosion.spray_heightfield(
            self.heights_, self.surface_grid_, u, v, duration, self.pressure_,
            self.standoff_, self.kernel_, self.spacing_, self.extent_,
            strength_field=self.strength_field_,
            elementwise_standoff=self.elementwise_standoff_)

    def _observe(self):
        """Generate noisy depth measurements, preserving unknown cells."""
        visible = self.baseline_visible_ & self._visibility(self.heights_)
        if self.noise_scale_:
            visible &= self.rng_.random(visible.shape) >= min(.2, .02*self.noise_scale_)
        sigma = np.full(visible.shape, np.sqrt(2*.0015**2+.001**2))
        delta = self.baseline_measurement_ - self._map_heights(self.heights_)
        if self.noise_scale_:
            delta += self.rng_.normal(0., sigma*self.noise_scale_, delta.shape)
        change = {'delta': np.where(visible, delta, np.nan),
                  'sigma': np.where(visible, sigma, np.nan), 'valid': visible,
                  'significant': visible & (delta-1.645*sigma > 0)}
        state = {'coverage': np.where(visible, 2, 0).astype(np.int8)}
        assessment = assess(change, self.area_, self.required_depth_, self.required_fraction_, 1.645)
        self.last_change_, self.last_assessment_ = change, assessment
        self.last_progress_ = depth_progress(change, self.area_, self.required_depth_)
        return encode_observation(state, change, assessment, self.map_grid_, self.required_depth_,
                                  steps=self.steps_used_, max_steps=self.max_steps_,
                                  diameter=self.diameter_, pressure=self.pressure_,
                                  standoff=self.standoff_,
                                  wall_thickness=(self.wall_thickness_
                                                  if self.include_safety_obs_ else None))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng_ = np.random.default_rng(seed)
        mesh_index = (options or {}).get('mesh_index')
        if mesh_index is None:
            mesh_index = int(self.rng_.integers(len(self.initial_surfaces_)))
        self.initial_ = self.initial_surfaces_[mesh_index].copy()
        self.heights_ = self.initial_.copy()
        self.baseline_visible_ = self._visibility(self.heights_)
        self.baseline_measurement_ = self._map_heights(self.initial_)
        if self.noise_scale_:
            self.baseline_measurement_ = self.baseline_measurement_ + self.rng_.normal(
                0., .0015*self.noise_scale_, self.baseline_measurement_.shape)
        scenario = (options or {}).get('scenario')
        if scenario is None:
            scenario = self.rng_.choice(self.scenario_names_)
        for (u, v), duration in self.scenarios_[scenario]['shots']:
            self._spray(u, v, min(duration, self.duration_range_[1]))
        self.steps_used_ = self.sprays_used_ = 0
        self.total_spray_duration_ = self.total_water_m3_ = self.total_energy_j_ = 0.
        self.recent_targets_.clear()
        observation = self._observe()
        self.last_observation_ = observation
        self.initially_achieved_ = self.last_assessment_['status'] == 'achieved'
        return observation, {'scenario': scenario, 'mesh_index': mesh_index,
                             'initially_achieved': self.initially_achieved_}

    def rule_action(self):
        """Existing maximum conservative deficit rule, expressed in normalized actions.

        The deficit formula is shared with RulePolicy.deficit_map; selection keeps
        the original argmax semantics (fall back to the first cell when no cell
        has a valid deficit) so the L0 baseline stays bit-identical.
        """
        deficit = self.rule_.deficit_map(self.last_change_, self.area_ > 0)
        if self.repel_radius_:
            # 按最近喷点衰减缺口，抑制"同一格反复喷到打穿"的正反馈。
            centers = self.map_grid_[..., :2]
            penalty = np.ones(deficit.shape)
            for target in self.recent_targets_:
                distance = np.linalg.norm(centers-np.asarray(target), axis=-1)
                penalty *= np.where(distance < self.repel_radius_,
                                    1.-self.repel_decay_*(1.-distance/self.repel_radius_), 1.)
            deficit = deficit*penalty
        index = np.nanargmax(deficit) if np.isfinite(deficit).any() else 0
        row, col = np.unravel_index(index, deficit.shape)
        u, v = self.map_grid_[row, col, :2]
        if self.repel_radius_:
            self.recent_targets_.append(np.asarray([u, v], float))
            if len(self.recent_targets_) > 8:
                self.recent_targets_.pop(0)
        low, high = self.duration_range_
        duration = np.clip(6*max(float(deficit[row, col]), 0.)/self.required_depth_, low, high)
        if self.rule_rate_:
            # 物理口径：时长 = 缺口 / 中心冲蚀速率，不再依赖经验系数 6。
            duration = np.clip(max(float(deficit[row, col]), 0.)/self.rule_rate_, low, high)
        return np.array([u/(self.diameter_/2), v/(self.diameter_/2), (duration-5.)/3.], dtype=np.float32)

    def decode_action(self, action):
        """归一化动作 -> (u, v, duration)；与 step 的执行语义逐位一致。"""
        u, v = np.clip(action[:2], -1., 1.)*(self.diameter_/2)
        radius = np.hypot(u, v)
        if radius > self.diameter_/2:
            u, v = np.array([u, v])*(self.diameter_/2)/radius
        low, high = self.duration_range_
        duration = float((low+high)/2 + (high-low)/2*np.clip(action[2], -1., 1.))
        return float(u), float(v), duration

    def step(self, action):
        if self.steps_used_ == 0 and self.initially_achieved_:
            truth_delta = self._map_heights(self.initial_-self.heights_)
            truth_fraction = float(self.area_[truth_delta >= self.required_depth_].sum()/self.area_.sum())
            return self.last_observation_, 0., True, False, {
                'verdict': 'achieved', 'truth': 'achieved' if truth_fraction >= self.required_fraction_ else 'not_achieved',
                'truth_fraction': truth_fraction, 'initially_achieved': True}
        u, v, duration = self.decode_action(action)
        previous = self.last_progress_
        before = self.heights_.copy()
        stats = self._spray(u, v, duration)
        self.steps_used_ += 1
        if np.any(self.initial_-self.heights_ >= self.wall_thickness_):
            self.heights_ = before
            truth_delta = self._map_heights(self.initial_-self.heights_)
            truth_fraction = float(self.area_[truth_delta >= self.required_depth_].sum()/self.area_.sum())
            return self.last_observation_, float(-self.through_cut_penalty_-self.cost_spray_per_s_*duration), True, False, {
                'verdict': 'through_cut', 'truth': 'achieved' if truth_fraction >= self.required_fraction_ else 'not_achieved',
                'truth_fraction': truth_fraction}
        self.sprays_used_ += 1
        self.total_spray_duration_ += duration
        hydraulics = jet_hydraulics(self.pressure_)
        self.total_water_m3_ += hydraulics['flow_m3_s']*duration
        self.total_energy_j_ += hydraulics['hydraulic_power_w']*duration
        observation = self._observe()
        self.last_observation_ = observation
        achieved = self.last_assessment_['status'] == 'achieved'
        truncated = self.steps_used_ >= self.max_steps_ and not achieved
        reward = -self.cost_spray_per_s_*duration + potential_reward(previous, self.last_progress_, terminal=achieved)
        truth_delta = self._map_heights(self.initial_-self.heights_)
        truth_fraction = float(self.area_[truth_delta >= self.required_depth_].sum()/self.area_.sum())
        truth_achieved = truth_fraction >= self.required_fraction_
        if achieved:
            reward += self.terminal_reward_ if truth_achieved else -self.false_achieved_penalty_
        info = {'verdict': self.last_assessment_['status'],
                'truth': 'achieved' if truth_achieved else 'not_achieved',
                'truth_fraction': truth_fraction, 'spray': {'u': float(u), 'v': float(v),
                'duration': duration, **stats}, 'water_m3': self.total_water_m3_,
                'energy_j': self.total_energy_j_}
        return observation, float(reward), achieved, truncated, info
