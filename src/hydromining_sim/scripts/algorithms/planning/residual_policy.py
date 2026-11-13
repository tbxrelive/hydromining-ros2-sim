"""E5.3 规则先验残差 RL 与防贯穿护盾（阶段 6）。

三部分：
1. `ResidualPolicy`：动作 = 规则动作（RulePolicy.deficit_map 选点 + 时长）+
   网络残差（Δu、Δv、Δ时长，物理单位限幅）；残差关闭时逐位等于纯规则。
2. `ThroughCutShield`：执行前用当前几何估计最大退缩；预测超过壁厚阈值即回滚
   （不改动状态，等价于生产路径"喷后回滚"）并判 through_cut，语义与
   FastHeightfieldEnv.step / rl_env.step 的生产判定一致。
3. `ResidualGymEnv`：Gym 包装。观测 = 现有 L0/L1 观测 + 规则动作特征（3 维）；
   奖励 = 环境奖励；可在 L0 上直接用 stable-baselines3 训练。

另含 E5.0 的奖励界工具：`worst_achieved_lower_bound` /
`best_through_cut_upper_bound` / `safe_failure_penalty` / `configure_e5_reward`。
界只依赖奖励公式的常量（喷射成本、时长区间、γ、势函数比例、终局奖励、
最大步数），用公式证明"任意打穿回合回报 < 任意达标回合回报"。
"""
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # 允许未装 gym 的环境导入奖励界与护盾部分
    gym = None
    spaces = None

from .. import heightfield_erosion
from .decision import RulePolicy
from .rl_env import DURATION_RANGE

# 与 observations.potential_reward 的默认参数一致（测试会钉住这两处）。
GAMMA = .99
POTENTIAL_SCALE = 8.


# --------------------------------------------------------------- 奖励界（E5.0）
def worst_achieved_lower_bound(cost_per_s, duration_max, max_steps, terminal_reward,
                               gamma=GAMMA, potential_scale=POTENTIAL_SCALE):
    """任意达标回合回报的下界。

    达标回合（T 步，步长 ≤ duration_max）总回报 =
      terminal_reward - cost·Σd - potential_scale·((1-γ)Σ_{t<T}φ_t + φ_0)，
    其中 φ∈[0,1]。最坏情形取 φ≡1、每步 duration_max、T=max_steps；
    初始即达标回合并不喷射，回报为 0（rl_env 为 +terminal_reward），
    统一取 min(., 0) 作为保守下界。
    """
    worst = (terminal_reward - potential_scale*(1. + (1.-gamma)*(max_steps-1))
             - cost_per_s*duration_max*max_steps)
    return float(min(0., worst))


def best_through_cut_upper_bound(cost_per_s, duration_min, failure_penalty,
                                 gamma=GAMMA, potential_scale=POTENTIAL_SCALE):
    """任意打穿回合回报的上界。

    打穿步不计势函数（生产语义），其前累计势函数 ≤ potential_scale·γ
    （φ_0≥0、中间 φ 只按 (γ-1) 衰减），喷射成本 ≥ cost·duration_min/步；
    1 步打穿（公式允许）即为上界。
    """
    return float(potential_scale*gamma - cost_per_s*duration_min - failure_penalty)


def safe_failure_penalty(cost_per_s, duration_max, max_steps, terminal_reward,
                         duration_min=DURATION_RANGE[0], gamma=GAMMA,
                         potential_scale=POTENTIAL_SCALE):
    """使"任意达标回合回报 > 任意打穿/误达回合回报"严格成立的失败惩罚。

    P > (惩罚为 0 时的打穿上界) - (达标下界) 时不等式严格；再留一个势函数
    跨度 + 一个终局奖励的余量。误达（虚报达标）走同一惩罚：其回报上界与
    打穿同形，共用一个值即可覆盖两种失败。
    """
    p_min = (best_through_cut_upper_bound(cost_per_s, duration_min, 0., gamma, potential_scale)
             - worst_achieved_lower_bound(cost_per_s, duration_max, max_steps, terminal_reward,
                                          gamma, potential_scale))
    return float(p_min + potential_scale + terminal_reward)


def configure_e5_reward(env, penalty=None):
    """把 E5 失败惩罚写入环境（L0 与 rl_env 的同名属性）；返回实际惩罚值。

    环境默认惩罚保持旧值 5（逐位不变）；E5 训练/评估统一调用本函数。
    """
    duration_min, duration_max = getattr(env, 'duration_range_', DURATION_RANGE)
    if penalty is None:
        penalty = safe_failure_penalty(
            env.cost_spray_per_s_, duration_max, env.max_steps_, env.terminal_reward_,
            duration_min=duration_min)
    penalty = float(penalty)
    env.through_cut_penalty_ = penalty
    env.false_achieved_penalty_ = penalty
    return penalty


# E5.1-v2 训练奖励尺度：E5.0 的默认成本 0.3/s 让"达标"回合的累计喷射成本
# （约 35 次 × 6 s × 0.3 = 63）远大于终局奖励 10，最优策略因此退化为
# "少喷、早结束"。这里把成本降到纯效率信号量级、终局奖励提到主导量级，
# 惩罚仍由同一公式给出，E5.0 的严格不等式继续成立（测试会重算）。
E5_TRAIN_REWARD = {'cost_per_s': .03, 'terminal_reward': 50.}


def configure_e5_training(env, cost_per_s=None, terminal_reward=None, penalty=None):
    """按 E5.1-v2 重标定奖励尺度，再调用 configure_e5_reward 写惩罚。

    cost_per_s / terminal_reward 省略时取 E5_TRAIN_REWARD；penalty 省略时
    由 safe_failure_penalty 用新尺度重算。返回 (cost, terminal, penalty)。
    """
    cost = E5_TRAIN_REWARD['cost_per_s'] if cost_per_s is None else float(cost_per_s)
    terminal = E5_TRAIN_REWARD['terminal_reward'] if terminal_reward is None else float(terminal_reward)
    env.cost_spray_per_s_ = cost
    env.terminal_reward_ = terminal
    return cost, terminal, configure_e5_reward(env, penalty=penalty)


# --------------------------------------------------------------- 动作与规则基准
def decode_spray(env, action):
    """归一化动作 -> (u, v, duration)；与该环境 step 的执行语义一致。"""
    if hasattr(env, 'decode_action'):
        return env.decode_action(action)
    return env._decode_spray(action)


def encode_spray(u, v, duration, radius):
    """(u, v, duration) -> 归一化三维动作（与 decode_spray 互逆）。"""
    return np.array([u/radius, v/radius, (duration-5.)/3.], dtype=np.float32)


def rule_action_for(env):
    """当前状态下规则策略的归一化动作（L0 / rl_env 同一选点语义）。"""
    if hasattr(env, 'rule_action'):
        return env.rule_action()
    # 与 test_scripts/phase7_evaluate_large.rule_action 同构（rl_env 分支）。
    evaluated = env.last_evaluated_
    surface, change = evaluated['surface'], evaluated['change']
    region = np.linalg.norm(surface.centers_[..., :2], axis=-1) <= env.perception_.diameter/2
    rule = RulePolicy(env.perception_, max_duration=8., pressure=env.pressure_,
                      standoff=env.standoff_)
    uv, duration = rule.spray_target(change, region, surface)
    if uv is None:
        uv, duration = np.array([0., 0.]), 2.
    return np.array([uv[0]/env.action_radius_, uv[1]/env.action_radius_,
                     (duration-5.)/3.], dtype=np.float32)


class ResidualPolicy:
    """规则动作 + 有界网络残差（Δu、Δv、Δ时长，物理单位限幅）。"""

    def __init__(self, env, duv_limit=.05, dduration_limit=2.):
        self.env_ = env
        self.duv_limit_ = float(duv_limit)
        self.dduration_limit_ = float(dduration_limit)

    def combine(self, base_action, residual):
        """基准规则动作 + 限幅残差 -> 环境动作；残差为零时逐位等于规则动作。"""
        residual = np.asarray(residual, float)[:3]
        if not np.any(residual):
            return np.asarray(base_action, dtype=np.float32)
        radius = getattr(self.env_, 'action_radius_', self.env_.diameter_/2)
        u, v, duration = decode_spray(self.env_, base_action)
        du = float(np.clip(residual[0], -1., 1.))*self.duv_limit_
        dv = float(np.clip(residual[1], -1., 1.))*self.duv_limit_
        dd = float(np.clip(residual[2], -1., 1.))*self.dduration_limit_
        u, v = u+du, v+dv
        radial = float(np.hypot(u, v))
        if radial > radius:  # 保持在任务圆内
            u, v = u*radius/radial, v*radius/radial
        duration = float(np.clip(duration+dd, DURATION_RANGE[0], DURATION_RANGE[1]))
        return encode_spray(u, v, duration, radius)


# --------------------------------------------------------------- 防贯穿护盾（E5.3）
def predict_heightfield_retreat(env, u, v, duration):
    """L0 默认预测器：在当前高度场副本上积分同一破煤核，返回预测最大退缩（m）。

    与环境真值更新用同一数值过程，因此 L0 上预测即事实；副本积分不改动
    环境状态（等价于生产路径的"喷后回滚"）。
    """
    predicted = env.heights_.copy()
    heightfield_erosion.spray_heightfield(
        predicted, env.surface_grid_, u, v, duration, env.pressure_, env.standoff_,
        env.kernel_, env.spacing_, env.extent_, strength_field=env.strength_field_)
    return float(np.max(env.initial_-predicted))


class ThroughCutShield:
    """执行前用当前几何估计最大退缩；超过阈值即回滚并判 through_cut。

    阈值默认取壁厚，判定谓词与生产路径一致（max(initial-heights) >= thickness）。
    predictor 可注入：L1/L2 用感知表面做保守估计。
    """

    def __init__(self, env, predictor=None, threshold=None):
        self.env_ = env
        self.predictor_ = predictor if predictor is not None else predict_heightfield_retreat
        self.threshold_ = float(threshold if threshold is not None else env.wall_thickness_)

    def predicted_retreat(self, action):
        u, v, duration = decode_spray(self.env_, action)
        return float(self.predictor_(self.env_, u, v, duration))

    def breach(self, action):
        """预测将贯穿则为 True（此时不得执行喷射）。"""
        return self.predicted_retreat(action) >= self.threshold_


# --------------------------------------------------------------- Gym 包装（E5.3）
class ResidualGymEnv(gym.Env if gym else object):
    """残差 RL 的 Gym 包装：观测 = 基础观测 + 规则动作特征；奖励 = 环境奖励。

    动作是三维残差（[-1,1]，按 duv_limit / dduration_limit 折算物理量）；
    use_residual=False 时逐位执行纯规则动作。执行前过 ThroughCutShield：
    预测贯穿则不喷射（状态回滚语义）并按生产公式判 through_cut。
    """

    metadata = {'render_modes': []}

    def __init__(self, env, duv_limit=.05, dduration_limit=2., use_residual=True,
                 shield=True, shield_predictor=None, residual_penalty=0.):
        if gym is None:
            raise ImportError('gymnasium is required')
        self.env_ = env
        self.policy_ = ResidualPolicy(env, duv_limit, dduration_limit)
        self.use_residual_ = bool(use_residual)
        self.shield_ = ThroughCutShield(env, shield_predictor) if shield else None
        # E5.3-v2：残差幅度惩罚。E5.1-v2 实测：不加约束时 SAC 会把规则改坏
        # （同质条件下规则已 100%，随机小扰动仍有 92%，学到的残差只有 58%）。
        self.residual_penalty_ = float(residual_penalty)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(env.observation_space.shape[0]+3,),
            dtype=np.float32)
        self.action_space = spaces.Box(low=-1., high=1., shape=(3,), dtype=np.float32)
        self.last_base_action_ = None
        self.last_env_action_ = None
        # 最近一次对外返回的观测。护盾分支要回到"喷前状态"，必须用它而不是
        # env_.last_observation_——后者是内层原始观测，尺寸与对外观测空间不符
        # （外包了降采样/降维时会被 SB3 的 terminal_observation 校验抓到）。
        self.last_obs_ = None

    def _augment(self, obs):
        """观测拼接当前状态对应的规则动作特征（3 维）。"""
        return np.concatenate([np.asarray(obs, np.float32),
                               np.asarray(self.last_base_action_, np.float32)])

    def reset(self, *, seed=None, options=None):
        obs, info = self.env_.reset(seed=seed, options=options)
        self.last_base_action_ = rule_action_for(self.env_)
        self.last_env_action_ = self.last_base_action_
        self.last_obs_ = self._augment(obs)
        return self.last_obs_, info

    def step(self, action):
        base = self.last_base_action_
        env_action = (self.policy_.combine(base, action) if self.use_residual_ else base)
        self.last_env_action_ = env_action
        if self.shield_ is not None and self.shield_.breach(env_action):
            # 回滚语义：不执行喷射，状态保持喷前；判决与生产路径一致。
            u, v, duration = decode_spray(self.env_, env_action)
            reward = -self.env_.through_cut_penalty_ - self.env_.cost_spray_per_s_*duration
            info = {'verdict': 'through_cut', 'shield': True,
                    'spray': {'u': u, 'v': v, 'duration': duration}}
            if hasattr(self.env_, '_map_heights'):  # L0 口径：与生产 through_cut 分支一致
                truth_delta = self.env_._map_heights(self.env_.initial_-self.env_.heights_)
                truth_fraction = float(self.env_.area_[truth_delta >= self.env_.required_depth_].sum()
                                       / self.env_.area_.sum())
                info['truth'] = 'achieved' if truth_fraction >= self.env_.required_fraction_ else 'not_achieved'
                info['truth_fraction'] = truth_fraction
            else:
                info['truth'] = 'unknown'
                info['truth_fraction'] = None
            return self.last_obs_, float(reward), True, False, info
        obs, reward, terminated, truncated, info = self.env_.step(env_action)
        if self.residual_penalty_:
            # 按归一化残差幅度惩罚，把策略锚在规则动作附近（KL 约束的简化）。
            reward -= self.residual_penalty_*float(np.sum(np.square(np.clip(action, -1., 1.))))
        info = dict(info)
        info['shield'] = False
        self.last_base_action_ = rule_action_for(self.env_)
        self.last_obs_ = self._augment(obs)
        return self.last_obs_, reward, terminated, truncated, info

    def close(self):
        return self.env_.close()

    def __getattr__(self, name):
        """未定义属性（rule_action、last_evaluated_ 等）转发给内部环境。

        只在常规查找失败时触发；env_ 本身用 object.__getattribute__ 读，
        避免构造期间的无限递归。
        """
        if name == 'env_' or name.startswith('__'):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, 'env_'), name)
