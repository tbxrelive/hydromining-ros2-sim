"""训练用的观测降采样包装（E5.1-v2 诊断后新增，默认关闭）。

`FastHeightfieldEnv` 的 v3 观测是 25×25×6 图层 + 6 标量 = 3756 维。相对
MLP 256×256 来说输入层参数接近 100 万，在 5 万步量级的训练里很难泛化；
E5.1 实测 DDPG/TD3 的 Actor 直接饱和到动作边界。这里把图层部分用双线性
重采样降到 `grid×grid`，标量尾部保持不变——语义不变，只是分辨率变粗。

本包装只在实验层使用：`fast_heightfield.py` 在 sim-v2 锁内，不改它。
`scale=1` 时逐位返回原观测。
"""
import numpy as np
from scipy.ndimage import zoom

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # 允许未装 gym 的环境导入

    class _Gym:
        pass

    gym = _Gym
    spaces = None

LAYERS = 6
SCALARS = 6


def _split_observation(obs):
    """把观测拆成 (图层块, 标量数, 边长)。

    v3 是 side²×6 + 6；带 --safety-obs 时标量数是 7。这里按"去掉标量后能被
    6 整除且开方为整数"反推，避免在包装里写死维度。
    """
    size = int(np.asarray(obs).size)
    for scalars in (7, 6):
        base = size-scalars
        if base <= 0 or base % LAYERS:
            continue
        side = int(round(np.sqrt(base/LAYERS)))
        if side*side*LAYERS == base:
            return base, scalars, side
    raise ValueError(f'unexpected observation size {size}')


def downsample_observation(obs, grid=13):
    """把图层块双线性重采样到 grid×grid，标量尾部原样保留。"""
    obs = np.asarray(obs, np.float32)
    base, scalars, side = _split_observation(obs)
    if grid == side:
        return obs
    layers = obs[:base].reshape(side, side, LAYERS)
    small = zoom(layers, (grid/side, grid/side, 1), order=1)
    return np.r_[small.reshape(-1), obs[base:]].astype(np.float32)


class DownsampleObs(gym.Wrapper if hasattr(gym, 'Wrapper') else object):
    """把观测图层降到 grid×grid；action 空间与奖励完全不变。"""

    def __init__(self, env, grid=13):
        super().__init__(env)
        self.grid_ = int(grid)
        _, scalars, _ = _split_observation(np.zeros(env.observation_space.shape[0]))
        size = self.grid_**2*LAYERS+scalars
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(size,), dtype=np.float32)

    def observation(self, obs):
        return downsample_observation(obs, self.grid_)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.observation(obs), reward, terminated, truncated, info

    def __getattr__(self, name):
        """未定义属性（_map_heights、rule_action 等）转发给内部环境。"""
        if name == 'env' or name.startswith('__'):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, 'env'), name)


class DeficitHint(gym.ObservationWrapper if hasattr(gym, 'ObservationWrapper') else object):
    """在观测末尾追加"当前缺口最大格"的归一化坐标（2 维）。

    E5.1-v2 实测：MLP 直接从 25×25 的图层里学 argmax 选点在 6 万步内学不会
    （SAC 覆盖率停在 0.55、24 步在同一处打穿）。这里把选点所需的"目标位置"
    作为人工特征显式给出——动作仍由网络自己决定，只是不必再从图像里学
    argmax。坐标按任务半径归一化，与动作的 (u, v) 同一量纲。
    """

    def __init__(self, env, grid=25, extent=.5, radius=.2):
        super().__init__(env)
        self.grid_ = int(grid)
        self.extent_ = float(extent)
        self.radius_ = float(radius)
        size = env.observation_space.shape[0]+2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(size,), dtype=np.float32)

    def observation(self, obs):
        obs = np.asarray(obs, np.float32)
        base, _scalars, side = _split_observation(obs)
        layers = obs[:base].reshape(side, side, LAYERS)
        deficit, region = layers[..., 4], layers[..., 5]
        score = np.where(region > 0, deficit, -np.inf)
        if not np.isfinite(score).any() or np.max(score) <= 0:
            return np.r_[obs, 0., 0.].astype(np.float32)
        row, col = np.unravel_index(int(np.argmax(score)), score.shape)
        # 列 -> u（横向），行 -> v（纵向）；居中后按任务半径归一化。
        u = ((col+0.5)/side-0.5)*self.extent_/self.radius_
        v = ((row+0.5)/side-0.5)*self.extent_/self.radius_
        return np.r_[obs, np.clip(u, -1.5, 1.5), np.clip(v, -1.5, 1.5)].astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.observation(obs), reward, terminated, truncated, info

    def __getattr__(self, name):
        if name == 'env' or name.startswith('__'):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, 'env'), name)


class FixedDuration(gym.ActionWrapper if hasattr(gym, 'ActionWrapper') else object):
    """把三维动作 (u, v, duration) 压成二维 (u, v)，时长固定。

    E5.1-v2 诊断：SAC 在三维动作上学到了"每步只喷 2 s"的局部最优——短喷射
    成本低、单步回报不吃亏，但要三步才抵一次规则喷射，128 步预算内永远达
    不到 50 mm。这里先只学"往哪喷"，验证选点子问题可学；时长仍由规则给。
    """

    def __init__(self, env, duration=6.):
        super().__init__(env)
        self.duration_ = float(duration)
        self.action_space = spaces.Box(low=-1., high=1., shape=(2,), dtype=np.float32)

    def action(self, action):
        u, v = np.clip(np.asarray(action, float)[:2], -1., 1.)
        return np.array([u, v, (self.duration_-5.)/3.], dtype=np.float32)

    def __getattr__(self, name):
        """未定义属性（_map_heights、rule_action 等）转发给内部环境。"""
        if name == 'env' or name.startswith('__'):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, 'env'), name)
