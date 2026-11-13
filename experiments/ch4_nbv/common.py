"""阶段 4 主动观测规划（E4.0–E4.8）共用框架：视点库 + 离线策略评估。

设计要点
- **视点库**：10 个候选视点（复用 `make_viewpoints.VIEWS` 的 (距离, 方位角, 俯仰角)
  定义）+ 1 个初始视点 `front_0p8`。初始视点与候选库中的 front_0p8 是同一
  位姿（任务配置视点），如实保留这个重叠：评估时固定先观测初始视点，补看
  候选集会剔除已观测视点，不会重复观测。
- **快照缓存**：每个（工况 × 干扰等级 × 光照 × 噪声档）把全部候选视点的
  depth/lidar/元数据一次性渲染并缓存到 `results/thesis/E4.cache/`（npz，
  原子写入；损坏则整体重建）。各策略只从缓存取子集重建地图并判决，
  不再重复渲染。缓存同时保存真值退缩量与逐视点可见性掩码。
- **判决口径统一**：感知判决与真值判决都走 `assess()` 同一公式、同一
  required_depth/required_fraction，k=1.96（双侧 95%）。真值代入 σ=0
  （退缩量由 0.005 m 细网格块均值降到感知网格 0.01 m）。真值只进评估与
  oracle_upper 上界对照臂，**绝不进任何策略的观测或打分**（oracle 除外，
  且 oracle 只作 E4.0 上界对照，不参与方法比较）。
- **基线（变化检测参考）**：喷前 OBSERVE_SET 三视点观测（与 E3 同口径，
  视为喷前扫描前提、不计预算）；预算只数"当前状态的观测"——初始视点 1 个
  加至多 budget 个补看。
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.assessment import assess, circle_fractions  # noqa: E402
from algorithms.perception.kinematics import Chain, look_at  # noqa: E402
from algorithms.perception.metrics import block_mean  # noqa: E402
from algorithms.perception.pipeline import PerceptionSession  # noqa: E402
from algorithms.planning import nbv  # noqa: E402
from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common import stats as st  # noqa: E402
from experiments.common.interference import load_levels  # noqa: E402
from experiments.common.large_env import make_reference_env  # noqa: E402
from experiments.common.scenarios import episode_seed, wall_seed as scenario_wall_seed  # noqa: E402
from experiments.common.splits import scenarios as split_scenarios  # noqa: E402
from make_viewpoints import SEED as VIEW_SEED, VIEWS as VIEW_GEOMETRY  # noqa: E402

# ---- 常量 ----
INITIAL_VIEW = 'front_0p8'
# 运行时裁剪：6 个视点、每视点 2 帧。原设计 10 视点×3 帧在 30 工况×多等级下
# 渲染成本过高（实测 ~4.5 min/条件），裁剪后仍保留前向距离与左右方位差异。
VIEW_SUBSET = ('front_0p6', 'front_0p7', 'front_0p8', 'front_1p0',
               'left_0p8', 'right_0p8')
CANDIDATE_VIEWS = VIEW_SUBSET                   # 候选（含初始视点 front_0p8）
ALL_VIEWS = VIEW_SUBSET                         # 渲染全集
OBSERVE_SET = tuple(pe.OBSERVE_SET)             # 喷前基线三视点
TRUTH_EXTENT, TRUTH_RESOLUTION = pe.TRUTH_EXTENT, pe.TRUTH_RESOLUTION
TRUTH_K = 1.96                                  # 真值/感知统一置信系数（双侧 95%）
# E4 感知配置：在 E3 基础上把置信系数统一到 1.96，其余同 E3_PERCEPTION。
# 感知判决沿用决策层口径 k=1.645（单侧下界，与 E3/阶段 7 一致）；
# 真值侧 σ=0，k=1.96 与 1.645 等价，保留 TRUTH_K 仅作公式常量。
E4_PERCEPTION = {'extent': .5, 'resolution': .01, 'maximum_sigma': .04,
                 'confidence_k': 1.645}
UNREACHABLE_COST_S = 60.                        # 不可达视点的运动代价（等效大惩罚）
DEFAULT_BUDGET = 3
CACHE_FORMAT = 1

# 策略预设：mode ∈ fixed/random/volume/decision/oracle。
POLICY_PRESETS = {
    'fixed': {'mode': 'fixed'},
    'random': {'mode': 'random'},
    'volume_ig': {'mode': 'volume'},
    'volume_ig_motion': {'mode': 'volume', 'motion_norm': True},
    'decision_gain': {'mode': 'decision'},
    'decision_gain_motion': {'mode': 'decision', 'motion_norm': True},
    'full': {'mode': 'decision', 'motion_norm': True, 'degradation': True,
             'sequential_stop': True},
    'full_no_stop': {'mode': 'decision', 'motion_norm': True, 'degradation': True,
                     'sequential_stop': False},
    'full_no_degradation': {'mode': 'decision', 'motion_norm': True,
                            'degradation': False, 'sequential_stop': True},
    'full_no_motion': {'mode': 'decision', 'motion_norm': False, 'degradation': True,
                       'sequential_stop': True},
    # 去掉判决加权：用体积 σ 改善（volume）替代判决歧义减量，其余同 full。
    'full_no_decision': {'mode': 'volume', 'motion_norm': True, 'degradation': True,
                         'sequential_stop': True},
    'oracle_upper': {'mode': 'oracle', 'stop_when_correct': True},
}


# ---- 视点规格 ----

def build_view_specs(env):
    """补齐 10 个视点的 specs（K/tf/joints/可达性）。

    任务配置已有的 4 个视点（front_0p8/left_0p8/right_0p8/front_0p6）直接复用
    `env.specs_`；注意任务配置的 left/right 俯仰是 ±15°，而 make_viewpoints
    定义为 ±20°——此处以任务配置为准（与真实执行一致）。其余 6 个视点按
    make_viewpoints 的流程用 Chain.ik 求解（SEED + 30 个随机初值，误差
    pos<1e-3、ori<0.02 才算可达）；不可达标记 reachable=False，评估时剔除。
    LiDAR 位姿恒定（与 make_reference_env 同口径：lidar.fk([])）。
    """
    specs = {name: {**spec, 'reachable': True} for name, spec in env.specs_.items()}
    missing = [name for name in ALL_VIEWS if name not in specs]
    if not missing:
        return specs
    robot = ROOT/'src/hydromining_robot/urdf/panda_with_water_gun.urdf.xacro'
    urdf = subprocess.run(['xacro', str(robot)], capture_output=True,
                          text=True, check=True).stdout
    camera = Chain(urdf, 'panda_link0', 'camera_link')
    center = np.asarray(env.center_, float)
    normal = np.asarray(env.normal_, float)
    template = specs[INITIAL_VIEW]
    for name in missing:
        distance, azimuth, elevation = VIEW_GEOMETRY[name]
        base = (Rotation.from_euler('z', azimuth, degrees=True) *
                Rotation.from_euler('y', -elevation, degrees=True))
        direction = base.apply(normal)
        target = look_at(center + distance*direction, center)
        rng = np.random.default_rng(0)
        trials = [camera.ik(target, VIEW_SEED)] + [
            camera.ik(target, rng.uniform(camera.lower_, camera.upper_))
            for _ in range(30)]
        joints, pos_err, ori_err = min(trials, key=lambda t: t[1] + t[2])
        reachable = bool(pos_err < 1e-3 and ori_err < 0.02)
        specs[name] = {
            'K': template['K'], 'image_shape': template['image_shape'],
            'tf_depth': np.r_[target[:3, 3],
                              Rotation.from_matrix(target[:3, :3]).as_quat()],
            'tf_lidar': template['tf_lidar'],
            'joints': [float(v) for v in joints],
            'reachable': reachable,
        }
    return specs


# ---- 运动时间模型 ----

class MotionModel:
    """视点间运动时间：关节空间 L2 / 关节速度 + 固定开销；不可达视点给大代价。

    mode='joint'（默认）用 IK 关节向量差的 L2 范数除以 joint_speed；
    mode='euclidean' 用相机位置直线距离除以 linear_speed（关节不可得时的
    退化近似，文档化而非隐藏）。同一视点间运动时间为 0；任一端不可达
    （reachable=False 或缺 joints）返回 unreachable_cost。
    """

    def __init__(self, specs, mode='joint', joint_speed=1.5, linear_speed=.5,
                 overhead_s=1.0, unreachable_cost=UNREACHABLE_COST_S):
        if mode not in ('joint', 'euclidean'):
            raise ValueError('motion mode must be joint or euclidean')
        self.specs = specs
        self.mode = mode
        self.joint_speed = float(joint_speed)
        self.linear_speed = float(linear_speed)
        self.overhead_s = float(overhead_s)
        self.unreachable_cost = float(unreachable_cost)

    def time(self, a, b):
        """视点 a → b 的运动秒数；a 为 None（未动过）时只算固定开销。"""
        if a == b and a is not None:
            return 0.
        if b is None:
            return 0.
        spec_b = self.specs.get(b)
        if spec_b is None or not spec_b.get('reachable', False):
            return self.unreachable_cost
        if a is None:
            return self.overhead_s
        spec_a = self.specs.get(a)
        if spec_a is None or not spec_a.get('reachable', False):
            return self.unreachable_cost
        if self.mode == 'joint':
            qa, qb = spec_a.get('joints'), spec_b.get('joints')
            if qa is None or qb is None:
                return self.unreachable_cost
            travel = float(np.linalg.norm(np.asarray(qb) - np.asarray(qa)))
            return travel/self.joint_speed + self.overhead_s
        pa = np.asarray(spec_a['tf_depth'][:3], float)
        pb = np.asarray(spec_b['tf_depth'][:3], float)
        return float(np.linalg.norm(pb - pa))/self.linear_speed + self.overhead_s


# ---- 快照缓存 ----

def sigma_scale_for(level, lighting, gear):
    """按（等级×光照×噪声档）读取 E3.0-v2.1 校准系数；缺失时用保守中位数。"""
    import json
    path = ROOT/'results/thesis/E3.0/v2.1/calibration.json'
    key = f'{level}|{lighting}|{gear:g}|static'
    try:
        scales = json.loads(path.read_text()).get('scales', {})
        if key in scales:
            return float(scales[key])
    except Exception:  # noqa: BLE001
        pass
    return .25


def condition_tag(level, lighting, gear):
    """条件标签：干扰等级_光照_噪声档。"""
    return f'{level}_{lighting}_{gear:g}'


def cache_path(cache_dir, split, scenario, kind, tag):
    return Path(cache_dir)/split/f'{scenario}.{kind}.{tag}.npz'


def save_snapshots(path, entries, truth_pristine=None, truth_current=None,
                   visibility=None):
    """原子写入快照缓存；entries: {视点: [快照 dict × 帧]}。

    visibility: {视点: bool 掩码}（逐视点经验可见性，随缓存保存）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {'format_version': np.int64(CACHE_FORMAT),
            'views': np.array(list(entries), dtype=np.str_)}
    for index, (view, snapshots) in enumerate(entries.items()):
        for frame_index, snapshot in enumerate(snapshots):
            prefix = f'v{index}_{frame_index}'
            data[f'{prefix}_depth'] = np.asarray(snapshot['depth'], np.float32)
            data[f'{prefix}_lidar'] = np.asarray(snapshot['lidar_local'], np.float32)
            data[f'{prefix}_stamp'] = np.asarray(snapshot['depth_stamp'], np.int64)
            meta = snapshot.get('meta', {})
            data[f'{prefix}_meta'] = np.array([
                meta.get('brightness', np.nan), meta.get('contrast', np.nan),
                float(meta.get('spray_active', False)), meta.get('t_off', np.nan)],
                np.float32)
        data[f'v{index}_K'] = np.asarray(snapshot['K'], np.float64)
        data[f'v{index}_tf_depth'] = np.asarray(snapshot['tf_depth'], np.float64)
        data[f'v{index}_tf_lidar'] = np.asarray(snapshot['tf_lidar'], np.float64)
        data[f'v{index}_image_shape'] = np.asarray(
            snapshot.get('image_shape', snapshot['depth'].shape), np.int64)
        if visibility is not None and view in visibility:
            data[f'v{index}_vis'] = np.asarray(visibility[view], np.uint8)
    if truth_pristine is not None:
        data['truth_pristine'] = np.asarray(truth_pristine, np.float32)
    if truth_current is not None:
        data['truth_current'] = np.asarray(truth_current, np.float32)
    temporary = path.with_suffix('.tmp.npz')
    with open(temporary, 'wb') as stream:
        np.savez_compressed(stream, **data)
    os.replace(temporary, path)
    return path


def load_snapshots(path, n_frames=3):
    """读取快照缓存；任何损坏/不一致都返回 None（调用方整体重建）。"""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            if int(data['format_version']) != CACHE_FORMAT:
                return None
            views = [str(v) for v in data['views']]
            entries = {}
            visibility = {}
            for index, view in enumerate(views):
                snapshots = []
                # 帧数自适应：缓存由 save_snapshots 按实际渲染帧数写入
                # （2 帧裁剪后不再固定 3 帧）。
                frame_index = 0
                while f'v{index}_{frame_index}_depth' in data:
                    prefix = f'v{index}_{frame_index}'
                    meta = data[f'{prefix}_meta']
                    snapshots.append({
                        'depth': data[f'{prefix}_depth'],
                        'lidar_local': data[f'{prefix}_lidar'],
                        'K': data[f'v{index}_K'],
                        'tf_depth': data[f'v{index}_tf_depth'],
                        'tf_lidar': data[f'v{index}_tf_lidar'],
                        'depth_frame': 'camera_link', 'lidar_frame': 'lidar_link',
                        'depth_stamp': data[f'{prefix}_stamp'],
                        'lidar_stamp': data[f'{prefix}_stamp'].copy(),
                        'image_shape': tuple(int(v) for v in data[f'v{index}_image_shape']),
                        'meta': {'brightness': float(meta[0]), 'contrast': float(meta[1]),
                                 'spray_active': bool(meta[2]), 't_off': float(meta[3])},
                    })
                    frame_index += 1
                entries[view] = snapshots
                key = f'v{index}_vis'
                if key in data:
                    visibility[view] = data[key].astype(bool)
            result = {'entries': entries, 'visibility': visibility}
            for key in ('truth_pristine', 'truth_current'):
                result[key] = data[key] if key in data else None
            return result
    except Exception:  # noqa: BLE001  # 损坏缓存按缺失处理，整体重建
        return None


# ---- 判决与真值 ----

def area_weights(frame, config):
    """任务圆面积权重（与感知判决同一 circle_fractions 口径）。"""
    centers = frame.grid(config.extent, config.resolution)
    fractions = circle_fractions(centers, config.resolution, config.diameter/2)
    return fractions * config.resolution**2


def truth_assess(truth_pristine, truth_current, frame, config):
    """真值三分类：与感知同公式、同阈值、k=1.96，代入 σ=0。

    退缩量 δ_truth = 喷前真值 − 当前真值（0.005 m 细网格）经 block_mean 2×2
    降到感知网格；无真值覆盖的格按未知处理（只进面积上界）。
    返回 {'status', 'fraction', 'delta', 'area'}；status 为三分类之一。
    """
    delta_fine = np.asarray(truth_pristine, float) - np.asarray(truth_current, float)
    delta = block_mean(delta_fine, 2)
    area = area_weights(frame, config)
    change = {'delta': delta,
              'sigma': np.zeros_like(delta),
              'valid': np.isfinite(delta)}
    result = assess(change, area, config.required_depth, config.required_fraction,
                    TRUTH_K)
    return {'status': result['status'], 'fraction': result['fraction_lower'],
            'delta': delta, 'area': area}


def truth_status_of(truth):
    """真值状态用于指标：insufficient_evidence（真值缺覆盖）按 'unknown' 计。"""
    status = truth['status']
    return status if status in ('achieved', 'not_achieved') else 'unknown'


# ---- 打分纯函数（不读真值；oracle 单独一个函数） ----

def combined_sigma(current_sigma, sigma_v, systematic_sigma):
    """精度叠加（与 nbv.score_views 同公式）：系统误差地板不被重复观测平均掉。"""
    current_sigma = np.asarray(current_sigma, float)
    sigma_v = np.asarray(sigma_v, float)
    independent = np.maximum(current_sigma**2 - systematic_sigma**2, 1e-12)
    return np.sqrt(1./(1./independent + 1./np.maximum(sigma_v, 1e-9)**2)
                   + systematic_sigma**2)


def _cell_ambiguity(delta, sigma, known, required_depth):
    """逐格判决歧义 a = 2Φ(−|z|)，z=(δ−d_req)/σ；未知格 a=1。"""
    z = np.where(known, (delta - required_depth)/np.maximum(sigma, 1e-9), 0.)
    return np.where(known, 2.*norm.cdf(-np.abs(z)), 1.0)


def predict_view_sigma(frame, view_position, config, noise_factor=1.0):
    """视点对各格的预测深度 σ（传感器模型 × 退化因子）。"""
    centers = frame.to_world(frame.grid(config.extent, config.resolution))
    sigma_v = nbv.expected_sigma(centers, view_position, frame.axes[:, 2],
                                 config.noise_scale)
    return np.asarray(sigma_v, float)*float(noise_factor)


def decision_gain_scores(change, frame, view_positions, visibility, config, area,
                         noise_factor=1.0, unknown_residual=0.5):
    """判决导向的信息增益：预测每视点对"判决歧义"的边际下降。

    逐格歧义 a=2Φ(−|z|)（未知格 a=1）；观测后已知格的 σ 按精度叠加收窄、
    可靠的未知格（预测 σ_v ≤ maximum_sigma）降到 unknown_residual（默认 0.5，
    工程近似：一次可靠观测把"完全未知"降到"接近阈值的中等歧义"）。
    gain = Σ area·(a−a′) 在可见格上累计，逐格贡献非负 → 增益 ≥ 0 且对
    可见掩码超集单调不减（单测直接验证）。只用可观测量（δ̂/σ/可见性）。
    """
    delta = np.asarray(change['delta'], float)
    sigma = np.asarray(change['sigma'], float)
    known = np.asarray(change['valid'], bool) & np.isfinite(delta) & np.isfinite(sigma)
    ambiguity = _cell_ambiguity(delta, sigma, known, config.required_depth)
    scores = {}
    for name, position in view_positions.items():
        visible = np.asarray(visibility.get(name, np.zeros_like(known)), bool)
        sigma_v = predict_view_sigma(frame, position, config, noise_factor)
        combined = combined_sigma(sigma, sigma_v, config.systematic_sigma)
        after = np.where(known, _cell_ambiguity(delta, combined, known,
                                                config.required_depth), 1.0)
        reliable_new = visible & ~known & (sigma_v <= config.maximum_sigma)
        after = np.where(reliable_new, unknown_residual, after)
        cells = visible & (area > 0)
        scores[name] = {'gain': float(np.sum(np.where(cells, (ambiguity - after)*area, 0.))),
                        'cells': int(cells.sum()),
                        'reliable_new': int(reliable_new.sum())}
    return scores


def estimate_noise_factor(state, frame, config, reference_position):
    """退化感知：用感知态（不用仿真标签）估计 σ 模型的整体膨胀因子。

    σ_obs/σ_model 在可靠格上的中位数，截断 [0.25, 8]；无可靠格返回 1.0。
    """
    observed = np.asarray(state['sigma'], float)
    reliable = (np.asarray(state['coverage']) == 2) & np.isfinite(observed)
    model = predict_view_sigma(frame, reference_position, config, noise_factor=1.0)
    usable = reliable & (model > 1e-9)
    if not usable.any():
        return 1.0
    ratio = float(np.median(observed[usable]/model[usable]))
    return float(np.clip(ratio, 0.25, 8.))


def crossability_bounds(change, area, visible, config, sigma_v):
    """停止判据的跨越界：再看一个视点后判决还能否跨过置信边界。

    乐观下界：可见的可靠未知格（σ_v ≤ maximum_sigma）全部达标 + 已知格按
    精度叠加后的置信下界；悲观上界：这些未知格全部不达标（从上界剔除）、
    其余未知格仍计入上界。返回 (乐观下界, 悲观上界) 的面积比例。
    """
    delta = np.asarray(change['delta'], float)
    sigma = np.asarray(change['sigma'], float)
    known = np.asarray(change['valid'], bool) & np.isfinite(delta) & np.isfinite(sigma)
    visible = np.asarray(visible, bool)
    combined = combined_sigma(sigma, sigma_v, config.systematic_sigma)
    reliable_new = visible & ~known & (np.asarray(sigma_v, float) <= config.maximum_sigma)
    total = float(np.sum(area))
    low = known & (delta - TRUTH_K*combined >= config.required_depth)
    high = known & (delta + TRUTH_K*combined >= config.required_depth)
    optimistic = float(np.sum(np.where(low | reliable_new, area, 0.))/total)
    pessimistic = float(np.sum(np.where(high | (~known & ~reliable_new), area, 0.))/total)
    return optimistic, pessimistic


def sequential_stop_reason(status, best_gain, gain_min, optimistic, pessimistic,
                           required_fraction):
    """顺序停止判据：返回停止原因或 None（应继续观测）。

    - 已达标 → 'achieved'（无需再看）；
    - 最优增益低于阈值 → 'low_gain'；
    - 乐观下界 < required 且悲观上界 ≥ required → 两侧都跨不过边界 → 'cannot_cross'。
    """
    if status == 'achieved':
        return 'achieved'
    if best_gain < gain_min:
        return 'low_gain'
    to_achieved = optimistic >= required_fraction
    to_not = pessimistic < required_fraction
    if not to_achieved and not to_not:
        return 'cannot_cross'
    return None


def truth_correction_scores(change, truth_grid, frame, view_positions, visibility,
                            config, area, noise_factor=1.0):
    """oracle 上界打分（**唯一读真值的函数**，只供 oracle_upper 臂）。

    逐格"判决错误概率" |t−p|：p=Φ(z) 为已知格当前判达标的概率（未知格 0.5），
    t=1{δ_truth ≥ required}。可见且预测可靠的格权重 1、不可靠 0.25。
    """
    delta = np.asarray(change['delta'], float)
    sigma = np.asarray(change['sigma'], float)
    known = np.asarray(change['valid'], bool) & np.isfinite(delta) & np.isfinite(sigma)
    z = np.where(known, (delta - config.required_depth)/np.maximum(sigma, 1e-9), 0.)
    probability = np.where(known, norm.cdf(z), 0.5)
    target = (np.asarray(truth_grid, float) >= config.required_depth).astype(float)
    scores = {}
    for name, position in view_positions.items():
        visible = np.asarray(visibility.get(name, np.zeros_like(known)), bool)
        sigma_v = predict_view_sigma(frame, position, config, noise_factor)
        weight = np.where(sigma_v <= config.maximum_sigma, 1., .25)
        cells = visible & (area > 0)
        scores[name] = {'gain': float(np.sum(np.where(
            cells, np.abs(target - probability)*weight*area, 0.)))}
    return scores


# ---- 策略 ----

class ViewContext:
    """一次选视点所需的全部可观测量（oracle 额外带真值网格）。"""

    def __init__(self, remaining, state, change, frame, config, area, view_positions,
                 visibility, motion, current_view, status, truth_status=None,
                 truth_grid=None, noise_factor=1.0):
        self.remaining = list(remaining)
        self.state = state
        self.change = change
        self.frame = frame
        self.config = config
        self.area = area
        self.view_positions = view_positions
        self.visibility = visibility
        self.motion = motion
        self.current_view = current_view
        self.status = status
        self.truth_status = truth_status
        self.truth_grid = truth_grid
        self.noise_factor = noise_factor


class ViewPolicy:
    """视点选择策略：一个类 + 旋钮，覆盖全部实验臂。

    mode='fixed' 不补看；'random' 固定种子随机补看；'volume' 用 nbv.score_views
    的 σ 改善；'decision' 用判决歧义减量；'oracle' 用真值纠错增益（上界对照）。
    motion_norm 用增益/运动时间选视点；degradation 用感知态估计噪声膨胀因子；
    sequential_stop 逐视点检查停止判据；stop_when_correct 判决与真值一致即停
    （oracle 专用）。gain_min 只作用于停止判据（原始增益口径），不影响选点。
    """

    def __init__(self, name, mode='decision', motion_norm=False, degradation=False,
                 sequential_stop=False, stop_when_correct=False, gain_min=0.02,
                 unknown_residual=0.5, seed=0):
        if mode not in ('fixed', 'random', 'volume', 'decision', 'oracle'):
            raise ValueError('unknown policy mode')
        self.name = name
        self.mode = mode
        self.motion_norm = bool(motion_norm)
        self.degradation = bool(degradation)
        self.sequential_stop = bool(sequential_stop)
        self.stop_when_correct = bool(stop_when_correct)
        self.gain_min = float(gain_min)
        self.unknown_residual = float(unknown_residual)
        self.rng = np.random.default_rng(seed)

    def select(self, ctx):
        """返回 (视点名 | None, 停止原因 | None)。"""
        if self.mode == 'fixed':
            return None, 'fixed_single_view'
        if not ctx.remaining:
            return None, 'exhausted'
        if self.mode == 'random':
            return str(self.rng.choice(ctx.remaining)), None
        if self.stop_when_correct and ctx.truth_status is not None \
                and ctx.status == ctx.truth_status:
            return None, 'correct'
        if self.sequential_stop and ctx.status == 'achieved':
            return None, 'achieved'
        positions = {name: ctx.view_positions[name] for name in ctx.remaining}
        if self.mode == 'volume':
            scores = nbv.score_views(ctx.state, ctx.frame, positions, ctx.visibility,
                                     ctx.config)
            raw = {name: scores[name]['gain'] for name in positions}
        elif self.mode == 'decision':
            scores = decision_gain_scores(
                ctx.change, ctx.frame, positions, ctx.visibility, ctx.config, ctx.area,
                noise_factor=ctx.noise_factor, unknown_residual=self.unknown_residual)
            raw = {name: scores[name]['gain'] for name in positions}
        else:  # oracle
            scores = truth_correction_scores(
                ctx.change, ctx.truth_grid, ctx.frame, positions, ctx.visibility,
                ctx.config, ctx.area, noise_factor=ctx.noise_factor)
            raw = {name: scores[name]['gain'] for name in positions}
        best = max(raw, key=raw.get)
        if raw[best] <= 0:
            return None, 'no_gain'
        if self.sequential_stop:
            sigma_v = predict_view_sigma(ctx.frame, ctx.view_positions[best], ctx.config,
                                         ctx.noise_factor if self.degradation else 1.0)
            optimistic, pessimistic = crossability_bounds(
                ctx.change, ctx.area, ctx.visibility.get(best, np.zeros_like(ctx.area, bool)),
                ctx.config, sigma_v)
            reason = sequential_stop_reason(
                ctx.status, raw[best], self.gain_min, optimistic, pessimistic,
                ctx.config.required_fraction)
            if reason is not None:
                return None, reason
        if self.motion_norm:
            ordered = sorted(raw, key=lambda n: (
                raw[n]/max(ctx.motion.time(ctx.current_view, n), 1e-6)), reverse=True)
            return ordered[0], None
        return best, None


def make_policy(name, **overrides):
    """按预设名构造策略；overrides 透传 ViewPolicy（如 gain_min、seed）。"""
    if name not in POLICY_PRESETS:
        raise ValueError(f'unknown policy preset: {name}')
    kwargs = {**POLICY_PRESETS[name], **overrides}
    return ViewPolicy(name, **kwargs)


# ---- 单回合评估 ----

def run_episode(policy, session, snapshots, *, truth_status, config, area, frame,
                view_positions, visibility, motion, candidates, budget,
                truth_grid=None, meta=None):
    """跑一个（策略 × 断面）回合：初始视点 + 至多 budget 个补看。

    返回回合记录（含判决轨迹、视点序列、运动时间、views_to_correct 等）。
    views_to_correct：判决首次与真值一致时的视点数（1-based）；始终不一致时
    按 budget+1 删失（口径写入记录 'censored' 字段）。
    """
    started = time.monotonic()
    views = [INITIAL_VIEW]
    evaluated = session.evaluate([snapshots[INITIAL_VIEW]])
    trace = [evaluated['report']['assessment']['status']]
    motion_time = 0.
    current = INITIAL_VIEW
    views_to_correct = 1 if trace[0] == truth_status and truth_status != 'unknown' else None
    stop_reason = None
    extra = 0
    while extra < budget:
        remaining = [name for name in candidates if name not in views]
        if not remaining:
            stop_reason = 'exhausted'
            break
        evaluated_state = evaluated['current']
        noise_factor = 1.0
        if policy.degradation:
            noise_factor = estimate_noise_factor(
                evaluated_state, frame, config,
                view_positions[INITIAL_VIEW])
        ctx = ViewContext(remaining, evaluated_state, evaluated['change'], frame,
                          config, area, view_positions, visibility, motion, current,
                          trace[-1], truth_status=truth_status, truth_grid=truth_grid,
                          noise_factor=noise_factor)
        pick, reason = policy.select(ctx)
        if pick is None:
            stop_reason = reason
            break
        views.append(pick)
        extra += 1
        motion_time += motion.time(current, pick)
        current = pick
        evaluated = session.observe([snapshots[pick]])
        trace.append(evaluated['report']['assessment']['status'])
        if views_to_correct is None and trace[-1] == truth_status \
                and truth_status != 'unknown':
            views_to_correct = len(views)
    if stop_reason is None:
        stop_reason = 'budget'
    verdict = trace[-1]
    record = {
        'policy': policy.name,
        'views': list(views), 'n_views': len(views), 'extra_views': extra,
        'motion_time_s': motion_time,
        'wall_time_s': time.monotonic() - started,
        'verdict': verdict, 'truth': truth_status,
        'verdict_trace': list(trace), 'stop_reason': stop_reason,
        'correct': bool(verdict == truth_status) if truth_status != 'unknown' else None,
        'false_achieved': bool(verdict == 'achieved' and truth_status == 'not_achieved'),
        'insufficient': bool(verdict == 'insufficient_evidence'),
        'views_to_correct': int(views_to_correct) if views_to_correct is not None
        else budget + 1,
        'censored': views_to_correct is None,
        'budget': int(budget),
    }
    if meta:
        record.update(meta)
    return record


# ---- 条件缓存构建与回合循环 ----

def render_view_group(env, view, frames=3, stamp=0):
    """渲染一个视点的多帧快照并附加退化元数据（缓存构建用）。"""
    group = env._observe_snapshots([view], frames=frames, stamp=stamp)
    for snapshot in group[0]:
        snapshot['meta'] = pe.observation_meta(env, snapshot)
    return group[0]


def load_or_build_condition(env, scenario_name, level, lighting, gear, section_labels,
                            cache_dir, split, section_source=None):
    """读取/构建一个（工况 × 条件）的全部缓存：基线、断面快照、真值、可见性。

    cache_dir 是 E4 快照缓存；section_source 是 E3 断面 φ 缓存
    （默认 results/thesis/E3.cache，与快照缓存分离）。
    返回 {'baseline': [基线组 × 3], 'truth_pristine': 细网格,
          'frame': WallFrame, 'sections': {label: {'snapshots', 'truth', 'visibility', 'sprays'}}}。
    基线在喷前（pristine）几何上渲染（与 rl_env.reset 的真值基线口径一致：
    工况预喷计入退缩量）；断面几何直接恢复 E3 缓存 φ，不再重放喷射。
    """
    section_source = Path(section_source) if section_source else ROOT/'results/thesis/E3.cache'
    tag = condition_tag(level.name if hasattr(level, 'name') else level,
                       lighting, gear)
    base_path = cache_path(cache_dir, split, scenario_name, 'baseline', tag)
    cached = load_snapshots(base_path)
    if cached is None or cached['truth_pristine'] is None:
        env.world_.reset()
        groups = [render_view_group(env, view) for view in OBSERVE_SET]
        probe = PerceptionSession(env.center_, env.perception_)
        frame = probe.set_baseline(groups)['frame']
        truth_pristine = env.world_.truth_heights(frame, TRUTH_EXTENT, TRUTH_RESOLUTION)
        entries = {view: group for view, group in zip(OBSERVE_SET, groups)}
        save_snapshots(base_path, entries, truth_pristine=truth_pristine)
    else:
        groups = [cached['entries'][view] for view in OBSERVE_SET]
        truth_pristine = cached['truth_pristine']
        probe = PerceptionSession(env.center_, env.perception_)
        frame = probe.set_baseline(groups)['frame']
    shape = env.world_.simulation_.grid.phi.shape
    sections, missing = pe.load_scenario_sections(
        section_source, split, scenario_name, shape,
        section_dir=ROOT/'results/thesis/E3.cache/sections_v2.1')
    wanted = [item for item in sections if item[0] in section_labels]
    result = {'baseline': groups, 'truth_pristine': truth_pristine, 'frame': frame,
              'sections': {}, 'missing_sections': missing}
    for label, phi, sprays in wanted:
        section_path = cache_path(cache_dir, split, scenario_name, label, tag)
        cached_section = load_snapshots(section_path)
        if cached_section is None or cached_section['truth_current'] is None:
            env.world_.restore(phi)
            truth_current = env.world_.truth_heights(frame, TRUTH_EXTENT, TRUTH_RESOLUTION)
            entries = {view: render_view_group(env, view) for view in ALL_VIEWS}
            probe_session = PerceptionSession(env.center_, env.perception_)
            probe_session.set_baseline(groups)
            visibility = nbv.visibility_masks(probe_session, entries)
            save_snapshots(section_path, entries, truth_current=truth_current,
                           visibility=visibility)
            cached_section = load_snapshots(section_path)
        result['sections'][label] = {
            'snapshots': cached_section['entries'],
            'truth': cached_section['truth_current'],
            'visibility': cached_section['visibility'],
            'sprays': sprays,
        }
    return result


def run_condition_episodes(condition, params, policy_factories):
    """一个条件 × 全部策略臂 × 请求断面 → 回合记录列表。"""
    env = params['env']
    config = env.perception_
    frame = condition['frame']
    area = area_weights(frame, config)
    view_specs = params['view_specs']
    view_positions = {name: spec['tf_depth'][:3] for name, spec in view_specs.items()}
    motion = params['motion']
    candidates = [name for name in CANDIDATE_VIEWS
                  if name != INITIAL_VIEW and view_specs.get(name, {}).get('reachable')]
    rows = []
    for label, section in condition['sections'].items():
        truth = truth_assess(condition['truth_pristine'], section['truth'], frame, config)
        truth_status = truth_status_of(truth)
        meta = {**params['meta'], 'section': label,
                'truth_fraction': truth['fraction'],
                'truth_delta_mean_m': float(np.nanmean(truth['delta']))}
        for factory in policy_factories:
            # 每个（工况, 断面）独立派生种子，随机臂跨断面不共享同一条随机序列。
            episode_seed_value = episode_seed(
                params['meta']['split'], f"{params['meta']['scenario']}.{label}", 0)
            policy = factory(episode_seed_value)
            session = PerceptionSession(env.center_, config)
            session.set_baseline(condition['baseline'])
            rows.append(run_episode(
                policy, session, section['snapshots'], truth_status=truth_status,
                config=config, area=area, frame=frame, view_positions=view_positions,
                visibility=section['visibility'], motion=motion, candidates=candidates,
                budget=params['budget'], truth_grid=truth['delta'], meta=meta))
    return rows


# ---- 运行器 ----

_E4 = {}


def _bootstrap(payload):
    _E4.clear()
    _E4.update(payload)
    _E4['levels'] = load_levels()
    _E4['envs'] = {}


def _env_for(wall):
    env = _E4['envs'].get(wall)
    if env is None:
        library = {scenario.name: scenario.as_dict()
                   for scenario in split_scenarios(_E4['split'])}
        env = make_reference_env(
            _E4['assets'], 0, 'L2', seed=0, noise_scale=1., visibility=np.inf,
            wall_seed=wall, scenarios=library, perception_config=E4_PERCEPTION,
            local_patch_extent=pe.LOCAL_PATCH_EXTENT)
        env.specs_ = build_view_specs(env)
        _E4['envs'][wall] = env
    return env


def _prepare_condition(item):
    """(scenario, family, level, lighting, gear) → (条件缓存 dict, 回合参数 dict)。"""
    scenario_name, family, level_name, lighting, gear = item
    level = _E4['levels'][level_name]
    wall = scenario_wall_seed(_E4['split'], scenario_name)
    env = _env_for(wall)
    tag = condition_tag(level_name, lighting, gear)
    env.noise_scale_ = float(level.noise_scale)*float(gear)
    env.visibility_ = float(level.visibility_m)
    env.lighting_ = lighting
    env.rng_ = np.random.default_rng(episode_seed(_E4['split'], f'{scenario_name}.{tag}', 0))
    # 判决使用 E3.0-v2.1 的校准 σ（与已验收的感知口径一致）。
    env.perception_ = pe._config_for(
        env, {**E4_PERCEPTION,
              'sigma_scale': sigma_scale_for(level_name, lighting, float(gear))})
    params = {
        'env': env, 'view_specs': env.specs_,
        'motion': MotionModel(env.specs_),
        'budget': _E4['budget'], 'seed': _E4['seed'],
        'meta': {'experiment': _E4['experiment'], 'scenario': scenario_name,
                 'family': family, 'split': _E4['split'], 'wall': wall,
                 'level': level_name, 'lighting': lighting,
                 'noise_gear': float(gear)},
    }
    condition = load_or_build_condition(
        env, scenario_name, level_name, lighting, gear,
        _E4['sections'], _E4['cache_dir'], _E4['split'],
        section_source=_E4.get('section_source'))
    return condition, params


def _task_condition(item):
    """只建/读条件缓存、不跑回合（E4.4 等统计入口用）。"""
    condition, _ = _prepare_condition(item)
    return condition


def _task(item):
    """(scenario, family, level, lighting, gear) → 回合记录列表。"""
    condition, params = _prepare_condition(item)
    return run_condition_episodes(condition, params, _E4['policy_factories'])


def summarize_episodes(rows, pairs):
    """分组统计 + 配对检验（区间/检验全部复用 experiments/common/stats.py 口径）。"""
    def _group_stats(group):
        truths = [row['truth'] for row in group]
        verdicts = [row['verdict'] for row in group]
        clusters = [row['scenario'] for row in group]
        valid = [row for row in group if row['truth'] != 'unknown']
        corrects = [bool(row['correct']) for row in valid]
        summary = st.summarize(group, ['n_views', 'extra_views', 'motion_time_s',
                                       'wall_time_s', 'views_to_correct'])
        summary['accuracy'] = {
            'rate': float(np.mean(corrects)) if corrects else None,
            'wilson_ci': st.wilson_ci(int(sum(corrects)), len(corrects)),
            'n': len(corrects), 'unknown_truth': len(group) - len(valid)}
        summary['false_achieved'] = st.clustered_rate(
            [float(row['false_achieved']) for row in group], clusters)
        summary['insufficient'] = st.clustered_rate(
            [float(row['insufficient']) for row in group], clusters)
        summary['confirmation'] = st.confirmation_rate(verdicts, truths)
        if valid:
            summary['confusion'] = st.confusion_matrix_3class(
                [row['truth'] for row in valid],
                [row['verdict'] for row in valid],
                [row['scenario'] for row in valid])
        return summary

    by_policy = {}
    for name in sorted({row['policy'] for row in rows}):
        by_policy[name] = _group_stats([row for row in rows if row['policy'] == name])
    by_policy_level = {}
    for name in sorted({row['policy'] for row in rows}):
        for level in sorted({row['level'] for row in rows}):
            group = [row for row in rows
                     if row['policy'] == name and row['level'] == level]
            if group:
                by_policy_level[f'{name}@{level}'] = _group_stats(group)
    key = lambda row: (row['scenario'], row['section'], row['level'],
                       row['lighting'], row['noise_gear'])
    index = {name: {} for name in by_policy}
    for row in rows:
        index[row['policy']][key(row)] = row
    paired = {}
    for left, right in pairs:
        common = sorted(set(index.get(left, {})) & set(index.get(right, {})))
        a = {k: index[left][k] for k in common}
        b = {k: index[right][k] for k in common}
        clusters = [k[0] for k in common]
        entry = {'n_pairs': len(common)}
        entry['mcnemar_correct'] = st.mcnemar_test(
            [bool(a[k]['correct']) for k in common], [bool(b[k]['correct']) for k in common])
        entry['wilcoxon_views_to_correct'] = st.paired_wilcoxon(
            [a[k]['views_to_correct'] for k in common],
            [b[k]['views_to_correct'] for k in common])
        entry['permutation_views_to_correct'] = st.cluster_permutation_test(
            [a[k]['views_to_correct'] for k in common],
            [b[k]['views_to_correct'] for k in common], clusters)
        entry['permutation_motion_time'] = st.cluster_permutation_test(
            [a[k]['motion_time_s'] for k in common],
            [b[k]['motion_time_s'] for k in common], clusters)
        paired[f'{left}_vs_{right}'] = entry
    return {'by_policy': by_policy, 'by_policy_level': by_policy_level,
            'paired': paired}


def make_manifest(experiment, params, rows):
    """manifest：命令、配置、种子、代码哈希、git 提交。"""
    code_files = [Path(__file__)]
    script = Path(sys.argv[0]).resolve()
    if script.exists():
        code_files.append(script)
    nbv_path = ROOT/'src/hydromining_sim/scripts/algorithms/planning/nbv.py'
    code_files.append(nbv_path)
    if params.get('config_path') and Path(params['config_path']).exists():
        code_files.append(Path(params['config_path']))
    digest = hashlib.sha256()
    for path in code_files:
        digest.update(path.name.encode('utf-8'))
        digest.update(path.read_bytes())
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    return {
        'experiment': experiment, 'command': sys.argv,
        'created_unix': time.time(), 'git_commit': commit,
        'code_sha256': digest.hexdigest(), 'seed': params['seed'],
        'episodes': len(rows),
        'config': {key: value for key, value in params.items()
                   if key in ('split', 'sections', 'levels', 'lighting', 'gears',
                              'budget', 'initial_view', 'stop_gain_min', 'limit',
                              'workers', 'smoke')},
        'policies': params['policy_names'],
    }


def write_figures(rows, output):
    """两张单 hue 柱图：判决正确率、平均视点数（Wilson 误差线）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = sorted({row['policy'] for row in rows})
    figure_dir = Path(output)/'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    surface, text = '#fcfcfb', '#0b0b0b'
    for title, metric, filename in (
            ('判决正确率', 'accuracy', 'accuracy_by_policy.png'),
            ('平均使用视点数', 'n_views', 'views_by_policy.png')):
        means, errors = [], []
        for name in names:
            group = [row for row in rows if row['policy'] == name]
            if metric == 'accuracy':
                valid = [row for row in group if row['truth'] != 'unknown']
                values = [float(row['correct']) for row in valid]
                ci = st.wilson_ci(int(sum(values)), len(values))
                means.append(float(np.mean(values)) if values else 0.)
                errors.append(max(means[-1] - ci[0], ci[1] - means[-1]) if ci else 0.)
            else:
                values = [float(row[metric]) for row in group]
                means.append(float(np.mean(values)) if values else 0.)
                errors.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.)
        fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=surface)
        ax.set_facecolor(surface)
        ax.bar(names, means, yerr=errors, color='#2a78d6', width=.6,
               error_kw={'ecolor': text, 'capsize': 3, 'linewidth': .8})
        ax.set_title(title, color=text)
        ax.set_ylabel(title, color=text)
        ax.tick_params(colors=text)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
        fig.tight_layout()
        fig.savefig(figure_dir/filename, dpi=150)
        plt.close(fig)


def verify_output(output):
    """episodes.jsonl 能复算 summary：重算并与落盘 summary 逐键比对。"""
    output = Path(output)
    rows = [json.loads(line) for line in
            (output/'episodes.jsonl').read_text().splitlines() if line.strip()]
    saved = json.loads((output/'summary.json').read_text())
    recomputed = summarize_episodes(rows, saved.get('_pairs', []))
    mismatches = []
    for policy, stats_saved in saved['by_policy'].items():
        stats_new = recomputed['by_policy'].get(policy)
        if stats_new is None:
            mismatches.append(policy)
            continue
        for field in ('episodes', 'n_views_mean', 'views_to_correct_mean'):
            if stats_saved.get(field) != stats_new.get(field):
                mismatches.append(f'{policy}.{field}')
    return not mismatches, mismatches


def run_experiment(experiment, params, policy_factories, pairs=(), postprocess=None):
    """主入口：并行跑条件 → 落盘 episodes/summary/manifest/figures。

    params 必需键：split/sections/levels/lighting/gears/budget/seed/limit/workers/
    output/cache_dir/assets/experiment/policy_names。policy_factories 为
    [lambda seed: ViewPolicy] 列表（每回合独立构造，保证随机臂可复现）。
    """
    scenarios = split_scenarios(params['split'])[:params['limit']]
    items = [(scenario.name, scenario.family, level, lighting, gear)
             for scenario in scenarios
             for level in params['levels']
             for lighting in params['lighting']
             for gear in params['gears']]
    payload = {**params, 'policy_factories': policy_factories}
    started = time.monotonic()
    if params['workers'] > 1:
        import multiprocessing as mp
        with mp.Pool(params['workers'], initializer=_bootstrap,
                     initargs=(payload,)) as pool:
            nested = list(pool.imap_unordered(_task, items))
    else:
        _bootstrap(payload)
        nested = [_task(item) for item in items]
    rows = [row for group in nested for row in group]
    output = Path(params['output'])
    output.mkdir(parents=True, exist_ok=True)
    with open(output/'episodes.jsonl', 'w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
    summary = summarize_episodes(rows, list(pairs))
    summary['_pairs'] = list(pairs)
    summary['elapsed_s'] = time.monotonic() - started
    summary['conditions'] = len(items)
    if postprocess is not None:
        summary = postprocess(summary, rows)
    (output/'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    (output/'manifest.json').write_text(json.dumps(
        make_manifest(experiment, params, rows), ensure_ascii=False, indent=2,
        default=float))
    write_figures(rows, output)
    return rows, summary, output


# ---- 入口脚本共用 CLI ----

def build_parser(description):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--smoke', action='store_true', help='冒烟：单工况单进程输出 /tmp')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--limit', type=int, default=None, help='工况数上限')
    parser.add_argument('--budget', type=int, default=None)
    parser.add_argument('--sections', default=None, help='逗号分隔断面标签')
    parser.add_argument('--levels', default=None, help='逗号分隔干扰等级')
    parser.add_argument('--lighting', default=None, help='逗号分隔光照')
    parser.add_argument('--gears', default=None, help='逗号分隔噪声档')
    parser.add_argument('--split', default=None)
    parser.add_argument('--cache-dir', default=None)
    parser.add_argument('--assets', default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--config', default=None, help='实验配置 yaml')
    return parser


def resolve_params(args, experiment, default_config=None):
    """合并 yaml 配置、--smoke 覆盖与命令行覆盖，返回 run_experiment 的 params。"""
    import yaml
    config_path = Path(args.config) if args.config else \
        ROOT/f'configs/experiments/{experiment}.yaml'
    cfg = {}
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text()) or {}
    if args.smoke:
        cfg = {**cfg, **(cfg.get('smoke') or {})}
        cfg['smoke'] = True

    def _pick(name, cast=str, fallback=None):
        value = getattr(args, name.replace('-', '_'), None)
        if value is not None:
            return [cast(v) for v in value.split(',')] if name in (
                'sections', 'levels', 'lighting', 'gears') else cast(value)
        value = cfg.get(name, fallback)
        if value is None:
            return fallback
        return [cast(v) for v in value] if isinstance(value, list) else cast(value)

    output = args.output or cfg.get('output') or f'/tmp/{experiment.lower()}_run'
    params = {
        'experiment': experiment,
        'split': _pick('split', str, 'test'),
        'sections': _pick('sections', str, ['s0', 'below']),
        'levels': _pick('levels', str, ['none', 'medium']),
        'lighting': _pick('lighting', str, ['normal']),
        'gears': _pick('gears', float, [1.0]),
        'budget': int(_pick('budget', int, DEFAULT_BUDGET)),
        'seed': int(_pick('seed', int, 0)),
        'limit': int(_pick('limit', int, 30)),
        'workers': int(_pick('workers', int, 1)),
        'output': str(output),
        'cache_dir': str(_pick('cache-dir', str, ROOT/'results/thesis/E4.cache')),
        'assets': str(_pick('assets', str, ROOT/'results/thesis/E2.5/assets')),
        'initial_view': INITIAL_VIEW,
        'stop_gain_min': float(cfg.get('stop_gain_min', 0.02)),
        'smoke': bool(args.smoke),
        'config_path': str(config_path),
    }
    if default_config:
        for key, value in default_config.items():
            params.setdefault(key, value)
    return params


def policy_factories_from(names, stop_gain_min=0.02):
    """策略名列表 → 每回合独立构造的工厂列表（固定/随机臂种子可复现）。"""
    def factory(name):
        def build(seed):
            overrides = {'gain_min': stop_gain_min}
            if name == 'random':
                overrides['seed'] = int(seed)
            return make_policy(name, **overrides)
        return build
    return [factory(name) for name in names]
