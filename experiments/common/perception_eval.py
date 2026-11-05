"""阶段 3 共用：L2 分层观测、断面生成、逐格误差记录与覆盖率网格。

设计要点
- **状态与干扰解耦**：每个工况用真值缺口贪心喷射（只构造状态，不进感知）
  生成 0 / 50% / 100% 三个断面；同一断面下用不同干扰等级观测，使重建误差
  只随干扰变化。断面几何与感知配置无关，可跨实验缓存复用。
- **真值口径**：真值在 0.005 m 网格上计算退缩量，再经 `block_mean` 2×2 块均值
  降到感知网格 0.01 m（格心对齐），与感知 δ̂ 逐格比较。
- **记录**：每行 JSON 是断面摘要；逐格数组（δ̂、σ、valid、真值 δ）存 `cells/*.npz`，
  供 E3.0 拟合/独立验收与 E3.3 混淆矩阵离线复算，不需要重跑仿真。

E3-v2 断面生成（修订计划第 4 节）
- 从旧缓存的 S50 几何继续原贪心喷射（确定性，与原轨迹相同），**每一发保存
  几何快照**并记录真值达标比例；按区间挑选阈值下方 [0.80, 0.90) 与阈值上方
  [0.90, 0.95] 断面；难判负样本从 S50 单独跑（目标 0.96×required=4.8 cm、
  推到 97% 面积）。
- 新快照缓存为 `<工况>.shots.npz` / `<工况>.hard.npz`（format_version=2、
  带 kind 字段），与旧 S0/S50/S100 缓存 `<工况>.npz` 命名和格式都可区分；
  旧缓存继续有效，阶段三真值仍从同一 φ 读取。
- 验证集与测试集都做；某工况跳过某区间时记录为缺失；每类断面总数 ≥ 30，
  不够时从训练集以外的工况补足并在报告写明方法（`plan_supplement`）。
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception.config import PerceptionConfig  # noqa: E402
from algorithms.perception.frames import (  # noqa: E402
    backproject_depth, transform_points)
from algorithms.perception.metrics import block_mean  # noqa: E402
from algorithms.perception.pipeline import PerceptionSession  # noqa: E402
from algorithms.perception.sensor_model import (  # noqa: E402
    camera_image_quality, extinction)
from algorithms.planning.surrogate import spray_target_tcp  # noqa: E402
from experiments.common.large_env import make_reference_env  # noqa: E402
from experiments.common.scenarios import as_shots, episode_seed  # noqa: E402
from experiments.common.splits import scenarios as split_scenarios  # noqa: E402
from experiments.common.splits import seeds as split_seeds  # noqa: E402
from experiments.common.splits import FAMILIES, generate as generate_scenario  # noqa: E402
from experiments.common.stats import (confirmation_rate, coverage_rate,  # noqa: E402
                                      percentile, rmse, summarize)

OBSERVE_SET = ['front_0p8', 'left_0p8', 'right_0p8']
TRUTH_EXTENT, TRUTH_RESOLUTION = .5, .005
# 局部模拟补丁：任务配置为 0.72 m；25 号粗糙墙面在 0.72 m 下体素超过 3M 上限，
# 统一收到 0.70 m（仍覆盖任务圆 ±0.2 m 与射流半宽 0.111 m，核在边界外为零）。
LOCAL_PATCH_EXTENT = .70
# E3.0 拟合用的 σ 倍率网格：覆盖 0.05–4.0，步长 0.05。
# 下界取到 0.05：合成噪声下高度图 σ 偏保守（约 14 mm 对实际 4–6 mm），
# 校准系数可能小于 1，网格必须能在 1 以下找到覆盖率 0.95 的交点。
COVERAGE_SCALES = tuple(np.round(np.arange(.05, 4.01, .05), 2))
STAGES = (0., .5, 1.)
SUMMARY_METRICS = ('rmse_m', 'p95_m', 'coverage_raw', 'valid_fraction',
                   'fraction_lower', 'truth_fraction')
VERDICTS = ('achieved', 'not_achieved', 'insufficient_evidence')
# E3 的基础感知配置：除任务三项外，唯一偏离默认值的是 maximum_sigma。
# 依据：合成传感器噪声（noise_scale=1，即 E2.3 的基准档）下，1 cm 格的高度图
# σ 中位数约 14 mm、90 分位约 22 mm（这是"格内表面起伏"的保守量，不是均值的
# 标准误）；默认上限 0.01 m 只剩 9% 可靠格。取 0.04 m 后无干扰约 100%、中干扰
# 约 90% 可靠；判决仍用 δ−1.645σ，并由 E3.0 按等级校准 σ 的尺度。
E3_PERCEPTION = {'extent': .5, 'resolution': .01, 'maximum_sigma': .04}
# 局部喷射序列的最大累计退缩：超过壁厚的 70% 即停止，防止 L2 打穿。
MAX_RETREAT_FRACTION = .70
# 断面目标：贪心把每个格推到 5.5 cm（1.1×required）。留 10% 余量是因为感知 δ̂
# 在阈值附近会低估约 1–2 mm；只推到 5.0 cm 时"真值达标"也几乎无法被判达标。
ORACLE_TARGET_FACTOR = 1.1
ORACLE_GOAL_FRACTION = .97
# ---- E3-v2 新断面（修订计划第 4 节） ----
# 阈值下方/上方区间（按真值达标比例）；下方半开、上方闭区间。
SECTION_INTERVALS = {'below': (.80, .90), 'above': (.90, .95)}
SECTION_LABELS = ('s0', 's50', 's100', 'below', 'above', 'hard')
# v2.1 七类：near_above（5.E：旧 hard 类改名，接近阈值的达标样本，用于确认率）。
SECTION_LABELS_V21 = SECTION_LABELS + ('near_above',)
# 旧三断面沿用 stage 字段（0 / 0.5 / 1）；新断面无 stage，按 SECTION_LABELS 排序。
SECTION_STAGE = {'s0': 0., 's50': .5, 's100': 1.}
# 难判负样本：目标深度 0.96×required（5 cm 阈下 4.8 cm），推到 97% 面积。
HARD_TARGET_FACTOR = .96
HARD_GOAL_FRACTION = .97
# 每类断面的最低总数；不够时从训练集以外的工况补足（plan_supplement）。
MIN_SECTIONS_PER_CLASS = 30


def scenario_dict(scenarios):
    """场景库 -> 环境构造所需的 {名称: {'shots': ...}}。"""
    return {scenario.name: {'shots': as_shots(scenario)} for scenario in scenarios}


def scenario_index(name):
    """从 `sc_<split>_<序号>` 取序号（与 scenarios._scenario_index 同义）。"""
    return int(name.rsplit('_', 1)[-1])


def replay_shots(env, shots):
    """在 L2 替身世界上直接重放喷射（跳过逐步评估，省时）。"""
    for u, v, duration in shots:
        tcp = spray_target_tcp(env.frame_, np.array([u, v]), -env.normal_, env.standoff_)
        env.world_.spray_tcp(tcp, env.pressure_, duration)


def _is_budget_error(error):
    return 'wall-time budget' in str(error) or 'Computation exceeded' in str(error)


def reset_scenario(env, seed, scenario_name, attempts=4):
    """带重试的 reset：工况预喷可能在并发下超过 180 s 墙钟预算。

    预算失败时世界状态不变；整个 reset 从头再来即可（先回到初始几何）。
    重试之间短暂退避，降低同一时段的 CPU 竞争。
    """
    for attempt in range(attempts):
        try:
            return env.reset(seed=seed, options={'scenario': scenario_name})
        except ValueError as error:
            if not _is_budget_error(error) or attempt == attempts-1:
                raise
            time.sleep(4. + 4.*np.random.default_rng(attempt).random())


def spray_with_retry(env, shots, attempts=3):
    """带重试的喷射；预算耗尽且重试无效时返回 False（断面停在上一发）。"""
    for attempt in range(attempts):
        try:
            replay_shots(env, shots)
            return True
        except ValueError as error:
            message = str(error)
            if 'Through-cut' in message:
                raise
            if not _is_budget_error(error) or attempt == attempts-1:
                return False
            time.sleep(4. + 4.*np.random.default_rng(attempt).random())


def oracle_trajectory(env, start_phi=None, max_shots=80,
                      goal_fraction=ORACLE_GOAL_FRACTION,
                      target_factor=ORACLE_TARGET_FACTOR, count_offset=0.):
    """真值缺口贪心喷射轨迹：每一发保存几何快照与真值达标比例（E3-v2 第 4 节）。

    只用真值构造**状态**，不参与感知与判决。不用 L0 规则序列重放的原因：
    L2 单发深度比 L0 浅约 10%，且 L2 会话参考系由观测拟合、与任务法向差约 5°，
    重放的喷射点会错位，无法像 L0 那样在同一位置累积到 5 cm；贪心补齐则每发都用
    L2 真值现场决策，累积行为与 L0 的规则一致。

    贪心目标为 `target_factor × required`（默认 5.5 cm）：感知 δ̂ 在阈值附近
    低估约 1–2 mm，只推到 5.0 cm 时"真值达标"也几乎到不了判决达标。
    停止条件：区域达到目标的比例 ≥ goal_fraction、最大累计退缩超过壁厚 70%
    （L2 局部 Level Set 无自遮挡衰减，需要防打穿）、或达到 max_shots。

    Args:
        start_phi: 起始几何快照（如缓存的 S50）；None 表示从当前世界出发。
        count_offset: 喷射计数偏移（续跑 S50 之后时传 S50 的累计发数）。

    Returns:
        字典：'phis' 含起始快照（每发之后追加一个）、'truth_fractions' 与
        'phis' 等长（每发后记录真值达标比例，最后一项是收尾状态的比例）、
        'counts' 等长（各快照对应的累计发数）、'shots' 本轮实际发数、
        'through_cut' 是否因打穿/预算中断。
    """
    pristine = np.asarray(env.pristine_, float)
    local = env.frame_.grid(TRUTH_EXTENT, TRUTH_RESOLUTION)
    radius = env.perception_.diameter/2
    region = np.linalg.norm(local[..., :2], axis=-1) <= radius
    margin = np.linalg.norm(local[..., :2], axis=-1) <= radius + .1
    required = env.perception_.required_depth
    target = float(target_factor)*required
    limit = MAX_RETREAT_FRACTION*float(env.cfg_['wall_thickness_m'])
    if start_phi is not None:
        env.world_.restore(start_phi)
    phis = [env.world_.snapshot_phi()]
    counts = [float(count_offset)]
    # 每轮循环开头测量一次，恰好对应当前快照 phis[shots]；退出时与 phis 等长。
    truth_fractions = []
    shots, through_cut = 0, False
    while True:
        heights = np.asarray(env.world_.truth_heights(
            env.frame_, TRUTH_EXTENT, TRUTH_RESOLUTION), float)
        delta = pristine - heights
        truth_fractions.append(float(np.mean(delta[region] >= required)))
        if np.mean(delta[region] >= target) >= goal_fraction:
            break
        if np.nanmax(delta[margin]) > limit:
            through_cut = True
            break
        if shots >= max_shots:
            break
        deficit = np.where(region, target - np.nan_to_num(delta, nan=-np.inf),
                           -np.inf)
        flat = int(np.nanargmax(deficit))
        uv = local.reshape(-1, 3)[flat, :2]
        duration = float(np.clip(6.*max(float(deficit.ravel()[flat]), 0.)/required,
                                 2., 8.))
        try:
            accepted = spray_with_retry(env, [(float(uv[0]), float(uv[1]), duration)])
        except ValueError:
            through_cut = True
            break
        if not accepted:
            # 单发超出 180 s 墙钟预算且重试无效：断面停在上一发，真值以实际几何为准。
            through_cut = True
            break
        shots += 1
        phis.append(env.world_.snapshot_phi())
        counts.append(float(count_offset + shots))
    return {'phis': phis, 'truth_fractions': truth_fractions, 'counts': counts,
            'shots': shots, 'through_cut': through_cut}


def oracle_stages(env, stages=STAGES, max_shots=80, goal_fraction=ORACLE_GOAL_FRACTION,
                  target_factor=ORACLE_TARGET_FACTOR):
    """0 / 50% / 100% 三断面几何快照（oracle_trajectory 的取三帧封装）。"""
    trajectory = oracle_trajectory(env, max_shots=max_shots,
                                   goal_fraction=goal_fraction,
                                   target_factor=target_factor)
    phis, shots = trajectory['phis'], trajectory['shots']
    if shots < 2:
        return [phis[0]], [0.], trajectory['through_cut']
    indices = [0, shots//2, shots]
    return [phis[index] for index in indices], [float(index) for index in indices], \
        trajectory['through_cut']


def truth_delta_fine(env):
    """当前世界相对喷前真值的 0.005 m 网格退缩量，以及覆盖是否完整。"""
    before = np.asarray(env.pristine_, float)
    after = np.asarray(env.world_.truth_heights(env.frame_, TRUTH_EXTENT,
                                                TRUTH_RESOLUTION), float)
    return before - after, np.isfinite(before) & np.isfinite(after)


def truth_status(env, delta_fine, coverage_fine):
    """真值三分类（与感知判决同一 required_depth/fraction 口径）。"""
    config = env.perception_
    local = env.frame_.grid(TRUTH_EXTENT, TRUTH_RESOLUTION)
    region = np.linalg.norm(local[..., :2], axis=-1) <= config.diameter/2
    if not coverage_fine[region].all():
        return 'unknown', None
    fraction = float(np.mean(delta_fine[region] >= config.required_depth))
    status = 'achieved' if fraction >= config.required_fraction else 'not_achieved'
    return status, fraction


def stage_arrays(env, evaluated):
    """把一次评估整理成逐格数组（真值降到感知网格）。

    面积权重按**会话坐标系**计算并随数组落盘，保证 E3.3 离线复算与在线判决
    逐位一致（会话参考系由观测拟合，不能事后用任务法向重建）。
    """
    from algorithms.perception.assessment import circle_fractions

    config = env.perception_
    delta_fine, coverage_fine = truth_delta_fine(env)
    truth = block_mean(delta_fine, 2)
    local = env.frame_.grid(config.extent, config.resolution)
    region = np.linalg.norm(local[..., :2], axis=-1) <= config.diameter/2
    centers = evaluated['surface'].centers_
    area = circle_fractions(centers, config.resolution, config.diameter/2) * \
        config.resolution**2
    change = evaluated['change']
    if change['delta'].shape != truth.shape:
        raise ValueError('perception grid and truth grid do not align')
    arrays = {
        'delta': np.asarray(change['delta'], np.float32),
        'sigma': np.asarray(change['sigma'], np.float32),
        'valid': np.asarray(change['valid'], np.uint8),
        'truth': np.asarray(truth, np.float32),
        'region': np.asarray(region, np.uint8),
        'area': np.asarray(area, np.float32),
    }
    known = region & change['valid'] & np.isfinite(truth) & np.isfinite(change['delta'])
    return arrays, known


def record_stage(env, evaluated, arrays, known, meta, cells_dir, tag):
    """写一行断面摘要并保存逐格数组。"""
    config = env.perception_
    delta_fine, coverage_fine = truth_delta_fine(env)
    status, truth_fraction = truth_status(env, delta_fine, coverage_fine)
    report = evaluated['report']['assessment']
    error = (arrays['delta'].astype(float) - arrays['truth'].astype(float))[known]
    sigma = arrays['sigma'].astype(float)[known]
    coverage_grid = [coverage_rate(error, sigma, k=1.96*scale)
                     if error.size else None for scale in COVERAGE_SCALES]
    region = arrays['region'].astype(bool)
    record = {
        **meta, 'truth': status, 'truth_fraction': truth_fraction,
        'verdict': report['status'],
        'fraction_lower': report['fraction_lower'],
        'fraction_upper': report['fraction_upper'],
        'coverage': report['coverage'],
        'valid_fraction': float(known.sum()/region.sum()),
        'cells': int(error.size),
        'rmse_m': rmse(error), 'p95_m': percentile(np.abs(error), 95),
        'coverage_raw': coverage_rate(error, sigma, k=1.96),
        'coverage_grid': coverage_grid,
        'cells_file': None,
    }
    if cells_dir is not None:
        cells_dir = Path(cells_dir)
        cells_dir.mkdir(parents=True, exist_ok=True)
        name = f'{tag}.npz'
        np.savez_compressed(cells_dir/name, **arrays)
        record['cells_file'] = name
    return record


def run_condition(env, scenario, stage_phis, counts, meta, cells_dir=None,
                  stages=STAGES, through_cut=False):
    """一个 (工况 × 干扰 × 变体) 条件：逐个断面恢复几何并观测。"""
    observation, info = reset_scenario(env, meta['seed'], scenario.name)
    records = []
    tag = f"{meta['variant']}_{meta['level']}_{meta['noise_gear']:g}_{scenario.name}"
    evaluated = env.last_evaluated_
    arrays, known = stage_arrays(env, evaluated)
    records.append(record_stage(env, evaluated, arrays, known,
                                {**meta, 'scenario': scenario.name, 'family': scenario.family,
                                 'stage': 0., 'sprays_applied': 0},
                                cells_dir, f'{tag}_s0'))
    for index in range(1, len(stage_phis)):
        if index >= len(stages):
            break
        env.world_.restore(stage_phis[index])
        evaluated = env.session_.evaluate(
            env._observe_snapshots(OBSERVE_SET, stamp=200 + 100*index))
        arrays, known = stage_arrays(env, evaluated)
        records.append(record_stage(
            env, evaluated, arrays, known,
            {**meta, 'scenario': scenario.name, 'family': scenario.family,
             'stage': stages[index], 'sprays_applied': counts[index]},
            cells_dir, f'{tag}_s{index}'))
    if through_cut:
        records[-1]['through_cut'] = True
    return records


def build_wall_envs(assets, split, walls, fidelity='L2', seed=0):
    """按墙面各建一个 L2 环境，供多个工况/干扰条件下复用。"""
    library = scenario_dict(split_scenarios(split))
    return {wall: install_observation_meta(make_reference_env(
                assets, 0, fidelity, seed=seed, wall_seed=wall, scenarios=library,
                local_patch_extent=LOCAL_PATCH_EXTENT))
            for wall in walls}


def _config_for(env, overrides):
    """以 E3 基础配置为底，叠加变体覆盖。"""
    config = {'diameter': env.perception_.diameter,
              'required_depth': env.perception_.required_depth,
              'required_fraction': env.perception_.required_fraction}
    config.update(E3_PERCEPTION)
    config.update(overrides)
    return PerceptionConfig.from_dict(config)


# ---- 在线退化元数据（E3-v2.1 5.D：sigma_source=degradation） ----
# 快照元数据由实验层写入、感知管线只读：相机亮度/对比度用 camera_image_quality
# 代替真实图像统计（局限：仿真无 RGB 通道）；喷射状态与停喷时间来自条件表。
# 管线不访问仿真器内部状态，见 perception/degradation.py。
_META_RAY_STRIDE = 16  # t_mean 估算的像素抽样步长（性能取舍，非精度口径）


def set_spray_state(env, mist, mist_t_on, mist_t_off=None):
    """记录喷射状态与停喷后时间（只写环境属性，供快照元数据读取）。

    约定与 frame_degradation_features 一致：喷射中或从未喷射 t_off=inf。
    mist_t_off 为 None 表示仍在喷射（或从未喷射）；有限值表示停喷后秒数。
    """
    active = bool(mist is not None and mist_t_on > 0 and mist_t_off is None)
    stopped = bool(mist is not None and mist_t_on > 0 and mist_t_off is not None)
    env.spray_active_ = active
    env.spray_t_off_ = float(mist_t_off) if stopped else float('inf')


def observation_meta(env, snapshot):
    """单帧快照的退化元数据：亮度/对比度/喷射状态/停喷后时间。

    t_mean 按 environment.degrade_snapshot 的约定：平均单程透过率
    exp(−(β·r + od))，β=extinction(visibility)，od 为雾团光学厚度（world 系
    射线，与 surrogate.render_depth 的雾口径一致）；只对抽样射线计算以控成本。
    """
    lighting = getattr(env, 'lighting_', 'normal')
    depth = np.asarray(snapshot['depth'], float)
    points = backproject_depth(depth, snapshot['K'])
    ranges = np.linalg.norm(points, axis=-1)
    sample_range = ranges[::_META_RAY_STRIDE, ::_META_RAY_STRIDE]
    valid = np.isfinite(sample_range) & (sample_range > 0)
    if valid.any():
        beta = extinction(getattr(env, 'visibility_', np.inf))
        rr = sample_range[valid]
        od = 0.0
        mist = getattr(env, 'mist_', None)
        amplitude = float(getattr(env, 'mist_amplitude_', 0.))
        if mist is not None and amplitude > 0.:
            # 传感器系命中点 → world 射线（原点为相机位置），雾光学厚度同渲染口径。
            sub = points[::_META_RAY_STRIDE, ::_META_RAY_STRIDE][valid]
            pose = np.asarray(snapshot['tf_depth'], float)
            world = transform_points(sub, pose)
            origin = np.broadcast_to(pose[:3], world.shape)
            directions = (world - origin) / rr[:, None]
            t_on = float(getattr(env, 'mist_t_on_', 0.))
            od = mist.optical_depth(origin, directions, rr,
                                    amplitude=amplitude, t_on=t_on)
        t_mean = float(np.mean(np.exp(-(beta * rr + od))))
    else:
        t_mean = 1.0
    brightness, contrast = camera_image_quality(lighting, t_mean)
    return {'brightness': brightness, 'contrast': contrast,
            'spray_active': bool(getattr(env, 'spray_active_', False)),
            't_off': float(getattr(env, 'spray_t_off_', np.inf))}


def install_observation_meta(env):
    """给环境挂观测元数据钩子：`_observe_snapshots` 产出的快照追加 `meta` 键。

    基线快照在 env.reset 内部生成（rl_env 不可改），不经实验层显式调用点，
    故统一在观测入口挂钩写入。挂钩只做纯计算（不耗随机数），fixed σ 路径
    输出与不挂钩逐位一致。
    """
    if getattr(env, 'observation_meta_installed_', False):
        return env
    original = env._observe_snapshots

    def annotated(names, frames=3, stamp=0):
        groups = original(names, frames=frames, stamp=stamp)
        for group in groups:
            for snapshot in group:
                snapshot['meta'] = observation_meta(env, snapshot)
        return groups

    env._observe_snapshots = annotated
    env.observation_meta_installed_ = True
    return env


# ---- 工况级并行与断面几何缓存 ----
# 世界几何只由（墙面、工况、真值贪心喷射）决定，与干扰等级和感知配置无关：
# 每个工况生成一次三断面 phi，写入磁盘缓存，E3.1/E3.2 共用，避免重复喷射
# （L2 单发喷射约 15–45 s，一个工况 20–40 发）。
_WORKER = {}


def _worker_bootstrap(assets, split, level_names, gears, variant_specs, output,
                      stages, max_shots, seed, calibrated_scales, limit, phi_cache):
    """工作进程初始化：重建等级、场景库与条件表。"""
    from experiments.common.interference import load_levels
    levels_all = load_levels()
    levels = {name: levels_all[name] for name in level_names}
    walls = tuple(split_seeds(split))
    library = scenario_dict(split_scenarios(split))
    scenario_list = split_scenarios(split)
    if limit is not None:
        scenario_list = scenario_list[:limit]
    names = [scenario.name for scenario in scenario_list]
    scenarios = {scenario.name: scenario for scenario in scenario_list}
    conditions = [(name, gear, variant, overrides)
                  for name in level_names for gear in gears
                  for variant, overrides in variant_specs.items()]
    _WORKER.clear()
    _WORKER.update({
        'assets': assets, 'split': split, 'walls': walls, 'library': library,
        'scenarios': scenarios, 'names': names, 'levels': levels,
        'conditions': conditions, 'output': Path(output),
        'cells_dir': Path(output)/'cells', 'stages': tuple(stages),
        'max_shots': max_shots, 'seed': seed,
        'calibrated_scales': calibrated_scales,
        'phi_cache': Path(phi_cache), 'envs': {},
    })
    Path(output, 'cells').mkdir(parents=True, exist_ok=True)
    return names


def _worker_env(wall):
    """按墙面复用的 L2 环境；每进程最多保留 2 个（每个约 1.2 GB 体素内存）。"""
    envs = _WORKER['envs']
    env = envs.get(wall)
    if env is None:
        if len(envs) >= 2:
            envs.pop(next(iter(envs)))
        env = install_observation_meta(make_reference_env(
            _WORKER['assets'], 0, 'L2', seed=_WORKER['seed'], wall_seed=wall,
            scenarios=_WORKER['library'], local_patch_extent=LOCAL_PATCH_EXTENT))
        envs[wall] = env
    return env


def _phi_cache_path(scenario_name, cache_dir=None, split=None):
    """旧版 S0/S50/S100 缓存路径（`<工况>.npz`）；缓存目录可显式指定。"""
    cache = Path(cache_dir) if cache_dir is not None else _WORKER['phi_cache']
    return cache/(split if split is not None else _WORKER['split'])/f'{scenario_name}.npz'


def _load_or_build_phis(env, scenario, stages, cache_dir=None, split=None,
                        overrides=None, max_shots=None):
    """读缓存或生成三断面 phi；缓存按墙面几何形状校验。

    缓存写入是原子的（临时文件 + os.replace）；读取失败（上次被杀留下的
    半写文件）时删除并重建，不让一个坏文件终止整个采集。
    cache_dir / split / overrides / max_shots 默认取 _WORKER 的矩阵设置，
    断面生成（E3-v2）显式传入以复用同一份旧缓存。
    """
    split = split if split is not None else _WORKER['split']
    path = _phi_cache_path(scenario.name, cache_dir, split)
    shape = env.world_.simulation_.grid.phi.shape
    if path.exists():
        try:
            with np.load(path) as data:
                count = int(data['n'])
                phis = [data[f'phi_{index}'] for index in range(count)]
                counts = [float(value) for value in data['counts'][:count]]
                through_cut = bool(data['through_cut'])
            if phis and phis[0].shape == shape:
                return phis, counts, through_cut
        except Exception:  # noqa: BLE001 —— 半写/损坏缓存直接重建
            path.unlink(missing_ok=True)
    env.noise_scale_ = 0.
    env.visibility_ = np.inf
    if overrides is None:
        overrides = next(iter(_WORKER['conditions']))[3]
    env.perception_ = _config_for(env, overrides)
    if max_shots is None:
        max_shots = _WORKER['max_shots']
    reset_scenario(env, episode_seed(split, scenario.name, 0), scenario.name)
    phis, counts, through_cut = oracle_stages(env, stages, max_shots)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + '.tmp.npz')
    with open(temporary, 'wb') as handle:
        np.savez_compressed(handle, n=len(phis), through_cut=through_cut,
                            counts=np.asarray(counts[:len(phis)], float),
                            **{f'phi_{index}': np.asarray(phi, np.float32)
                               for index, phi in enumerate(phis)})
    temporary.replace(path)
    return phis, counts, through_cut


def _worker_scenario(scenario_name):
    """一个工况的全部条件；返回 (工况名, 记录列表)。"""
    state = _WORKER
    scenario = state['scenarios'][scenario_name]
    index = scenario_index(scenario_name)
    wall = state['walls'][index % len(state['walls'])]
    env = _worker_env(wall)
    phis, counts, through_cut = _load_or_build_phis(env, scenario, state['stages'])
    records = []
    for level_name, gear, variant, overrides in state['conditions']:
        level = state['levels'][level_name]
        env.noise_scale_ = level.noise_scale*gear
        env.visibility_ = level.visibility_m
        overrides = dict(overrides)
        if state['calibrated_scales'] is not None:
            overrides.update({'sigma_scale': float(
                state['calibrated_scales'][level_name][str(gear)]), 'calibrated': True})
        env.perception_ = _config_for(env, overrides)
        meta = {'level': level_name, 'noise_gear': gear, 'variant': variant,
                'wall': wall, 'seed': episode_seed(state['split'], scenario_name, 0)}
        records.extend(run_condition(env, scenario, phis, counts, meta,
                                     state['cells_dir'], state['stages'], through_cut))
    return scenario_name, records


def run_matrix(assets, split, levels, gears, variants, output, stages=STAGES,
               max_shots=80, limit=None, progress=print, calibrated_scales=None,
               workers=1, phi_cache=None):
    """全矩阵运行：工况 × 等级 × 噪声档 × 变体。返回所有断面记录。

    levels: {名称: InterferenceLevel}；variants: {名称: PerceptionConfig 覆盖字典}。
    calibrated_scales 为 {等级: {噪声档: sigma_scale}}；提供时所有变体都使用
    E3.0 冻结的校准系数并把 report.calibrated 置真。
    工况级并行（workers>1，fork）；每个工况一次真值贪心喷射生成三断面 phi，
    缓存到 `results/thesis/E3.cache/<split>/`，E3.1/E3.2 共用。
    limit 只用于冒烟（限制工况数），正式运行不要设置。
    """
    output = Path(output)
    level_names = list(levels)
    variant_specs = {name: dict(values) for name, values in variants.items()}
    phi_cache = Path(phi_cache) if phi_cache is not None else ROOT/'results/thesis/E3.cache'
    init_args = (str(assets), split, level_names,
                 [float(gear) for gear in gears], variant_specs, str(output),
                 tuple(stages), int(max_shots), int(0), calibrated_scales,
                 limit, str(phi_cache))
    started = time.monotonic()
    if workers > 1:
        import multiprocessing as mp
        context = mp.get_context('fork')
        records, done = [], 0
        with context.Pool(workers, initializer=_worker_bootstrap,
                          initargs=init_args) as pool:
            for name, rows in pool.imap_unordered(_worker_scenario, _names(init_args)):
                records.extend(rows)
                done += 1
                if progress is not None:
                    progress(f'[{name}] 完成（{done} 个工况），累计 '
                             f'{time.monotonic()-started:.0f} s')
    else:
        names = _worker_bootstrap(*init_args)
        records = []
        for done, scenario_name in enumerate(names, start=1):
            scenario_name, rows = _worker_scenario(scenario_name)
            records.extend(rows)
            if progress is not None:
                progress(f'[{scenario_name}] 完成（{done}/{len(names)}），累计 '
                         f'{time.monotonic()-started:.0f} s')
    records.sort(key=lambda row: (row['scenario'], row['level'],
                                  row['noise_gear'], row['variant'], row['stage']))
    return records


def _names(init_args):
    """父进程侧重算工况名列表（与工作进程一致）。"""
    split, limit = init_args[1], init_args[10]
    names = [scenario.name for scenario in split_scenarios(split)]
    return names[:limit] if limit is not None else names


def write_run(output, records, manifest):
    """统一三件套：manifest / rows.jsonl / summary.json。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'rows.jsonl').write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in records) + '\n')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return output


def summarize_records(records, keys=('level', 'noise_gear', 'variant')):
    """按等级/噪声档/变体分组给出均值±标准差与三分类计数。"""
    groups = {}
    for row in records:
        key = tuple(row[name] for name in keys)
        groups.setdefault(key, []).append(row)
    summary = {}
    for key, rows in groups.items():
        block = summarize(rows, SUMMARY_METRICS)
        for status in VERDICTS:
            block[f'verdict_{status}'] = int(sum(row['verdict'] == status for row in rows))
        block['truth_counts'] = {status: int(sum(row['truth'] == status for row in rows))
                                 for status in VERDICTS + ('unknown',)}
        # 确认率（第 5 节第 4 条）：判 achieved 断面数 ÷ 真值达标断面数。
        confirmation = confirmation_rate([row['verdict'] for row in rows],
                                         [row['truth'] for row in rows])
        block['confirmation_rate'] = confirmation['rate']
        block['confirmation_hits'] = confirmation['hits']
        block['confirmation_denominator'] = confirmation['denominator']
        block['cells_total'] = int(sum(row['cells'] for row in rows))
        # E3-v2 第 5 节第 4 条：确认率 = 判 achieved 断面数 ÷ 真值达标断面数。
        block['confirmation_rate'] = confirmation_rate(
            [row['verdict'] for row in rows], [row['truth'] for row in rows])
        # 键里浮点用 %g，保证 1.0 记为 '1'，与绘图脚本一致。
        summary['|'.join(f'{value:g}' if isinstance(value, float) else str(value)
                         for value in key)] = block
    return summary


# ---- E3-v2：断面生成与观测（修订计划第 4 节） ----
SECTION_CACHE_FORMAT = 2


def section_cache_path(scenario_name, split, cache_dir, kind):
    """断面轨迹缓存路径：`<cache_dir>/<split>/<工况>.shots.npz|.hard.npz`。

    与旧版 S0/S50/S100 缓存（`<工况>.npz`，无 format_version）命名与格式均可区分，
    旧缓存继续有效。
    """
    return Path(cache_dir)/split/f'{scenario_name}.{kind}.npz'


def save_section_cache(path, kind, trajectory):
    """原子写入断面轨迹缓存（format_version=2）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + '.tmp.npz')
    with open(temporary, 'wb') as handle:
        np.savez_compressed(
            handle, format_version=SECTION_CACHE_FORMAT, kind=kind,
            n=len(trajectory['phis']),
            counts=np.asarray(trajectory['counts'], float),
            truth_fractions=np.asarray(trajectory['truth_fractions'], float),
            through_cut=trajectory['through_cut'], shots=trajectory['shots'],
            **{f'phi_{index}': np.asarray(phi, np.float32)
               for index, phi in enumerate(trajectory['phis'])})
    temporary.replace(path)


def load_section_cache(path, kind, shape):
    """读取断面轨迹缓存；缺失、损坏、kind 不符或形状不符时返回 None。"""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            if ('format_version' not in data or
                    int(data['format_version']) != SECTION_CACHE_FORMAT):
                return None
            if str(data['kind']) != kind:
                return None
            count = int(data['n'])
            phis = [data[f'phi_{index}'] for index in range(count)]
            if not phis or phis[0].shape != shape:
                return None
            return {
                'phis': phis,
                'counts': [float(value) for value in data['counts'][:count]],
                'truth_fractions': [float(value)
                                    for value in data['truth_fractions'][:count]],
                'through_cut': bool(data['through_cut']),
                'shots': int(data['shots']),
            }
    except Exception:  # noqa: BLE001 —— 半写/损坏缓存按缺失处理
        return None


def interval_hit(label, fraction):
    """真值达标比例是否落在指定断面区间；below 半开、above 闭。"""
    low, high = SECTION_INTERVALS[label]
    return low <= fraction < high if label == 'below' else low <= fraction <= high


def select_interval_sections(truth_fractions):
    """按区间挑选断面：below 取最大（最接近 0.90 未达标），above 取最小。"""
    below = [index for index, value in enumerate(truth_fractions)
             if interval_hit('below', value)]
    above = [index for index, value in enumerate(truth_fractions)
             if interval_hit('above', value)]
    return {'below': max(below, key=lambda i: truth_fractions[i]) if below else None,
            'above': min(above, key=lambda i: truth_fractions[i]) if above else None}


def assemble_sections(legacy, shots, hard, legacy_counts=None, near_above=None):
    """装配断面（缺失如实记录），返回 (sections, missing)。

    sections[label] 含 phi、累计发数与来源；legacy 断面的 truth_fraction 由
    生成 worker 在恢复几何后精确计算。
    near_above（5.E：旧 hard 类改名，接近阈值的达标样本，用于确认率）为可选
    参数：传入轨迹时装配 near_above 断面，缺省（None）时保持旧六类行为不变。
    """
    sections, missing = {}, {}
    for label, index in (('s0', 0), ('s50', 1), ('s100', 2)):
        if legacy is not None and index < len(legacy):
            sections[label] = {
                'phi': legacy[index],
                'sprays_applied': float(legacy_counts[index]) if legacy_counts else None,
                'truth_fraction': None, 'source': 'legacy'}
        else:
            missing[label] = '旧缓存缺少该断面'
    picked = select_interval_sections(shots['truth_fractions']) if shots else {}
    for label in ('below', 'above'):
        index = picked.get(label)
        if index is None:
            missing[label] = '贪心轨迹未经过该区间'
        else:
            sections[label] = {
                'phi': shots['phis'][index],
                'sprays_applied': float(shots['counts'][index]),
                'truth_fraction': float(shots['truth_fractions'][index]),
                'source': 'shots'}
    if hard and hard['phis']:
        sections['hard'] = {
            'phi': hard['phis'][-1],
            'sprays_applied': float(hard['counts'][-1]),
            'truth_fraction': float(hard['truth_fractions'][-1]),
            'source': 'hard'}
    else:
        missing['hard'] = '难判负轨迹为空'
    if near_above is not None:
        # near_above：接近阈值的达标样本（决策 D6）。轨迹约定同 hard：
        # phis[-1] 为选中快照（生成端在末尾追加选中发的副本）。
        if near_above['phis']:
            sections['near_above'] = {
                'phi': near_above['phis'][-1],
                'sprays_applied': float(near_above['counts'][-1]),
                'truth_fraction': float(near_above['truth_fractions'][-1]),
                'source': 'near_above'}
        else:
            missing['near_above'] = 'near_above 轨迹为空'
    return sections, missing


def plan_supplement(class_counts, min_per_class=MIN_SECTIONS_PER_CLASS, max_extra=12):
    """统计各类断面缺口；一个补足工况可能同时填上多类，故取最大缺口。"""
    shortfall = {label: max(0, int(min_per_class) - int(class_counts.get(label, 0)))
                 for label in SECTION_LABELS}
    needed = max(shortfall.values()) if shortfall else 0
    return {'shortfall': shortfall, 'needed': int(min(needed, max_extra)),
            'capped': needed > max_extra}


def supplement_scenarios(count, start=0, splits=('val', 'test')):
    """确定性补足工况：只用验证/测试墙面，序号接在各划分现有工况之后。

    与 wall_seed 的轮转约定一致：family = FAMILIES[(index // 墙面数) % 5]，
    wall = walls[index % 墙面数]；同 (count, start) 必得同一批工况。
    """
    if count <= 0:
        return []
    walls_by_split = {split: tuple(split_seeds(split)) for split in splits}
    base = {split: len(split_scenarios(split)) for split in splits}
    result = []
    for order in range(int(count)):
        split = splits[order % len(splits)]
        index = base[split] + (int(start) + order)//len(splits)
        walls = walls_by_split[split]
        wall = walls[index % len(walls)]
        family = FAMILIES[(index//len(walls)) % len(FAMILIES)]
        result.append((generate_scenario(split, family, index, wall), wall))
    return result


def truth_fraction_at(env):
    """当前世界的区域真值达标比例（required_depth 口径，用于断面挑选）。"""
    pristine = np.asarray(env.pristine_, float)
    heights = np.asarray(env.world_.truth_heights(
        env.frame_, TRUTH_EXTENT, TRUTH_RESOLUTION), float)
    local = env.frame_.grid(TRUTH_EXTENT, TRUTH_RESOLUTION)
    region = np.linalg.norm(local[..., :2], axis=-1) <= env.perception_.diameter/2
    return float(np.mean((pristine - heights)[region] >=
                         env.perception_.required_depth))


# ---- 断面生成：工况级并行 ----
_SECTION = {}


def _section_items(splits, supplement):
    """(工况名, 划分, 墙面) 列表：库内工况 + 补足工况。"""
    items = []
    for split in splits:
        walls = tuple(split_seeds(split))
        for scenario in split_scenarios(split):
            index = scenario_index(scenario.name)
            items.append((scenario.name, split, walls[index % len(walls)]))
    items.extend((scenario.name, split, wall) for scenario, wall in supplement)
    return items


def _section_env(split, wall):
    """断面生成用的 L2 环境；每进程最多保留 2 个。"""
    envs = _SECTION.setdefault('envs', {})
    key = (split, wall)
    env = envs.get(key)
    if env is None:
        if len(envs) >= 2:
            envs.pop(next(iter(envs)))
        env = install_observation_meta(make_reference_env(
            _SECTION['assets'], 0, 'L2', wall_seed=wall,
            scenarios=scenario_dict(split_scenarios(split)),
            local_patch_extent=LOCAL_PATCH_EXTENT))
        envs[key] = env
    return env


def _section_scenario(name, split, wall):
    """库内工况直接取库对象；补足工况按确定性规则重建。"""
    for scenario in split_scenarios(split):
        if scenario.name == name:
            return scenario
    walls = tuple(split_seeds(split))
    index = scenario_index(name)
    family = FAMILIES[(index//len(walls)) % len(FAMILIES)]
    return generate_scenario(split, family, index, wall)


def _section_bootstrap(assets, splits, supplement, cache_dir, section_dir,
                       legacy_max_shots, continuation_shots, hard_shots):
    _SECTION.clear()
    _SECTION.update({'assets': assets, 'splits': tuple(splits),
                     'cache_dir': Path(cache_dir), 'section_dir': Path(section_dir),
                     'legacy_max_shots': int(legacy_max_shots),
                     'continuation_shots': continuation_shots,
                     'hard_shots': int(hard_shots), 'envs': {}})
    return _section_items(tuple(splits), supplement)


def _section_worker(item):
    """一个工况：旧断面 + 逐发快照续跑 + 难判负样本，返回断面清单。"""
    name, split, wall = item
    scenario = _section_scenario(name, split, wall)
    env = _section_env(split, wall)
    env.noise_scale_ = 0.
    env.visibility_ = np.inf
    env.perception_ = _config_for(env, {})
    reset_scenario(env, episode_seed(split, name, 0), name)
    legacy, legacy_counts, legacy_through = _load_or_build_phis(
        env, scenario, STAGES, cache_dir=_SECTION['cache_dir'], split=split,
        overrides={}, max_shots=_SECTION['legacy_max_shots'])
    shape = env.world_.simulation_.grid.phi.shape
    shots_path = section_cache_path(name, split, _SECTION['section_dir'], 'shots')
    trajectory = load_section_cache(shots_path, 'shots', shape)
    if trajectory is None:
        start = legacy[1] if len(legacy) > 1 else legacy[0]
        offset = float(legacy_counts[1]) if len(legacy_counts) > 1 else 0.
        remaining = _SECTION['continuation_shots']
        if remaining is None:
            remaining = max(0, _SECTION['legacy_max_shots'] - int(offset))
        trajectory = oracle_trajectory(env, start_phi=start,
                                       max_shots=int(remaining),
                                       count_offset=offset)
        save_section_cache(shots_path, 'shots', trajectory)
    matches_s100 = None
    if len(legacy) > 2 and trajectory['phis']:
        # 起点是 float32 缓存，续跑结果与旧 S100 只作近似核对。
        matches_s100 = bool(np.allclose(trajectory['phis'][-1], legacy[2],
                                        rtol=0., atol=1e-5))
    hard_path = section_cache_path(name, split, _SECTION['section_dir'], 'hard')
    hard = load_section_cache(hard_path, 'hard', shape)
    if hard is None:
        start = legacy[1] if len(legacy) > 1 else legacy[0]
        hard = oracle_trajectory(env, start_phi=start,
                                 target_factor=HARD_TARGET_FACTOR,
                                 goal_fraction=HARD_GOAL_FRACTION,
                                 max_shots=_SECTION['hard_shots'])
        save_section_cache(hard_path, 'hard', hard)
    sections, missing = assemble_sections(legacy, trajectory, hard, legacy_counts)
    for section in sections.values():
        env.world_.restore(section['phi'])
        delta_fine, coverage_fine = truth_delta_fine(env)
        status, fraction = truth_status(env, delta_fine, coverage_fine)
        section['truth'] = status
        section['truth_fraction'] = fraction
    return {
        'split': split, 'scenario': name, 'wall': wall, 'family': scenario.family,
        'legacy_counts': [float(value) for value in legacy_counts],
        'legacy_through_cut': legacy_through,
        'shots': trajectory['shots'], 'matches_s100': matches_s100,
        'hard_shots': hard['shots'], 'hard_through_cut': hard['through_cut'],
        'sections': {label: {key: value for key, value in section.items()
                             if key != 'phi'}
                     for label, section in sections.items()},
        'missing': missing,
    }


def run_section_generation(assets, output, splits=('val', 'test'), supplement_count=0,
                           supplement_start=0, cache_dir=None, section_dir=None,
                           legacy_max_shots=80, continuation_shots=None, hard_shots=80,
                           workers=1, limit=None, progress=print):
    """生成 E3-v2 六类断面并写 rows/summary；返回 (rows, summary)。

    cache_dir 读旧 S0/S50/S100 缓存；section_dir 写新轨迹缓存（默认同目录）。
    冒烟时可把 section_dir 指到临时目录，避免半成品轨迹污染正式缓存。
    """
    output = Path(output)
    cache_dir = Path(cache_dir) if cache_dir is not None else output.parent
    section_dir = Path(section_dir) if section_dir is not None else cache_dir
    supplement = supplement_scenarios(supplement_count, supplement_start, splits)
    init_args = (str(assets), tuple(splits),
                 [(scenario.name, split, wall) for scenario, wall in supplement],
                 str(cache_dir), str(section_dir), int(legacy_max_shots),
                 continuation_shots, int(hard_shots))
    items = _section_items(tuple(splits), supplement)
    if limit is not None:
        items = items[:limit]
    started = time.monotonic()
    rows = []
    if workers > 1:
        import multiprocessing as mp
        context = mp.get_context('fork')
        with context.Pool(workers, initializer=_section_bootstrap,
                          initargs=init_args) as pool:
            for index, row in enumerate(pool.imap_unordered(_section_worker, items), 1):
                rows.append(row)
                if progress is not None:
                    progress(f'[{row["scenario"]}] 断面完成（{index}/{len(items)}），'
                             f'累计 {time.monotonic()-started:.0f} s')
    else:
        serial = _section_bootstrap(*init_args)
        if limit is not None:
            serial = serial[:limit]
        for index, item in enumerate(serial, 1):
            row = _section_worker(item)
            rows.append(row)
            if progress is not None:
                progress(f'[{row["scenario"]}] 断面完成（{index}/{len(serial)}），'
                         f'累计 {time.monotonic()-started:.0f} s')
    rows.sort(key=lambda row: (row['split'], row['scenario']))
    counts = {label: sum(1 for row in rows if label in row['sections'])
              for label in SECTION_LABELS}
    summary = {
        'experiment': 'E3-sections', 'splits': list(splits),
        'scenarios': len(rows), 'class_counts': counts,
        'supplement': {'count': supplement_count, 'start': supplement_start,
                       'scenarios': [scenario.name for scenario, _ in supplement]},
        'matches_s100_fraction': (sum(1 for row in rows if row['matches_s100']) /
                                  max(1, sum(1 for row in rows
                                             if row['matches_s100'] is not None))),
        'missing_counts': {label: int(sum(1 for row in rows
                                          if label in row.get('missing', {})))
                           for label in SECTION_LABELS},
        'wall_time_s': time.monotonic()-started,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output/'rows.jsonl').write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n')
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (output/'manifest.json').write_text(json.dumps({
        'experiment': 'E3-sections（E3-v2 第 4 节）',
        'inputs': {'legacy_cache': str(cache_dir), 'legacy_max_shots': legacy_max_shots,
                   'continuation_shots': continuation_shots, 'hard_shots': hard_shots},
        'note': '旧几何缓存由旧求解器生成；阶段三只用它构造状态，真值从同一 φ 读取。',
    }, indent=2, ensure_ascii=False))
    return rows, summary


def _selected_shot_index(path):
    """读取 hard 轨迹的选中发下标；无该字段（旧缓存）按 0 处理（视为有效）。"""
    try:
        with np.load(path) as data:
            if 'selected_index' in data:
                return int(data['selected_index'])
    except Exception:  # noqa: BLE001
        pass
    return 0


def load_scenario_sections(cache_dir, split, scenario_name, shape, section_dir=None):
    """只读装配断面（缺失跳过），按 SECTION_LABELS_V21 顺序返回列表与缺失表。

    cache_dir 读旧 S0/S50/S100；section_dir 读新轨迹（默认同 cache_dir）。
    v2.1（section_dir 与 cache_dir 不同，如 sections_v2.1）时：
    hard 只认 section_dir 的新难判负轨迹，**不**回落旧 hard（旧 hard 的语义是
    near_above，回落会把达标样本混进难判负类别，F2）；near_above 优先读
    section_dir 的补生成缓存，缺失时用旧 hard 缓存（决策 D6：旧 hard 改名
    near_above，旧文件不删不改）。
    """
    cache_dir = Path(cache_dir)
    section_dir = Path(section_dir) if section_dir is not None else cache_dir
    legacy_path = cache_dir/split/f'{scenario_name}.npz'
    legacy, counts = None, None
    if legacy_path.exists():
        try:
            with np.load(legacy_path) as data:
                count = int(data['n'])
                legacy = [data[f'phi_{index}'] for index in range(count)]
                counts = [float(value) for value in data['counts'][:count]]
            if legacy and legacy[0].shape != shape:
                legacy, counts = None, None
        except Exception:  # noqa: BLE001
            legacy, counts = None, None
    def _load_kind(kind, fallback=True, require_selected=False):
        # section_dir 优先（如 sections_v2.1 的新 hard）；fallback=True 时缺失
        # 回落 cache_dir 旧缓存（shots 的旧续跑轨迹仍可复用）。section_dir 与
        # cache_dir 相同时行为与旧版一致。require_selected=True 时，
        # selected_index<0 的轨迹（条件凑不上、未选中任何一发）按缺失处理，
        # 不能把末发几何当成难判负断面消费。
        directories = (section_dir, cache_dir) if fallback else (section_dir,)
        for directory in directories:
            path = section_cache_path(scenario_name, split, directory, kind)
            trajectory = load_section_cache(path, kind, shape)
            if trajectory is not None:
                if require_selected and _selected_shot_index(path) < 0:
                    continue
                return trajectory
        return None
    shots = _load_kind('shots')
    hard = _load_kind('hard', fallback=section_dir == cache_dir,
                      require_selected=True)
    near_above = _load_kind('near_above', fallback=False)
    if near_above is None and section_dir != cache_dir:
        # 旧 hard 轨迹（目标 4.8 cm、97% 面积）是 near_above 的来源（5.E 缓存契约）。
        near_above = load_section_cache(
            section_cache_path(scenario_name, split, cache_dir, 'hard'), 'hard', shape)
    if near_above is None:
        # 显式传空轨迹：装配层如实记录 missing，不静默丢类别。
        near_above = {'phis': [], 'counts': [], 'truth_fractions': [],
                      'through_cut': False, 'shots': 0}
    sections, missing = assemble_sections(legacy, shots, hard, counts, near_above)
    ordered = [(label, sections[label]['phi'], sections[label]['sprays_applied'])
               for label in SECTION_LABELS_V21 if label in sections]
    return ordered, missing


def run_sections_condition(env, scenario, sections, meta, cells_dir=None,
                           lighting='normal', mist=None, mist_amplitude=1.0,
                           mist_t_on=0.0, mist_t_off=None,
                           lidar_false_return_gain=1.0, reset=True,
                           baseline_phi=None):
    """一个条件：七类断面逐个恢复几何并观测（s0 用喷射前基线几何）。

    观测条件（光照、动态水雾阶段、双回波折减）通过环境属性透传给快照；
    默认值与改动前一致。mist_t_off 为停喷后秒数（None=仍在喷射/从未喷射），
    与 mist_t_on 一起进快照元数据（喷射状态、停喷时间，D2 第 4 条）。
    reset=False 时复用当前会话基线（同一"等级×光照×
    噪声档"下不同动态阶段共享喷射前基线，动态阶段只改变当前观测）。
    此时 s0 行必须显式恢复 baseline_phi（调用方在 reset 后取得的喷射前几何），
    否则会沿用上一阶段末断面的几何，污染 fog 设计后续阶段的 s0 行。
    """
    env.lighting_ = lighting
    env.mist_ = mist
    env.mist_amplitude_ = float(mist_amplitude)
    env.mist_t_on_ = float(mist_t_on)
    set_spray_state(env, mist, float(mist_t_on), mist_t_off)
    env.lidar_false_return_gain_ = float(lidar_false_return_gain)
    meta = {**meta, 'lighting': lighting, 'mist_amplitude': float(mist_amplitude)}
    if reset:
        reset_scenario(env, meta['seed'], scenario.name)
        baseline_phi = env.world_.snapshot_phi()
    records = []
    stage_of = {'s0': 0., 's50': .5, 's100': 1.}
    tag = (f"{meta['variant']}_{meta['level']}_{meta['lighting']}_"
           f"{meta['noise_gear']:g}_{meta['fog_phase']}_{scenario.name}")
    for order, (label, phi, sprays) in enumerate(sections):
        if label == 's0':
            if baseline_phi is not None:
                env.world_.restore(baseline_phi)
        else:
            env.world_.restore(phi)
        evaluated = env.session_.evaluate(
            env._observe_snapshots(OBSERVE_SET, stamp=200 + 100*order))
        arrays, known = stage_arrays(env, evaluated)
        records.append(record_stage(
            env, evaluated, arrays, known,
            {**meta, 'scenario': scenario.name, 'family': scenario.family,
             'section': label, 'stage': stage_of.get(label),
             'sprays_applied': 0. if sprays is None else sprays},
            cells_dir, f'{tag}_{label}'))
    return records


def run_variants_condition(env, scenario, sections, variants, meta, cells_dir=None,
                           lighting='normal', mist=None, mist_amplitude=1.0,
                           mist_t_on=0.0, mist_t_off=None,
                           lidar_false_return_gain=1.0):
    """同一批渲染快照喂给多个变体（第 5 节第 6 条：后处理变体不重新渲染）。

    每个断面只渲染一次；每个变体建独立的 PerceptionSession，共用同一份
    基线快照与断面快照流。观测条件与单变体路径一致（mist_t_off 语义同
    run_sections_condition，进快照元数据）。
    """
    env.lighting_ = lighting
    # 基线为喷射前、无雾；动态水雾只作用于断面的当前观测（与单变体路径一致）。
    env.mist_ = None
    env.mist_amplitude_ = 0.
    env.mist_t_on_ = 0.
    set_spray_state(env, None, 0., None)
    env.lidar_false_return_gain_ = float(lidar_false_return_gain)
    meta = {**meta, 'lighting': lighting, 'mist_amplitude': float(mist_amplitude)}
    reset_scenario(env, meta['seed'], scenario.name)
    phi0 = env.world_.snapshot_phi()
    baseline = env._observe_snapshots(OBSERVE_SET, stamp=0)
    env.mist_ = mist
    env.mist_amplitude_ = float(mist_amplitude)
    env.mist_t_on_ = float(mist_t_on)
    set_spray_state(env, mist, float(mist_t_on), mist_t_off)
    frames = {}
    for order, (label, phi, _) in enumerate(sections):
        if label != 's0':
            env.world_.restore(phi)
        frames[label] = env._observe_snapshots(OBSERVE_SET, stamp=200 + 100*order)
    records = []
    stage_of = {'s0': 0., 's50': .5, 's100': 1.}
    for variant, overrides in variants.items():
        env.perception_ = _config_for(env, overrides)
        env.session_ = PerceptionSession(env.center_, env.perception_)
        env.session_.set_baseline(baseline)
        for label, phi, sprays in sections:
            env.world_.restore(phi0 if label == 's0' else phi)
            evaluated = env.session_.evaluate(frames[label])
            arrays, known = stage_arrays(env, evaluated)
            records.append(record_stage(
                env, evaluated, arrays, known,
                {**meta, 'variant': variant, 'scenario': scenario.name,
                 'family': scenario.family, 'section': label,
                 'stage': stage_of.get(label),
                 'sprays_applied': 0. if sprays is None else sprays},
                cells_dir,
                f"{variant}_{meta['level']}_{meta['lighting']}_"
                f"{meta['noise_gear']:g}_{meta['fog_phase']}_"
                f"{scenario.name}_{label}"))
    return records



# ---- E3-v2：断面观测矩阵（P4） ----
# 条件 = 背景等级 × 光照 × 噪声档 × 动态水雾阶段；每个条件观测六类断面。
FOG_PHASES = (('static', None, None), ('spray', 10., None), ('stop_0', 10., 0.),
              ('stop_2', 10., 2.), ('stop_5', 10., 5.), ('stop_10', 10., 10.),
              ('stop_20', 10., 20.))
_SECTION_MATRIX = {}


def _matrix_bootstrap(assets, split, level_names, lighting_names, gears, phases,
                      cache_dir, section_dir, output, overrides=None, variant='full'):
    from experiments.common.interference import load_levels
    levels_all = load_levels()
    scenario_list = split_scenarios(split)
    _SECTION_MATRIX.clear()
    _SECTION_MATRIX.update({
        'assets': assets, 'split': split,
        'walls': tuple(split_seeds(split)),
        'library': scenario_dict(scenario_list),
        'scenarios': {scenario.name: scenario for scenario in scenario_list},
        'names': [scenario.name for scenario in scenario_list],
        'levels': {name: levels_all[name] for name in level_names},
        'lighting': tuple(lighting_names), 'gears': tuple(gears),
        'phases': tuple(phases), 'cache_dir': Path(cache_dir),
        'section_dir': Path(section_dir), 'cells_dir': Path(output)/'cells',
        'overrides': dict(overrides or {}), 'variant': variant,
        'envs': {}})
    Path(output, 'cells').mkdir(parents=True, exist_ok=True)
    return _SECTION_MATRIX['names']


def _matrix_env(wall):
    envs = _SECTION_MATRIX['envs']
    env = envs.get(wall)
    if env is None:
        if len(envs) >= 2:
            envs.pop(next(iter(envs)))
        env = install_observation_meta(make_reference_env(
            _SECTION_MATRIX['assets'], 0, 'L2', wall_seed=wall,
            scenarios=_SECTION_MATRIX['library'],
            local_patch_extent=LOCAL_PATCH_EXTENT))
        envs[wall] = env
    return env


def _matrix_scenario(name):
    """一个工况的全部条件：六类断面 × 等级 × 光照 × 噪声档 × 动态阶段。"""
    state = _SECTION_MATRIX
    scenario = state['scenarios'][name]
    index = scenario_index(name)
    wall = state['walls'][index % len(state['walls'])]
    env = _matrix_env(wall)
    env.perception_ = _config_for(env, state.get('overrides') or {})
    # 先 reset 一次建立会话参考系（frame_），再读缓存与锚定雾团；
    # 每个条件内部还会 reset 一次以重建该条件下的基线。
    env.noise_scale_ = 0.
    env.visibility_ = np.inf
    reset_scenario(env, episode_seed(state['split'], name, 0), name)
    shape = env.world_.simulation_.grid.phi.shape
    sections, missing = load_scenario_sections(
        state['cache_dir'], state['split'], name, shape, state['section_dir'])
    if not sections:
        return name, [], {'missing': missing, 'reason': 'no sections'}
    from algorithms.perception.sensor_model import WaterMist
    mist = WaterMist(impact=env.frame_.origin, normal=env.normal_,
                     jet_dir=-env.normal_, seed=20261103)
    records = []
    for level_name, level in state['levels'].items():
        for lighting in state['lighting']:
            for gear in state['gears']:
                # 同一"等级×光照×噪声档"只重建一次基线（喷射前、无雾），
                # 动态阶段仅改变当前观测，不从雾中重建基线。
                env.noise_scale_ = level.noise_scale*gear
                env.visibility_ = level.visibility_m
                env.lighting_ = lighting
                env.mist_ = None
                env.mist_amplitude_ = 0.
                env.mist_t_on_ = 0.
                set_spray_state(env, None, 0., None)
                reset_scenario(env, episode_seed(state['split'], name, 0), name)
                # 记录喷射前几何：后续动态阶段的 s0 行显式恢复它，
                # 避免沿用上一阶段末断面的几何（fog 设计 s0 污染）。
                baseline_phi = env.world_.snapshot_phi()
                for phase, t_on, t_off in state['phases']:
                    amplitude = 0. if t_on is None else mist.amplitude(t_on, t_off)
                    meta = {'level': level_name, 'noise_gear': gear,
                            'variant': state.get('variant', 'full'), 'wall': wall,
                            'fog_phase': phase,
                            'seed': episode_seed(state['split'], name, 0)}
                    records.extend(run_sections_condition(
                        env, scenario, sections, meta, state['cells_dir'],
                        lighting=lighting,
                        mist=None if t_on is None else mist,
                        mist_amplitude=amplitude,
                        mist_t_on=0. if t_on is None else t_on,
                        mist_t_off=t_off, reset=False,
                        baseline_phi=baseline_phi))
    return name, records, {'missing': missing}


def run_sections_matrix(assets, split, levels, lighting, gears, output, cache_dir,
                        section_dir=None, phases=FOG_PHASES, workers=1, limit=None,
                        progress=print, write=True, overrides=None, variant='full'):
    """断面观测矩阵；返回 (records, summary)。长跑由用户启动。

    overrides 为 PerceptionConfig 覆盖（如 {'sigma_source': 'degradation'}），
    只影响感知配置，不改变几何与渲染；variant 写入记录的变体名。
    """
    output = Path(output)
    section_dir = Path(section_dir) if section_dir is not None else Path(cache_dir)
    init_args = (str(assets), split, list(levels), list(lighting),
                 [float(gear) for gear in gears], tuple(phases), str(cache_dir),
                 str(section_dir), str(output), dict(overrides or {}), variant)
    names = [scenario.name for scenario in split_scenarios(split)]
    if limit is not None:
        names = names[:limit]
    started = time.monotonic()
    records, missing = [], {}
    if workers > 1:
        import multiprocessing as mp
        context = mp.get_context('fork')
        with context.Pool(workers, initializer=_matrix_bootstrap,
                          initargs=init_args) as pool:
            for index, (name, rows, info) in enumerate(
                    pool.imap_unordered(_matrix_scenario, names), 1):
                records.extend(rows)
                if info.get('missing'):
                    missing[name] = info['missing']
                if progress is not None:
                    progress(f'[{name}] 完成（{index}/{len(names)}），累计 '
                             f'{time.monotonic()-started:.0f} s')
    else:
        serial = _matrix_bootstrap(*init_args)
        if limit is not None:
            serial = serial[:limit]
        for index, name in enumerate(serial, 1):
            name, rows, info = _matrix_scenario(name)
            records.extend(rows)
            if info.get('missing'):
                missing[name] = info['missing']
            if progress is not None:
                progress(f'[{name}] 完成（{index}/{len(serial)}），累计 '
                         f'{time.monotonic()-started:.0f} s')
    records.sort(key=lambda row: (row['scenario'], row['level'], row['lighting'],
                                  row['noise_gear'], row['fog_phase'], row['section']))
    summary = {'experiment': 'E3-v2 断面观测', 'split': split,
               'levels': list(levels), 'lighting': list(lighting), 'gears': list(gears),
               'phases': [phase for phase, _, _ in phases],
               'scenarios': len({row['scenario'] for row in records}),
               'records': len(records), 'missing_sections': missing,
               'by_level_lighting': summarize_records(
                   records, keys=('level', 'lighting', 'fog_phase')),
               'wall_time_s': time.monotonic()-started}
    output.mkdir(parents=True, exist_ok=True)
    if write:
        (output/'rows.jsonl').write_text(
            '\n'.join(json.dumps(row, ensure_ascii=False) for row in records) + '\n')
        (output/'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False))
    return records, summary
