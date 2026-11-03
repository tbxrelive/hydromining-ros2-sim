"""阶段 3 共用：L2 分层观测、断面生成、逐格误差记录与覆盖率网格。

设计要点
- **状态与干扰解耦**：每个工况用真值缺口贪心喷射（只构造状态，不进感知）
  生成 0 / 50% / 100% 三个断面；同一断面下用不同干扰等级观测，使重建误差
  只随干扰变化。断面几何与感知配置无关，可跨实验缓存复用。
- **真值口径**：真值在 0.005 m 网格上计算退缩量，再经 `block_mean` 2×2 块均值
  降到感知网格 0.01 m（格心对齐），与感知 δ̂ 逐格比较。
- **记录**：每行 JSON 是断面摘要；逐格数组（δ̂、σ、valid、真值 δ）存 `cells/*.npz`，
  供 E3.0 拟合/独立验收与 E3.3 混淆矩阵离线复算，不需要重跑仿真。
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
from algorithms.perception.metrics import block_mean  # noqa: E402
from algorithms.planning.surrogate import spray_target_tcp  # noqa: E402
from experiments.common.large_env import make_reference_env  # noqa: E402
from experiments.common.scenarios import as_shots, episode_seed  # noqa: E402
from experiments.common.splits import scenarios as split_scenarios  # noqa: E402
from experiments.common.splits import seeds as split_seeds  # noqa: E402
from experiments.common.stats import (coverage_rate, percentile, rmse,  # noqa: E402
                                      summarize)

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


def oracle_stages(env, stages=STAGES, max_shots=80, goal_fraction=ORACLE_GOAL_FRACTION,
                  target_factor=ORACLE_TARGET_FACTOR):
    """用真值缺口贪心喷射，生成 0 / 50% / 100% 三断面几何快照。

    只用真值构造**状态**，不参与感知与判决。不用 L0 规则序列重放的原因：
    L2 单发深度比 L0 浅约 10%，且 L2 会话参考系由观测拟合、与任务法向差约 5°，
    重放的喷射点会错位，无法像 L0 那样在同一位置累积到 5 cm；贪心补齐则每发都用
    L2 真值现场决策，累积行为与 L0 的规则一致。

    贪心目标为 `target_factor × required`（默认 5.5 cm）：感知 δ̂ 在阈值附近
    低估约 1–2 mm，只推到 5.0 cm 时"真值达标"也几乎到不了判决达标。
    停止条件：区域达到目标的比例 ≥ goal_fraction、最大累计退缩超过壁厚 70%
    （L2 局部 Level Set 无自遮挡衰减，需要防打穿）、或达到 max_shots。
    """
    pristine = np.asarray(env.pristine_, float)
    local = env.frame_.grid(TRUTH_EXTENT, TRUTH_RESOLUTION)
    radius = env.perception_.diameter/2
    region = np.linalg.norm(local[..., :2], axis=-1) <= radius
    margin = np.linalg.norm(local[..., :2], axis=-1) <= radius + .1
    required = env.perception_.required_depth
    target = float(target_factor)*required
    limit = MAX_RETREAT_FRACTION*float(env.cfg_['wall_thickness_m'])
    phis = [env.world_.snapshot_phi()]
    shots, through_cut = 0, False
    while shots < max_shots:
        heights = np.asarray(env.world_.truth_heights(
            env.frame_, TRUTH_EXTENT, TRUTH_RESOLUTION), float)
        delta = pristine - heights
        if np.mean(delta[region] >= target) >= goal_fraction:
            break
        if np.nanmax(delta[margin]) > limit:
            through_cut = True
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
    if shots < 2:
        return [phis[0]], [0.], through_cut
    indices = [0, shots//2, shots]
    return [phis[index] for index in indices], [float(index) for index in indices], \
        through_cut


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
    return {wall: make_reference_env(assets, 0, fidelity, seed=seed, wall_seed=wall,
                                     scenarios=library,
                                     local_patch_extent=LOCAL_PATCH_EXTENT)
            for wall in walls}


def _config_for(env, overrides):
    """以 E3 基础配置为底，叠加变体覆盖。"""
    config = {'diameter': env.perception_.diameter,
              'required_depth': env.perception_.required_depth,
              'required_fraction': env.perception_.required_fraction}
    config.update(E3_PERCEPTION)
    config.update(overrides)
    return PerceptionConfig.from_dict(config)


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
        env = make_reference_env(_WORKER['assets'], 0, 'L2', seed=_WORKER['seed'],
                                 wall_seed=wall, scenarios=_WORKER['library'],
                                 local_patch_extent=LOCAL_PATCH_EXTENT)
        envs[wall] = env
    return env


def _phi_cache_path(scenario_name):
    return _WORKER['phi_cache']/_WORKER['split']/f'{scenario_name}.npz'


def _load_or_build_phis(env, scenario, stages):
    """读缓存或生成三断面 phi；缓存按墙面几何形状校验。

    缓存写入是原子的（临时文件 + os.replace）；读取失败（上次被杀留下的
    半写文件）时删除并重建，不让一个坏文件终止整个采集。
    """
    path = _phi_cache_path(scenario.name)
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
    env.perception_ = _config_for(env, next(iter(_WORKER['conditions']))[3])
    reset_scenario(env, episode_seed(_WORKER['split'], scenario.name, 0), scenario.name)
    phis, counts, through_cut = oracle_stages(env, stages, _WORKER['max_shots'])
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
        block['cells_total'] = int(sum(row['cells'] for row in rows))
        # 键里浮点用 %g，保证 1.0 记为 '1'，与绘图脚本一致。
        summary['|'.join(f'{value:g}' if isinstance(value, float) else str(value)
                         for value in key)] = block
    return summary
