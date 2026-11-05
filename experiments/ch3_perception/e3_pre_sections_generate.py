"""E3-v2.1 断面生成入口（补正计划 5.E：难判负样本重新生成，修正 F2）。

从旧 S0/S50/S100 几何继续喷射，逐发保存快照并生成七类断面：
S0/S50/S100（旧缓存）、below [0.80,0.90)、above [0.90,0.95]（续跑轨迹逐发挑选）、
hard（新难判负样本，见下）、near_above（旧 hard 类改名，决策 D6，用于确认率）。

新难判负样本（hard）定义（补正计划 5.E；E3.1.yaml 由主代理同步）：
    1. 真值达标比例（任务区内真值退缩量 ≥ 5 cm 的面积比例）∈ [0.70, 0.90)
       （必须未达标）；
    2. 任务区内真值退缩量在 [4.5, 5.0) cm 的近阈值面积比例 ≥ 30%
       （"每格都接近阈值"）。
生成方法：从 S50 几何出发，贪心目标深度 4.6 cm（0.92×required），每一发保存
快照，取同时满足两个条件、且真值达标比例最大的那一发（最难判的负样本）。

近阈值面积比例口径（重要）：两个条件若都按任务区面积取比例，联合**不可满足**——
近阈值带 [4.5, 5.0) cm 与达标区 [5.0, ∞) cm 互斥，条件 1 要求达标 ≥ 70%、条件 2
要求近阈值 ≥ 30%，相加 ≥ 100%，只在"全部格子 ≥ 4.5 cm 且恰好 70/30 分割"的
零测度边界成立；而贪心按目标 0.97 停止时仍留约 3% 格子低于 4.6 cm（含低于
4.5 cm 的），5 mm 网格下 0.70×7833 ≈ 5483.1 非整数、逐格也凑不出恰好 70%。
因此默认口径 near_basis='deficit'：近阈值面积占**未达标面积**的比例 ≥ 30%
（"未达标格子中至少三成贴近阈值"，对应"每格都接近阈值"的语义），
[0.70, 0.90) 窗口内逐发均有意义。`--near-basis region` 保留字面口径
（占任务区面积）供对照；字面口径下 hard 类预计为空，属于 5.E.3 的
"条件凑不上"，需主代理与计划作者确认口径（见报告遗留项）。

缓存接口（代理 D 的 e3_v2_collect.py 经 pe.load_scenario_sections 消费）：
    新 hard 轨迹写 `<section-dir>/<split>/<工况>.hard.npz`（kind='hard'，
    format_version=2），快照顺序 = 逐发顺序 + 末尾追加选中快照的副本，故消费端
    读到的 `phis[-1]` 即难判负断面（与 pe.assemble_sections 的约定一致）；
    附加字段 selected_index / near_fractions / target_factor
    （pe.load_section_cache 会忽略，本模块 load_hard_cache 用它们校验与复用）。
    旧 hard 缓存（`<cache-dir>/<split>/<工况>.hard.npz`）不删除、不覆盖，
    作为 near_above 断面来源；旧缓存缺失时按旧定义（0.96×）补生成到
    `<section-dir>/<split>/<工况>.near_above.npz`。

命令：
    # 冒烟（2 个 val 工况、写 /tmp，不改正式缓存；单线程 BLAS）
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python experiments/ch3_perception/e3_pre_sections_generate.py --smoke
    # 正式（用户启动，R1：val + test 全量，进程数按第 8 节资源约束）
    python experiments/ch3_perception/e3_pre_sections_generate.py --workers 6
"""
import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from experiments.common import perception_eval as pe  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
CACHE_DIR = ROOT/'results/thesis/E3.cache'
OUTPUT = ROOT/'results/thesis/E3.cache/sections_v2.1'

# ---- 新难判负样本定义（补正计划 5.E） ----
HARD_TRUTH_RANGE = (.70, .90)         # 真值达标比例窗口（左闭右开，必须未达标）
NEAR_THRESHOLD_RANGE = (.045, .050)   # 近阈值带：真值退缩量 [4.5, 5.0) cm
MIN_NEAR_FRACTION = .30               # 近阈值面积比例下限
# 贪心目标深度 4.6 cm（0.92×required）；val 上备选 {0.90, 0.92, 0.94}
# （对应 4.5/4.6/4.7 cm），定下后 test 不再调整（5.E.3）。
HARD2_TARGET_FACTOR = .92
HARD2_GOAL_FRACTION = .97             # 与旧 hard 相同的停止口径
NEAR_BASIS = 'deficit'                # 近阈值面积比例口径，见模块 docstring
SECTION_LABELS_V21 = ('s0', 's50', 's100', 'below', 'above', 'hard', 'near_above')


def near_threshold_fraction(delta_fine, region):
    """任务区内真值退缩量 ∈ [4.5, 5.0) cm 的面积比例（分母为任务区全部格数）。

    NaN（无真值/无回波）不计入分子，分母仍为任务区格数，与
    pe.oracle_trajectory 的 truth_fraction 口径一致。
    """
    delta = np.asarray(delta_fine, float)
    band = (delta >= NEAR_THRESHOLD_RANGE[0]) & (delta < NEAR_THRESHOLD_RANGE[1])
    total = int(np.count_nonzero(region))
    return float(np.count_nonzero(band & region)/total) if total else 0.


def hard_candidates(truth_fractions, near_fractions, basis=NEAR_BASIS):
    """满足 5.E 两个条件的快照下标列表（挑选与诊断共用）。

    basis='region'：近阈值面积占任务区面积 ≥ 30%（计划字面口径，联合条件下
    不可满足，见模块 docstring）；basis='deficit'：占未达标面积 ≥ 30%（默认）。
    """
    low, high = HARD_TRUTH_RANGE
    result = []
    for index, (truth, near) in enumerate(zip(truth_fractions, near_fractions)):
        if not (low <= truth < high):
            continue
        needed = (MIN_NEAR_FRACTION if basis == 'region'
                  else MIN_NEAR_FRACTION*(1. - float(truth)))
        if float(near) >= needed - 1e-12:
            result.append(index)
    return result


def select_hard_shot(truth_fractions, near_fractions, basis=NEAR_BASIS):
    """从逐发快照中挑选难判负样本：满足两个条件、取真值达标比例最大的一发。

    并列时取更早的一发（喷射更少）；无满足项返回 None（该工况 hard 缺失，
    如实记录，不放宽条件）。
    """
    candidates = hard_candidates(truth_fractions, near_fractions, basis)
    if not candidates:
        return None
    return max(candidates, key=lambda index: (float(truth_fractions[index]), -index))


def section_metrics(env, phi):
    """恢复快照并计算断面真值指标。

    Returns:
        (状态, 真值达标比例, 近阈值面积比例[占任务区], 近阈值面积比例[占未达标面积])
    """
    env.world_.restore(phi)
    delta_fine, coverage_fine = pe.truth_delta_fine(env)
    status, _ = pe.truth_status(env, delta_fine, coverage_fine)
    local = env.frame_.grid(pe.TRUTH_EXTENT, pe.TRUTH_RESOLUTION)
    region = np.linalg.norm(local[..., :2], axis=-1) <= env.perception_.diameter/2
    truth = float(np.mean(delta_fine[region] >= env.perception_.required_depth))
    near = near_threshold_fraction(delta_fine, region)
    deficit = 1. - truth
    return status, truth, near, (near/deficit if deficit > 1e-9 else 0.)


def save_hard_cache(path, trajectory, selected_index, near_fractions, target_factor):
    """原子写入新难判负轨迹缓存（kind='hard'，format_version=2）。

    快照顺序为逐发顺序；若选中某发，把该发快照再追加一份到末尾，使消费端
    （pe.load_section_cache / assemble_sections）读到的 phis[-1] 正是难判负
    断面。selected_index / near_fractions / target_factor 为附加字段，
    pe.load_section_cache 会忽略，本模块 load_hard_cache 用它们校验与复用。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phis = list(trajectory['phis'])
    counts = [float(value) for value in trajectory['counts']]
    fractions = [float(value) for value in trajectory['truth_fractions']]
    if selected_index is not None and int(selected_index) >= 0:
        phis.append(phis[int(selected_index)])
        counts.append(counts[int(selected_index)])
        fractions.append(fractions[int(selected_index)])
    temporary = path.with_name(path.stem + '.tmp.npz')
    with open(temporary, 'wb') as handle:
        np.savez_compressed(
            handle, format_version=pe.SECTION_CACHE_FORMAT, kind='hard',
            n=len(phis), counts=np.asarray(counts, float),
            truth_fractions=np.asarray(fractions, float),
            through_cut=trajectory['through_cut'], shots=trajectory['shots'],
            selected_index=int(selected_index if selected_index is not None else -1),
            near_fractions=np.asarray(near_fractions, float),
            target_factor=float(target_factor),
            **{f'phi_{index}': np.asarray(phi, np.float32)
               for index, phi in enumerate(phis)})
    temporary.replace(path)


def load_hard_cache(path, shape, target_factor):
    """读取新难判负轨迹缓存；缺失/损坏/kind 不符/形状不符/目标因子不符→None。

    目标因子不符即视为缺失：换 4.5/4.7 cm 重调时自动重新生成，不会误用
    旧目标深度的轨迹。返回 (trajectory, selected_index, near_fractions)，
    trajectory['phis'] 末尾是选中快照的副本（selected_index < 0 时无副本）。
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            if ('format_version' not in data or
                    int(data['format_version']) != pe.SECTION_CACHE_FORMAT):
                return None
            if str(data['kind']) != 'hard':
                return None
            if ('target_factor' not in data or
                    abs(float(data['target_factor']) - float(target_factor)) > 1e-9):
                return None
            count = int(data['n'])
            phis = [data[f'phi_{index}'] for index in range(count)]
            if not phis or phis[0].shape != shape:
                return None
            selected = int(data['selected_index']) if 'selected_index' in data else -1
            near = ([float(value) for value in data['near_fractions']]
                    if 'near_fractions' in data else [])
            trajectory = {
                'phis': phis,
                'counts': [float(value) for value in data['counts'][:count]],
                'truth_fractions': [float(value)
                                    for value in data['truth_fractions'][:count]],
                'through_cut': bool(data['through_cut']),
                'shots': int(data['shots']),
            }
            return trajectory, selected, near
    except Exception:  # noqa: BLE001 —— 半写/损坏缓存按缺失处理
        return None


# ---- 断面生成 v2.1：工况级并行 ----
_V21 = {}


def _bootstrap_v21(assets, splits, supplement, cache_dir, section_dir,
                   legacy_max_shots, continuation_shots, hard_shots,
                   target_factor, near_basis):
    """工作进程初始化：复用 pe 的断面环境/工况设施，附加 5.E 参数。"""
    pe._section_bootstrap(assets, splits, supplement, cache_dir, section_dir,
                          legacy_max_shots, continuation_shots, hard_shots)
    _V21.clear()
    _V21.update({'target_factor': float(target_factor), 'near_basis': near_basis})
    return pe._section_items(tuple(splits), supplement)


def _load_trajectory(name, split, kind, shape, prefer):
    """按 prefer 顺序（目录）查找断面轨迹缓存，找到即返回。"""
    for directory in prefer:
        trajectory = pe.load_section_cache(
            pe.section_cache_path(name, split, directory, kind), kind, shape)
        if trajectory is not None:
            return trajectory
    return None


def _section_worker_v21(item):
    """一个工况：旧三断面 + 续跑挑选 + 新难判负（5.E）+ near_above（旧 hard 改名）。

    只读旧缓存（S0/S50/S100 与旧 shots/hard）；新写只有 section_dir 下的新 hard
    轨迹缓存（以及旧缓存缺失时的补生成），冒烟把 section_dir 指到 /tmp 即不污染。
    """
    name, split, wall = item
    scenario = pe._section_scenario(name, split, wall)
    env = pe._section_env(split, wall)
    env.noise_scale_ = 0.
    env.visibility_ = np.inf
    env.perception_ = pe._config_for(env, {})
    pe.reset_scenario(env, pe.episode_seed(split, name, 0), name)
    legacy, legacy_counts, legacy_through = pe._load_or_build_phis(
        env, scenario, pe.STAGES, cache_dir=pe._SECTION['cache_dir'], split=split,
        overrides={}, max_shots=pe._SECTION['legacy_max_shots'])
    shape = env.world_.simulation_.grid.phi.shape
    cache_dir = pe._SECTION['cache_dir']
    section_dir = pe._SECTION['section_dir']
    start = legacy[1] if len(legacy) > 1 else legacy[0]
    offset = float(legacy_counts[1]) if len(legacy_counts) > 1 else 0.
    # 续跑轨迹：先看 section_dir，再复用旧缓存（旧数据不重复生成）。
    shots = _load_trajectory(name, split, 'shots', shape, (section_dir, cache_dir))
    if shots is None:
        remaining = pe._SECTION['continuation_shots']
        if remaining is None:
            remaining = max(0, pe._SECTION['legacy_max_shots'] - int(offset))
        shots = pe.oracle_trajectory(env, start_phi=start, max_shots=int(remaining),
                                     count_offset=offset)
        pe.save_section_cache(
            pe.section_cache_path(name, split, section_dir, 'shots'), 'shots', shots)
    matches_s100 = None
    if len(legacy) > 2 and shots['phis']:
        # 起点是 float32 缓存，续跑结果与旧 S100 只作近似核对。
        matches_s100 = bool(np.allclose(shots['phis'][-1], legacy[2],
                                        rtol=0., atol=1e-5))
    # near_above：旧 hard 轨迹（目标 4.8 cm、97% 面积）改名保留，旧文件不删不改。
    near_above = _load_trajectory(name, split, 'hard', shape, (cache_dir,))
    near_above_generated = False
    if near_above is None:
        near_above = pe.oracle_trajectory(
            env, start_phi=start, target_factor=pe.HARD_TARGET_FACTOR,
            goal_fraction=pe.HARD_GOAL_FRACTION, max_shots=pe._SECTION['hard_shots'])
        pe.save_section_cache(
            pe.section_cache_path(name, split, section_dir, 'near_above'),
            'near_above', near_above)
        near_above_generated = True
    # 新难判负（5.E）：S50 出发、目标 4.6 cm、逐发快照、按窗口挑选。
    target_factor = _V21.get('target_factor', HARD2_TARGET_FACTOR)
    basis = _V21.get('near_basis', NEAR_BASIS)
    hard_path = pe.section_cache_path(name, split, section_dir, 'hard')
    loaded = load_hard_cache(hard_path, shape, target_factor)
    if loaded is not None:
        hard, selected_index, near_fractions = loaded
    else:
        hard = pe.oracle_trajectory(
            env, start_phi=start, target_factor=target_factor,
            goal_fraction=HARD2_GOAL_FRACTION,
            max_shots=pe._SECTION['hard_shots'], count_offset=offset)
        near_fractions = []
        for phi in hard['phis']:
            env.world_.restore(phi)
            delta_fine, _coverage = pe.truth_delta_fine(env)
            local = env.frame_.grid(pe.TRUTH_EXTENT, pe.TRUTH_RESOLUTION)
            region = (np.linalg.norm(local[..., :2], axis=-1) <=
                      env.perception_.diameter/2)
            near_fractions.append(near_threshold_fraction(delta_fine, region))
        selected_index = select_hard_shot(hard['truth_fractions'], near_fractions,
                                          basis)
        save_hard_cache(hard_path, hard, selected_index, near_fractions,
                        target_factor)
    sections, missing = {}, {}
    for label, index in (('s0', 0), ('s50', 1), ('s100', 2)):
        if index < len(legacy):
            sections[label] = {
                'phi': legacy[index],
                'sprays_applied': float(legacy_counts[index]) if legacy_counts
                else None, 'source': 'legacy'}
        else:
            missing[label] = '旧缓存缺少该断面'
    picked = pe.select_interval_sections(shots['truth_fractions']) if shots else {}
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
    if selected_index is not None and int(selected_index) >= 0:
        sections['hard'] = {
            'phi': hard['phis'][int(selected_index)],
            'sprays_applied': float(hard['counts'][int(selected_index)]),
            'truth_fraction': float(hard['truth_fractions'][int(selected_index)]),
            'source': 'hard_v21', 'shot_index': int(selected_index)}
    else:
        missing['hard'] = '贪心轨迹未同时满足达标比例窗口与近阈值面积比例下限'
    if near_above['phis']:
        sections['near_above'] = {
            'phi': near_above['phis'][-1],
            'sprays_applied': float(near_above['counts'][-1]),
            'truth_fraction': float(near_above['truth_fractions'][-1]),
            'source': 'hard_legacy'}
    else:
        missing['near_above'] = '旧 hard 轨迹为空'
    for section in sections.values():
        status, truth, near, near_deficit = section_metrics(env, section['phi'])
        section['truth'] = status
        section['truth_fraction'] = truth
        section['near_fraction'] = near
        section['near_fraction_deficit'] = near_deficit
    candidates = hard_candidates(hard['truth_fractions'], near_fractions, basis)
    candidates_region = hard_candidates(hard['truth_fractions'], near_fractions,
                                        'region')
    return {
        'split': split, 'scenario': name, 'wall': wall, 'family': scenario.family,
        'legacy_counts': [float(value) for value in legacy_counts],
        'legacy_through_cut': legacy_through,
        'shots': shots['shots'], 'matches_s100': matches_s100,
        'hard_shots': hard['shots'], 'hard_through_cut': hard['through_cut'],
        'hard_target_factor': target_factor, 'hard_near_basis': basis,
        'hard_selected_shot': (int(selected_index)
                               if selected_index is not None else -1),
        'hard_candidates': len(candidates),
        'hard_candidates_region': len(candidates_region),
        'near_above_generated': near_above_generated,
        'sections': {label: {key: value for key, value in section.items()
                             if key != 'phi'}
                     for label, section in sections.items()},
        'missing': missing,
    }


def _distribution(values):
    """一维样本的五数概括（剔除 None；无样本返回 n=0）。"""
    array = np.asarray([value for value in values if value is not None], float)
    if array.size == 0:
        return {'n': 0}
    return {'n': int(array.size), 'min': float(array.min()),
            'p25': float(np.percentile(array, 25)),
            'median': float(np.median(array)),
            'p75': float(np.percentile(array, 75)), 'max': float(array.max())}


def _summarize_v21(rows, splits, supplement, supplement_count, supplement_start,
                   target_factor, near_basis, wall_time):
    """汇总 rows：每类计数（含按划分）、达标比例与近阈值面积比例分布、挑选统计。"""
    labels = SECTION_LABELS_V21
    counts = {label: sum(1 for row in rows if label in row['sections'])
              for label in labels}
    by_split = {split: {label: sum(1 for row in rows
                                   if row['split'] == split
                                   and label in row['sections'])
                        for label in labels}
                for split in splits}
    distributions = {}
    for label in labels:
        sections = [row['sections'][label] for row in rows
                    if label in row['sections']]
        distributions[label] = {
            'truth_fraction': _distribution(
                [section.get('truth_fraction') for section in sections]),
            'near_fraction': _distribution(
                [section.get('near_fraction') for section in sections]),
            'near_fraction_deficit': _distribution(
                [section.get('near_fraction_deficit') for section in sections]),
            'truth_status': {
                status: sum(1 for section in sections
                            if section.get('truth') == status)
                for status in ('achieved', 'not_achieved', 'unknown')},
        }
    selected_shots = [row['hard_selected_shot'] for row in rows
                      if row['hard_selected_shot'] >= 0]
    return {
        'experiment': 'E3-sections-v2.1',
        'hard_definition': {
            'truth_fraction_range': list(HARD_TRUTH_RANGE),
            'near_threshold_range_m': list(NEAR_THRESHOLD_RANGE),
            'min_near_threshold_fraction': MIN_NEAR_FRACTION,
            'near_basis': near_basis,
            'target_factor': float(target_factor),
            'target_depth_m': .05*float(target_factor),
            'goal_fraction': HARD2_GOAL_FRACTION,
            'start': 'S50',
            'note': "near_basis='deficit'：近阈值面积占未达标面积比例 ≥ 30%"
                    "（默认，对应'每格都接近阈值'语义）；'region'：占任务区"
                    '面积比例 ≥ 30%（计划字面口径，与达标比例窗口联合不可'
                    '满足，仅供对照）',
        },
        'splits': list(splits), 'scenarios': len(rows),
        'class_counts': counts, 'class_counts_by_split': by_split,
        'supplement': {'count': supplement_count, 'start': supplement_start,
                       'scenarios': [scenario.name for scenario, _ in supplement]},
        'missing_counts': {label: int(sum(1 for row in rows
                                          if label in row.get('missing', {})))
                           for label in labels},
        'matches_s100_fraction': (sum(1 for row in rows if row['matches_s100']) /
                                  max(1, sum(1 for row in rows
                                             if row['matches_s100'] is not None))),
        'hard_selection': {
            'selected': len(selected_shots),
            'selected_shot_index': _distribution(selected_shots),
            'candidates_per_scenario': _distribution(
                [row['hard_candidates'] for row in rows]),
            'candidates_region_per_scenario': _distribution(
                [row['hard_candidates_region'] for row in rows]),
            'near_above_generated': int(sum(1 for row in rows
                                            if row.get('near_above_generated'))),
        },
        'distributions': distributions,
        'wall_time_s': wall_time,
    }


def run_sections_v21(assets, output, splits=('val', 'test'), supplement_count=0,
                     supplement_start=0, cache_dir=None, section_dir=None,
                     legacy_max_shots=80, continuation_shots=None, hard_shots=80,
                     target_factor=HARD2_TARGET_FACTOR, near_basis=NEAR_BASIS,
                     workers=1, limit=None, progress=print):
    """生成 v2.1 七类断面并写 rows/summary/manifest；返回 (rows, summary)。

    cache_dir 只读旧缓存（S0/S50/S100 与旧 shots/hard）；section_dir 写新轨迹
    缓存与结果（默认与 output 相同）。冒烟时把 section_dir/output 指到临时目录，
    避免半成品污染正式缓存。
    """
    output = Path(output)
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    section_dir = Path(section_dir) if section_dir is not None else output
    supplement = pe.supplement_scenarios(supplement_count, supplement_start, splits)
    init_args = (str(assets), tuple(splits),
                 [(scenario.name, split, wall) for scenario, wall in supplement],
                 str(cache_dir), str(section_dir), int(legacy_max_shots),
                 continuation_shots, int(hard_shots), float(target_factor),
                 near_basis)
    items = pe._section_items(tuple(splits), supplement)
    if limit is not None:
        items = items[:limit]
    started = time.monotonic()
    rows = []
    if workers > 1:
        import multiprocessing as mp
        context = mp.get_context('fork')
        with context.Pool(workers, initializer=_bootstrap_v21,
                          initargs=init_args) as pool:
            for index, row in enumerate(pool.imap_unordered(_section_worker_v21,
                                                            items), 1):
                rows.append(row)
                if progress is not None:
                    progress(f'[{row["scenario"]}] 断面完成（{index}/{len(items)}），'
                             f'累计 {time.monotonic()-started:.0f} s')
    else:
        serial = _bootstrap_v21(*init_args)[:len(items)]
        for index, item in enumerate(serial, 1):
            row = _section_worker_v21(item)
            rows.append(row)
            if progress is not None:
                progress(f'[{row["scenario"]}] 断面完成（{index}/{len(serial)}），'
                         f'累计 {time.monotonic()-started:.0f} s')
    rows.sort(key=lambda row: (row['split'], row['scenario']))
    summary = _summarize_v21(rows, splits, supplement, supplement_count,
                             supplement_start, target_factor, near_basis,
                             time.monotonic()-started)
    output.mkdir(parents=True, exist_ok=True)
    (output/'rows.jsonl').write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n')
    (output/'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    (output/'manifest.json').write_text(json.dumps({
        'experiment': 'E3-sections-v2.1（补正计划 5.E：难判负样本重新生成）',
        'inputs': {'assets': str(assets), 'legacy_cache': str(cache_dir),
                   'legacy_max_shots': legacy_max_shots,
                   'continuation_shots': continuation_shots,
                   'hard_shots': hard_shots,
                   'target_factor': float(target_factor),
                   'near_basis': near_basis},
        'note': '旧几何缓存只用于构造状态，真值从同一 φ 读取；'
                'hard 定义与近阈值面积比例口径见模块 docstring 与 summary。',
    }, indent=2, ensure_ascii=False))
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(OUTPUT),
                        help='rows/summary/manifest 与新 hard 轨迹缓存目录')
    parser.add_argument('--cache-dir', default=str(CACHE_DIR),
                        help='旧 S0/S50/S100 与旧 shots/hard 缓存目录（只读）')
    parser.add_argument('--section-dir', default=None,
                        help='新轨迹缓存目录；默认与 output 相同')
    parser.add_argument('--splits', default='val,test')
    parser.add_argument('--supplement', type=int, default=0,
                        help='补足工况数（按 plan_supplement 的建议，最多 12）')
    parser.add_argument('--supplement-start', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--continuation-shots', type=int, default=None,
                        help='续跑发数；默认 = 旧轨迹预算 − S50 发数')
    parser.add_argument('--legacy-max-shots', type=int, default=80)
    parser.add_argument('--hard-shots', type=int, default=80)
    parser.add_argument('--hard-target-factor', type=float,
                        default=HARD2_TARGET_FACTOR,
                        help='贪心目标深度倍率（0.90/0.92/0.94 = 4.5/4.6/4.7 cm，'
                             '只用 val 工况调整）')
    parser.add_argument('--near-basis', choices=('deficit', 'region'),
                        default=NEAR_BASIS,
                        help='近阈值面积比例口径（见模块 docstring）')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        # 冒烟：2 个 val 工况、写 /tmp、单进程；hard 18 发足够跨过 [0.70, 0.90) 窗口。
        args.splits = 'val'
        args.limit = 2
        args.continuation_shots = 3
        args.hard_shots = 18
        args.workers = 1
        args.section_dir = '/tmp/e3v2_sections_v21_smoke'
        args.output = '/tmp/e3v2_sections_v21_smoke/rows'
    splits = tuple(value.strip() for value in args.splits.split(','))
    rows, summary = run_sections_v21(
        ASSETS, args.output, splits=splits, supplement_count=args.supplement,
        supplement_start=args.supplement_start, cache_dir=args.cache_dir,
        section_dir=args.section_dir, legacy_max_shots=args.legacy_max_shots,
        continuation_shots=args.continuation_shots, hard_shots=args.hard_shots,
        target_factor=args.hard_target_factor, near_basis=args.near_basis,
        workers=args.workers, limit=args.limit)
    print('hard_definition:', json.dumps(summary['hard_definition'],
                                         ensure_ascii=False))
    print('class_counts:', summary['class_counts'])
    print('class_counts_by_split:', summary['class_counts_by_split'])
    print('hard_selection:', json.dumps(summary['hard_selection'],
                                        ensure_ascii=False))
    for label in SECTION_LABELS_V21:
        dist = summary['distributions'][label]
        print(f"[{label}] n={dist['truth_fraction'].get('n', 0)}"
              f" truth={dist['truth_fraction']}"
              f" near={dist['near_fraction']}"
              f" status={dist['truth_status']}")
    print('supplement:', summary['supplement'])
    print('missing_counts:', summary['missing_counts'])
    print(f"结果写入 {Path(args.output)/'summary.json'}")


if __name__ == '__main__':
    main()
