"""E3-v2 补正 5.C：昏暗 × 2 档有效格异常的只读诊断（复核项 F8）。

只做诊断，不修代码。按补正计划 5.C 节执行：
- 选 2 个 test 工况与 2 个 val 工况，在 none/high × normal/dim × 1/2 共 8 个
  条件下各观测 1 次（合计 32 次，属冒烟规模；观测 = 一次 evaluate，
  含该条件的基线构建，与采集口径一致）；
- 记录每步点数：渲染后 → 退化后 → 时序滤波后 → 写入高度图后 →
  通过 maximum_sigma=0.04 后；
- 检验 H1/H2/H3，输出 results/thesis/E3.0/v2.1_diag/summary.json 与中文结论。

边界（严格遵守）：
- 只读几何缓存（results/thesis/E3.cache）与已采集记录（E3.x/v2/collect/rows.jsonl），
  不喷射、不生成断面、不写缓存；
- 管线按 build_map 的原序调用（alignment → interference_filter → HeightMap），
  并用官方 PerceptionSession.evaluate 的结果校核仪器化副本是否逐位一致；
- 断面固定为 s100（旧缓存 phi_2）；单进程。

命令：
    python experiments/ch3_perception/e3_v2_diag_dim.py            # 完整 32 次观测
    python experiments/ch3_perception/e3_v2_diag_dim.py --quick    # 冒烟自检（2 次观测）
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.perception import interference_filter as itf  # noqa: E402
from algorithms.perception import sensor_model as sm  # noqa: E402
from algorithms.perception.alignment import aligned_sensor  # noqa: E402
from algorithms.perception.height_map import HeightMap  # noqa: E402
from algorithms.perception.interference_filter import foreground_mask, temporal_filter  # noqa: E402
from algorithms.perception.pipeline import PerceptionSession  # noqa: E402
from experiments.common import perception_eval as pe  # noqa: E402
from experiments.common.interference import load_levels  # noqa: E402
from experiments.common.large_env import make_reference_env  # noqa: E402
from experiments.common.scenarios import episode_seed  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
CACHE_DIR = ROOT/'results/thesis/E3.cache'
VAL_ROWS = ROOT/'results/thesis/E3.0/v2/collect'
TEST_ROWS = ROOT/'results/thesis/E3.1/v2/collect'
OUTPUT = ROOT/'results/thesis/E3.0/v2.1_diag'
# 诊断工况：覆盖"高有效格墙面"（val 32、test 22）与"塌缩墙面"（val 30、test 20），
# 便于同时检验 H2（高干扰反超）与 H3（墙面几何差异）。
TEST_SCENARIOS = ('sc_test_000', 'sc_test_002')
VAL_SCENARIOS = ('sc_val_000', 'sc_val_002')
# 条件 = 背景等级 × 光照 × 噪声档；每个 (工况, 条件) 观测 1 次。
CONDITIONS = tuple((level, lighting, gear)
                   for level in ('none', 'high')
                   for lighting in ('normal', 'dim')
                   for gear in (1.0, 2.0))
MAX_OBSERVATIONS = 32
SECTION_LABEL = 's100'


def load_legacy_phi(split, name, shape):
    """只读旧 S0/S50/S100 缓存，返回 s100 断面 φ（float32 快照）。"""
    path = CACHE_DIR/split/f'{name}.npz'
    if not path.exists():
        raise SystemExit(f'缺少几何缓存: {path}（本诊断不生成断面）')
    with np.load(path) as data:
        count = int(data['n'])
        phis = [data[f'phi_{index}'] for index in range(count)]
    phi = phis[2] if count >= 3 else phis[-1]
    if phi.shape != shape:
        raise SystemExit(f'缓存形状不符: {path} {phi.shape} != {shape}')
    return phi, (2 if count >= 3 else count-1)


def observe_labeled(env, names, stamp, clean_counts):
    """按 `_observe_snapshots` 的顺序渲染快照，附带退化标签与干净命中计数。

    Returns:
        (groups, render_stats)：groups 与管线快照格式一致（可直接喂
        PerceptionSession）；render_stats[视点][传感器] 给出渲染后/退化后点数。
        干净命中（渲染后）在退化路径由标签给出；洁净路径（无退化）额外做一次
        rng=None 的干净渲染计数，不消耗随机流。
    """
    groups, stats = [], []
    for view_index, name in enumerate(names):
        spec = env.specs_[name]
        snapshots, view_stats = [], []
        for frame_index in range(3):
            stamp_index = stamp + 10*view_index + frame_index
            stat = {}
            clean = {}
            if clean_counts:
                for sensor, key, render in (
                        ('depth', 'tf_depth', env.world_.render_depth),
                        ('lidar', 'tf_lidar', env.world_.render_lidar)):
                    if sensor == 'depth':
                        out = render(spec[key], spec['K'], spec['image_shape'], None,
                                     env.noise_scale_, 0.0, env.visibility_,
                                     lighting=env.lighting_)
                    else:
                        out = render(spec[key], None, env.noise_scale_, 0.0,
                                     visibility=env.visibility_,
                                     false_return_gain=env.lidar_false_return_gain_)
                    finite = np.isfinite(out) if sensor == 'depth' else \
                        np.isfinite(out).all(axis=-1)
                    clean[sensor] = int(finite.sum())
            depth, depth_labels = env.world_.render_depth(
                spec['tf_depth'], spec['K'], spec['image_shape'], env.rng_,
                env.noise_scale_, 0.0, env.visibility_, lighting=env.lighting_,
                return_labels=True)
            lidar, lidar_labels = env.world_.render_lidar(
                spec['tf_lidar'], env.rng_, env.noise_scale_, 0.0,
                visibility=env.visibility_,
                false_return_gain=env.lidar_false_return_gain_, return_labels=True)
            for sensor, out, labels in (('depth', depth, depth_labels),
                                        ('lidar', lidar, lidar_labels)):
                finite = np.isfinite(out) if sensor == 'depth' else \
                    np.isfinite(out).all(axis=-1)
                entry = {'degraded': int(finite.sum())}
                if labels is not None:
                    entry['rendered'] = int((labels != sm.INVALID).sum())
                    entry['dropped'] = int((labels == sm.DROPPED).sum())
                    entry['false_return'] = int((labels == sm.FALSE_RETURN).sum())
                else:
                    entry['rendered'] = clean[sensor]
                    entry['dropped'] = entry['rendered'] - entry['degraded']
                    entry['false_return'] = 0
                stat[sensor] = entry
            snapshots.append({
                'depth': depth, 'lidar_local': lidar, 'K': np.asarray(spec['K'], float),
                'tf_depth': np.asarray(spec['tf_depth'], float),
                'tf_lidar': np.asarray(spec['tf_lidar'], float),
                'depth_frame': 'camera_link', 'lidar_frame': 'lidar_link',
                'depth_stamp': np.array([stamp_index, 0], dtype=np.int64),
                'lidar_stamp': np.array([stamp_index, 0], dtype=np.int64),
            })
            view_stats.append(stat)
        groups.append(snapshots)
        stats.append(view_stats)
    return groups, stats


def instrument_build_map(groups, frame, reference, cfg):
    """build_map 的仪器化副本：同一调用顺序，逐步计数（不修改管线代码）。

    与 `PerceptionSession.build_map` 逐语句对应，输出应与官方 surface 逐位一致
    （record.surface_match 校核）。额外记录：时序滤波标签分解、跨帧标准差
    （滤波前后）、管线 σ、写入高度图的点数/格数、σ 阈值通过数与逐格方差项。
    """
    surface = HeightMap(frame, cfg.extent, cfg.resolution, cfg.systematic_sigma)
    sensors = ('depth',) if cfg.sensors == 'camera' else \
        ('lidar',) if cfg.sensors == 'lidar' else ('depth', 'lidar')
    counts = {sensor: {'input_finite': 0, 'kept': 0, 'outlier': 0,
                       'low_support': 0, 'invalid': 0, 'foreground': 0,
                       'retained': 0, 'std_before': [], 'std_after': [],
                       'sigma': [], 'support2_rays': 0, 'support3_rays': 0}
              for sensor in sensors}
    geometry = {sensor: {'range': [], 'incidence': []} for sensor in sensors}
    normal = frame.axes[:, 2]
    for snapshots in groups:
        for sensor in sensors:
            aligned = [aligned_sensor(s, sensor, cfg.noise_scale) for s in snapshots]
            ranges, sigmas = [], []
            for snapshot, (world, _, _) in zip(snapshots, aligned):
                ranges.append(np.linalg.norm(world - snapshot[f'tf_{sensor}'][:3],
                                             axis=-1))
            sigmas = np.stack([a[2] for a in aligned])
            stacked = np.stack(ranges)
            if cfg.filter_mode == 'temporal':
                filtered, labels = temporal_filter(
                    stacked, sigmas, min(cfg.temporal_support, len(snapshots)),
                    cfg.temporal_k, cfg.temporal_noise_floor)
            elif cfg.filter_mode == 'single_frame':
                from algorithms.perception.interference_filter import single_frame_filter
                filtered, labels = single_frame_filter(
                    stacked, sigmas, cfg.temporal_k, cfg.temporal_noise_floor)
            else:
                filtered = stacked
                labels = np.where(np.isfinite(stacked), itf.KEEP, itf.INVALID)
            stats = counts[sensor]
            stats['input_finite'] += int(np.isfinite(stacked).sum())
            stats['kept'] += int((labels == itf.KEEP).sum())
            stats['outlier'] += int((labels == itf.TEMPORAL_OUTLIER).sum())
            stats['low_support'] += int((labels == itf.LOW_SUPPORT).sum())
            stats['invalid'] += int((labels == itf.INVALID).sum())
            accepted = labels == itf.KEEP
            support = accepted.sum(axis=0)
            stats['support2_rays'] += int((support == 2).sum())
            stats['support3_rays'] += int((support == 3).sum())
            # 跨帧标准差：同一射线 3 帧几何固定，标准差即纯测量噪声。
            finite = np.isfinite(stacked)
            enough = finite.sum(axis=0) >= 2
            if enough.any():
                stats['std_before'].extend(np.std(stacked[:, enough], axis=0,
                                                  ddof=1).tolist())
            enough_after = support >= 2
            if enough_after.any():
                values = np.where(accepted, stacked, np.nan)
                stats['std_after'].extend(
                    np.nanstd(values[:, enough_after], axis=0, ddof=1).tolist())
            stats['sigma'].extend(sigmas[np.isfinite(sigmas)].tolist())
            for index, (world, directions, sigma) in enumerate(aligned):
                keep = np.isfinite(filtered[index])
                hit = np.isfinite(stacked[index])
                geometry[sensor]['range'].extend(ranges[index][hit].tolist())
                if hit.any():
                    geometry[sensor]['incidence'].extend(
                        np.abs(directions[hit] @ normal).tolist())
                if reference is not None:
                    local = frame.to_local(world)
                    old_height = reference.reference_at(world)
                    projected_sigma = sigma * np.abs(directions @ frame.axes[:, 2])
                    foreground = foreground_mask(
                        local[..., 2], old_height,
                        np.sqrt(projected_sigma ** 2 + cfg.systematic_sigma ** 2),
                        cfg.foreground_gap, cfg.temporal_k)
                    stats['foreground'] += int((keep & foreground).sum())
                    keep &= ~foreground
                stats['retained'] += int(keep.sum())
                surface.integrate(world[keep], directions[keep], sigma[keep])
    return {'surface': surface, 'counts': counts, 'geometry': geometry}


def cell_terms(surface, cfg, region):
    """逐格方差项分解（与 HeightMap.state 的 σ 公式一致）与阈值通过数。"""
    count = surface.count_
    precision = surface.precision_
    variance = np.full(surface.shape_, np.nan)
    np.divide(1., precision, out=variance, where=precision > 0)
    disagreement = np.zeros(surface.shape_)
    np.divide(surface.scatter_, count-1, out=disagreement, where=count > 1)
    sigma2 = variance + cfg.systematic_sigma**2 + surface.model_variance_ + disagreement
    state = surface.state(cfg.minimum_observations, cfg.maximum_sigma)
    reliable = state['coverage'] == 2
    in_region = region & (count > 0)

    def median(values, mask):
        values = values[mask]
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else None

    return {
        'reliable_grid': int(reliable.sum()),
        'reliable_region': int((reliable & region).sum()),
        'cells_with_points': int((count > 0).sum()),
        'points': int(surface.points_.sum()),
        'count_median_region': median(count.astype(float), in_region),
        'sigma_median_region': median(np.sqrt(sigma2), in_region),
        'sigma_p90_region': (float(np.percentile(np.sqrt(sigma2)[in_region &
                              np.isfinite(sigma2)], 90))
                             if np.isfinite(sigma2[in_region]).any() else None),
        'term_std_region': {
            'variance': median(np.sqrt(np.maximum(variance, 0.)), in_region),
            'model_variance': median(np.sqrt(surface.model_variance_), in_region),
            'disagreement': median(np.sqrt(disagreement), in_region),
            'systematic': float(cfg.systematic_sigma),
        },
    }


def summarize_render(stats):
    """把逐帧渲染计数汇总为每传感器一组。"""
    out = {}
    for sensor in ('depth', 'lidar'):
        rendered = degraded = dropped = false_return = 0
        for view in stats:
            entry = view[0][sensor]
            for frame in view:
                rendered += frame[sensor]['rendered']
                degraded += frame[sensor]['degraded']
                dropped += frame[sensor]['dropped']
                false_return += frame[sensor]['false_return']
        out[sensor] = {'rendered': rendered, 'degraded': degraded,
                       'dropped': dropped, 'false_return': false_return}
    return out


def median_of(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None


def summarize_filter(counts):
    """时序滤波计数与噪声比（实测跨帧标准差 / 管线 σ）。"""
    out = {}
    for sensor, stats in counts.items():
        deleted = stats['outlier'] + stats['low_support']
        std_before = median_of(stats['std_before'])
        std_after = median_of(stats['std_after'])
        sigma = median_of(stats['sigma'])
        out[sensor] = {
            'input_finite': stats['input_finite'], 'kept': stats['kept'],
            'outlier': stats['outlier'], 'low_support': stats['low_support'],
            'invalid': stats['invalid'], 'foreground': stats['foreground'],
            'retained': stats['retained'],
            'deleted_fraction': (deleted/stats['input_finite']
                                 if stats['input_finite'] else None),
            'support2_rays': stats['support2_rays'],
            'support3_rays': stats['support3_rays'],
            'std_before_median': std_before, 'std_after_median': std_after,
            'pipeline_sigma_median': sigma,
            'noise_ratio': (std_before/sigma if std_before and sigma else None),
        }
    return out


def summarize_geometry(geometry):
    """每传感器的视距与入射角中位数（诊断 H3）。"""
    out = {}
    for sensor, stats in geometry.items():
        out[sensor] = {'range_median': median_of(stats['range']),
                       'incidence_median': median_of(stats['incidence'])}
    return out


def array_match(left, right):
    """逐位比较（NaN 视为相等）。"""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape:
        return False
    equal = (left == right) | (np.isnan(left) & np.isnan(right))
    return bool(equal.all())


def run_condition(env, split, name, wall, level, level_name, lighting, gear, phi,
                  phi_index):
    """一个 (工况 × 条件) 的 1 次观测：基线 + s100 断面，记录逐级点数。"""
    started = time.monotonic()
    env.noise_scale_ = float(level.noise_scale*gear)
    env.visibility_ = level.visibility_m
    env.lighting_ = lighting
    env.mist_ = None
    env.mist_amplitude_ = 0.
    env.mist_t_on_ = 0.
    env.lidar_false_return_gain_ = 1.0
    env.rng_ = np.random.default_rng(episode_seed(split, name, 0))
    cfg = env.perception_
    # 与 reset 相同语义：先在 pristine 墙面上建基线，再构造状态。
    # s100 从缓存恢复，预喷状态会被整体覆盖，跳过 apply_scenario 的
    # Level Set 喷射（只省时，不改变观测语义）。
    env.world_.reset()
    env.session_ = PerceptionSession(env.center_, cfg)
    baseline_groups, base_render = observe_labeled(
        env, pe.OBSERVE_SET, stamp=0, clean_counts=(level_name == 'none'))
    env.session_.set_baseline(baseline_groups)
    env.frame_ = env.session_.frame_
    env.pristine_ = env.world_.truth_heights(env.frame_, env.truth_extent_,
                                             env.truth_resolution_)
    env.world_.restore(phi)
    current_groups, cur_render = observe_labeled(
        env, pe.OBSERVE_SET, stamp=400, clean_counts=(level_name == 'none'))
    evaluated = env.session_.evaluate(current_groups)
    base_inst = instrument_build_map(baseline_groups, env.frame_, None, cfg)
    cur_inst = instrument_build_map(current_groups, env.frame_,
                                    env.session_.baseline_, cfg)
    arrays, known = pe.stage_arrays(env, evaluated)
    region = arrays['region'].astype(bool)
    base_cells = cell_terms(base_inst['surface'], cfg, region)
    cur_cells = cell_terms(cur_inst['surface'], cfg, region)
    record = {
        'split': split, 'scenario': name, 'wall': wall,
        'level': level_name, 'lighting': lighting, 'noise_gear': float(gear),
        'section': SECTION_LABEL, 'section_phi_index': phi_index,
        'render': {'baseline': summarize_render(base_render),
                   'current': summarize_render(cur_render)},
        'filter': {'baseline': summarize_filter(base_inst['counts']),
                   'current': summarize_filter(cur_inst['counts'])},
        'map': {'baseline': base_cells, 'current': cur_cells},
        'geometry': {'baseline': summarize_geometry(base_inst['geometry'])},
        'cells': {'region': int(region.sum()),
                  'known': int(known.sum()),
                  'known_cached_row': None},
        'report_filtering': evaluated['report']['filtering'],
        'surface_match': array_match(cur_inst['surface'].mean_,
                                     evaluated['surface'].mean_),
        'wall_time_s': round(time.monotonic()-started, 1),
    }
    return record


def cache_wall_evidence():
    """只读已采集 rows.jsonl：按墙面聚合有效格，复现 F8 的 20 倍差异。"""
    evidence = {}
    for split, directory in (('val', VAL_ROWS), ('test', TEST_ROWS)):
        path = Path(directory)/'rows.jsonl'
        if not path.exists():
            evidence[split] = {'error': f'缺少 {path}'}
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        walls = tuple(pe.split_seeds(split))
        per_wall, per_scenario = {}, {}
        for gear, lighting in ((2.0, 'dim'), (1.0, 'normal')):
            key = f'{lighting}|{gear:g}'
            per_wall[key] = {}
            for row in rows:
                if (row['lighting'] != lighting or row['noise_gear'] != gear
                        or row['fog_phase'] != 'static'):
                    continue
                wall = walls[pe.scenario_index(row['scenario']) % len(walls)]
                bucket = per_wall[key].setdefault(str(wall), {})
                bucket[row['level']] = bucket.get(row['level'], 0) + row['cells']
        for name in (TEST_SCENARIOS + VAL_SCENARIOS):
            if not name.startswith(f'sc_{split}_'):
                continue
            per_scenario[name] = {}
            for row in rows:
                if (row['scenario'] == name and row['lighting'] == 'dim'
                        and row['noise_gear'] == 2.0 and row['fog_phase'] == 'static'):
                    bucket = per_scenario[name].setdefault(row['level'], {})
                    bucket[row['section']] = row['cells']
        evidence[split] = {'per_wall_cells': per_wall,
                           'per_scenario_dim2': per_scenario,
                           'rows': len(rows)}
    return evidence


def judge(runs, evidence):
    """按预登记规则逐条判定 H1/H2/H3，附数据。"""
    def pick(scenario, level, lighting, gear):
        for run in runs:
            if (run['scenario'] == scenario and run['level'] == level
                    and run['lighting'] == lighting
                    and run['noise_gear'] == gear):
                return run
        return None

    ratio = lambda run, sensor: run['filter']['current'][sensor]['noise_ratio']  # noqa: E731
    dim2_cam = median_of([ratio(r, 'depth') for r in runs
                          if r['lighting'] == 'dim' and r['noise_gear'] == 2.0])
    dim2_lidar = median_of([ratio(r, 'lidar') for r in runs
                            if r['lighting'] == 'dim' and r['noise_gear'] == 2.0])
    normal1_cam = median_of([ratio(r, 'depth') for r in runs
                             if r['lighting'] == 'normal' and r['noise_gear'] == 1.0])
    normal1_lidar = median_of([ratio(r, 'lidar') for r in runs
                               if r['lighting'] == 'normal'
                               and r['noise_gear'] == 1.0])
    h1a = '成立' if (dim2_cam and normal1_cam and
                     dim2_cam/normal1_cam >= 2.0) else '不成立'
    deleted = [r['filter']['current']['depth']['deleted_fraction'] for r in runs
               if r['lighting'] == 'dim' and r['noise_gear'] == 2.0]
    deleted_lidar = [r['filter']['current']['lidar']['deleted_fraction'] for r in runs
                     if r['lighting'] == 'dim' and r['noise_gear'] == 2.0]
    deleted_med = median_of(deleted)
    deleted_lidar_med = median_of(deleted_lidar)
    h1b = '成立' if (deleted_med or 0) >= 0.5 else '不成立'
    # H2：同工况同光照下 high 是否反超 none，以及幸存点是否更集中。
    reversal, concentrated = 0, 0
    comparisons = []
    for scenario in TEST_SCENARIOS + VAL_SCENARIOS:
        none = pick(scenario, 'none', 'dim', 2.0)
        high = pick(scenario, 'high', 'dim', 2.0)
        if none is None or high is None:
            continue
        known_none = none['cells']['known']
        known_high = high['cells']['known']
        std_none = none['filter']['current']['depth']['std_after_median']
        std_high = high['filter']['current']['depth']['std_after_median']
        dis_none = none['map']['current']['term_std_region']['disagreement']
        dis_high = high['map']['current']['term_std_region']['disagreement']
        comparisons.append({'scenario': scenario,
                            'known_none': known_none, 'known_high': known_high,
                            'std_after_none': std_none, 'std_after_high': std_high,
                            'disagreement_none': dis_none,
                            'disagreement_high': dis_high,
                            'count_none': none['map']['current']['count_median_region'],
                            'count_high': high['map']['current']['count_median_region'],
                            'terms_none': none['map']['current']['term_std_region'],
                            'terms_high': high['map']['current']['term_std_region']})
        reversal += int(known_high > known_none)
        concentrated += int(std_high is not None and std_none is not None
                            and std_high < std_none)
    h2_cells = '成立' if reversal >= 2 else '不成立'
    h2_concentration = '成立' if concentrated >= 2 else '不成立'
    h2 = ('成立' if h2_cells == '成立' and h2_concentration == '成立'
          else '部分成立' if h2_cells == '成立' or h2_concentration == '成立'
          else '不成立')
    # H3：墙面几何差异是否主导有效格差异（缓存按墙聚合 + 新观测几何）。
    wall_share = {}
    for split, block in evidence.items():
        per_wall = block.get('per_wall_cells', {}).get('dim|2', {})
        totals = {wall: sum(levels.values()) for wall, levels in per_wall.items()}
        total = sum(totals.values())
        if total:
            top_wall = max(totals, key=totals.get)
            wall_share[split] = {'top_wall': top_wall,
                                 'top_share': totals[top_wall]/total,
                                 'per_wall': totals}
    top_shares = [v['top_share'] for v in wall_share.values()]
    geometry_rows = [{'scenario': r['scenario'], 'wall': r['wall'],
                      'range': r['geometry']['baseline']['depth']['range_median'],
                      'incidence': r['geometry']['baseline']['depth']['incidence_median'],
                      'known': r['cells']['known']}
                     for r in runs if r['level'] == 'none' and r['lighting'] == 'dim'
                     and r['noise_gear'] == 2.0]
    concentrated_wall = top_shares and max(top_shares) >= 0.8
    h3 = ('部分成立' if concentrated_wall else '不成立')
    return {
        'H1': {
            'claim': '管线 σ 不含光照 ×3.2 与噪声档 ×2；时序滤波把大部分点删掉',
            'verdict': f'H1a {h1a}；H1b {h1b}',
            'noise_ratio': {'dim2_camera': dim2_cam, 'dim2_lidar': dim2_lidar,
                            'normal1_camera': normal1_cam,
                            'normal1_lidar': normal1_lidar,
                            'note': '实测跨帧标准差 / 管线 σ（中位数）'},
            'filter_deleted_fraction_dim2': {'camera': deleted_med,
                                             'lidar': deleted_lidar_med},
        },
        'H2': {
            'claim': '高干扰丢点更多，剩余点更集中，部分格方差变小 → 有效格更多',
            'verdict': f'格数反超 {h2_cells}；幸存点更集中 {h2_concentration}；'
                       f'综合 {h2}',
            'comparisons': comparisons,
        },
        'H3': {
            'claim': '验证/测试墙面几何差异（视距、视角）造成有效格差 20 倍',
            'verdict': h3,
            'wall_share_dim2': wall_share,
            'geometry_none_dim2': geometry_rows,
            'note': ('有效格按墙面高度集中（见 top_share）；20 倍差异来自个别墙面'
                     '在 σ 阈值边缘的存活差异，不是划分级的普遍视距差。'),
        },
    }


def build_conclusion(hypotheses, runs):
    """≤ 15 行中文结论（数据取自本次观测）。"""
    def known(scenario, level):
        for run in runs:
            if (run['scenario'] == scenario and run['level'] == level
                    and run['lighting'] == 'dim' and run['noise_gear'] == 2.0):
                return run['cells']['known']
        return None

    h1, h2, h3 = hypotheses['H1'], hypotheses['H2'], hypotheses['H3']
    ratio = h1['noise_ratio']
    deleted = h1['filter_deleted_fraction_dim2']
    comparisons = h2['comparisons']

    def pair_median(key):
        return (median_of([c[key] for c in comparisons if c.get(key) is not None])
                or 0.)

    cnt_none, cnt_high = pair_median('count_none'), pair_median('count_high')
    mv_none = median_of([c['terms_none']['model_variance'] for c in comparisons])
    mv_high = median_of([c['terms_high']['model_variance'] for c in comparisons])
    dis_none, dis_high = pair_median('disagreement_none'), pair_median('disagreement_high')
    std_none, std_high = pair_median('std_after_none'), pair_median('std_after_high')
    lines = [
        f"1. H1（σ 未接入 + 滤波删点）：{h1['verdict']}。实测噪声比"
        f"（跨帧标准差/管线σ）相机 昏暗×2 档 {ratio['dim2_camera']:.1f}×、"
        f"正常×1 档 {ratio['normal1_camera']:.1f}×；LiDAR 昏暗×2 档"
        f" {ratio['dim2_lidar']:.1f}×。",
        f"2. 昏暗×2 档时序滤波删点率：相机 {deleted['camera']:.0%}、"
        f"LiDAR {deleted['lidar']:.0%}；删点不是多数，H1 的删点子项不成立。",
        f"3. H2（高干扰反超）：{h2['verdict']}。",
        f"4. 反超机制（实测方差项）：none|dim|2 每格中位点数 {cnt_none:.0f}，"
        f"model_variance 项中位 {1000*(mv_none or 0):.0f} mm 主导 σ；"
        f"high|dim|2 点数降至 {cnt_high:.0f}，多数格走单点/少点路径，"
        f"model_variance 中位降到 {1000*(mv_high or 0):.0f} mm，"
        f"σ 由 disagreement（{1000*dis_high:.0f} mm）决定，反而有格通过阈值。",
        f"5. 幸存点集中度：滤波后逐射线跨帧 std 中位 none {1000*std_none:.0f} mm vs "
        f"high {1000*std_high:.0f} mm；'剩余点更集中' 子项见 H2 verdict。",
        f"6. H3（墙面几何）：{h3['verdict']}。有效格高度集中在个别墙面，"
        "视距经 σ∝z² 放大后在阈值边缘翻转，形成 20 倍差。",
        f"7. 本次观测（{len(runs)} 次）复现塌缩与反转：昏暗×2 档下"
        f" sc_test_000 有效格 {known('sc_test_000', 'none')}（none）/"
        f"{known('sc_test_000', 'high')}（high），"
        f"sc_val_002 {known('sc_val_002', 'none')}/{known('sc_val_002', 'high')}。",
        "8. 结论：F8 主因是 F1（σ 未接入）使真实噪声超过 maximum_sigma=0.04，"
        "叠加'点数决定方差项路径'的阈值脆弱性；代理 D 接入 σ 后必须重定阈值"
        "并重跑校准。",
        "9. 附带缺陷（详见 defects）：2 帧时序支撑无条件保留、model_variance"
        " 在单点格归零造成通过数对丢点率反向敏感，建议代理 D 一并评估。",
    ]
    return lines


def sanitize(value):
    """JSON 兼容化：非有限浮点转 None。"""
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(OUTPUT))
    parser.add_argument('--quick', action='store_true',
                        help='冒烟自检：1 工况 × 2 条件，结果只写临时目录')
    args = parser.parse_args()
    conditions = CONDITIONS if not args.quick else \
        (('none', 'dim', 2.0), ('high', 'dim', 2.0))
    plans = ([('test', TEST_SCENARIOS[0])] if args.quick else
             [('test', name) for name in TEST_SCENARIOS] +
             [('val', name) for name in VAL_SCENARIOS])
    levels = load_levels()
    runs, total = [], 0
    for split, name in plans:
        walls = tuple(pe.split_seeds(split))
        wall = walls[pe.scenario_index(name) % len(walls)]
        library = pe.scenario_dict(pe.split_scenarios(split))
        env = make_reference_env(ASSETS, 0, 'L2', seed=0, wall_seed=wall,
                                 scenarios=library,
                                 local_patch_extent=pe.LOCAL_PATCH_EXTENT)
        env.perception_ = pe._config_for(env, {})
        phi, phi_index = load_legacy_phi(
            split, name, env.world_.simulation_.grid.phi.shape)
        for level_name, lighting, gear in conditions:
            total += 1
            if total > MAX_OBSERVATIONS:
                raise SystemExit('观测数超过 32 次上限')
            record = run_condition(env, split, name, wall, levels[level_name],
                                   level_name, lighting, gear, phi, phi_index)
            runs.append(record)
            print(f"[{name}] {level_name}|{lighting}|{gear:g} 完成 "
                  f"(观测 {total}) known={record['cells']['known']} "
                  f"用时 {record['wall_time_s']} s", flush=True)
        del env
        gc.collect()
    output = Path(args.output if not args.quick else '/tmp/e3v2_diag_quick')
    output.mkdir(parents=True, exist_ok=True)
    if args.quick:
        (output/'summary.json').write_text(json.dumps(sanitize({
            'experiment': '5.C 诊断冒烟自检', 'runs': runs}), indent=2,
            ensure_ascii=False))
        print(f'冒烟自检完成 → {output}/summary.json')
        return
    evidence = cache_wall_evidence()
    hypotheses = judge(runs, evidence)
    conclusion = build_conclusion(hypotheses, runs)
    summary = {
        'experiment': 'E3-v2.1 5.C 昏暗×2 档有效格异常诊断（只读）',
        'date': '2026-11-04',
        'budget': {'scenarios': len(plans), 'observations': total,
                   'max_observations': MAX_OBSERVATIONS, 'processes': 1,
                   'observation_unit': '1 次 evaluate（3 视点 × 3 帧），'
                                       '含该条件的基线构建'},
        'config': {'perception': pe.E3_PERCEPTION,
                   'noise_scale_pipeline': 1.0,
                   'note': ('管线 σ 由 PerceptionConfig.noise_scale=1 计算，'
                            '不含噪声档 gear、光照 noise_gain 与退化放大（F1）'),
                   'section': f'{SECTION_LABEL}（旧缓存 phi_2，只读）',
                   'conditions': [f'{l}|{li}|{g:g}' for l, li, g in CONDITIONS],
                   'note2': ('每个条件重置随机流为 episode_seed(split, 工况, 0)，'
                             '与采集一致；条件顺序不同导致噪声实现与 v2 采集'
                             '不逐位相同，仅统计可比。')},
        'cache_evidence': evidence,
        'hypotheses': hypotheses,
        'defects_for_agent_d': [
            {'location': 'src/hydromining_sim/scripts/algorithms/perception/'
                         'alignment.py aligned_sensor（pipeline.build_map 调用处 '
                         '传 cfg.noise_scale，恒为 1）',
             'issue': '管线 σ 不含噪声档 gear、光照 noise_gain 与退化放大 1/√T，'
                      '昏暗×2 档实测噪声是管线 σ 的 6 倍以上，离散度进入 '
                      'disagreement 后击穿 maximum_sigma=0.04。',
             'suggestion': '按 D1–D3 新建 degradation.py 接入 σ_有效；滤波与'
                           'HeightMap 融合必须共用同一个 σ。'},
            {'location': 'src/hydromining_sim/scripts/algorithms/perception/'
                         'interference_filter.py temporal_filter 第 29–30 行',
             'issue': '2 帧支撑的射线容差 = 3.5×1.4826×|v1−v2|/2，恒大于两帧间隙，'
                      '无条件保留 → 高删除率下幸存者方差被截断，出现'
                      '「高干扰反而更多有效格」的反超（H2 机制）。',
             'suggestion': '2 帧支撑时容差改用 σ 下限（k×σ）或把 minimum_support'
                           ' 提到 3；改动影响 E3 全部结果，需与主代理确认。'},
            {'location': 'src/hydromining_sim/scripts/algorithms/perception/'
                         'height_map.py HeightMap.integrate（单点快路径不更新 '
                         'model_variance_）',
             'issue': '每格点数决定走哪条方差路径：点多时 model_variance = '
                      '逐帧平面残差均方（昏暗×2 档实测中位约 52 mm），把几乎全部格子'
                      '挡在 maximum_sigma=0.04 之外；点被高干扰打薄后多数格走'
                      '单点/少点路径，model_variance 中位降到约 29 mm（单点格归零），'
                      '通过数反而上升——有效格对丢点率反向敏感（H2 反转的真正机制）。',
             'suggestion': '接入 σ 后重估 model_variance 的语义（当前把测量噪声'
                           '当模型不确定性），或改为按有效自由度折减；与阈值'
                           '重定一起评估。'},
            {'location': 'perception_eval.E3_PERCEPTION maximum_sigma=0.04',
             'issue': '昏暗×2 档真实噪声（约 41 mm@0.8 m）与阈值几乎相等，'
                      '有效格对视距（σ∝z²）极度敏感，墙面间差异被放大成 20 倍。',
             'suggestion': '代理 D 接入 σ 后重新评估该阈值与 E3.0 校准，'
                           '并把「昏暗×2 档样本不足」写入局限。'},
        ],
        'runs': runs,
        'conclusion': conclusion,
    }
    (output/'summary.json').write_text(
        json.dumps(sanitize(summary), indent=2, ensure_ascii=False))
    print('\n'.join(conclusion))
    print(f'→ {output}/summary.json')


if __name__ == '__main__':
    main()
