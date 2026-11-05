#!/usr/bin/env python3
"""E2.6 提速完整贪心序列等价验证（E3v2 补正计划 5.F，01 计划 3.4 节）。

在实验层直接构造两个 LocalSpraySimulation（不走 SurrogateWorld）：
- 旧路径：sub_block=False、reinitialize_narrow=None、reinitialize_interval_s=0.5
  （全网格 + 全量 skfmm 重初始化，即提速前求解器行为）；
- 新路径：sub_block=True、reinitialize_narrow=0.06、reinitialize_interval_s=1.0
  （活动子块 + 窄带重初始化，即提速后默认参数）。

流程：5 个 test 工况各自先执行工况预喷，再由旧路径按真值缺口贪心决定喷射点，
新路径照搬同一 (u, v, duration) 序列逐发重放（喷射点由旧路径决定，避免轨迹
分叉）；每一发后比较真值高度图逐格差的 RMS 与最大值，判据为全部发次
RMS < 0.5 mm。另设 float32 续跑探针：从贪心中途快照（float32 / float64）续跑
并重新贪心决策，与从头跑的旧路径轨迹逐发比对，用以解释 E3 断面缓存
matches_s100_fraction = 0.25 的来源（断面续跑从 float32 的 S50 快照出发、在
提速后的新路径求解器上重决策，再与旧求解器从头轨迹的 S100 做 atol=1e-5 比对）。

启动时先以 1 发小喷射运行时确认旧路径可调用；不可用即停止并报告（退出码 2）。
不修改 configs/sim_v2.lock.json 中的任何锁内文件。

命令（先 source setup_env.sh）：
    # 冒烟：1 个工况、前 3 发（本机多代理并行时进程数 ≤2）
    nice -n 10 python experiments/ch2_simulation/e2_6_speedup_sequence.py --smoke
    # 正式：5 个工况完整序列（用户启动）
    nice -n 10 python experiments/ch2_simulation/e2_6_speedup_sequence.py --workers 4
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))

from algorithms.erosion_model import SprayAction  # noqa: E402
from algorithms.local_spray_simulation import (  # noqa: E402
    LocalSpraySimulation, surface_rays)
from algorithms.spray_simulation import SpraySimulation  # noqa: E402
from algorithms.task_spec import TaskSpec  # noqa: E402
from experiments.common import splits as splits_lib  # noqa: E402
from experiments.common.scenarios import as_shots, wall_seed  # noqa: E402

ASSETS = ROOT/'results/thesis/E2.5/assets'
TASK_YAML = ROOT/'src/hydromining_robot/config/phase7_large_task.yaml'
OUTPUT = ROOT/'results/thesis/E2.6_speedup/sequence'
SPLIT = 'test'
SCENARIOS = ('sc_test_000', 'sc_test_006', 'sc_test_012', 'sc_test_018', 'sc_test_024')

# 真值口径与贪心规则常量，与 experiments/common/perception_eval.py 保持一致。
TRUTH_EXTENT, TRUTH_RESOLUTION = .5, .005
LOCAL_PATCH_EXTENT = .70      # 阶段 3 口径：0.72 m 在粗糙墙面上体素超 3M 上限
MAX_RETREAT_FRACTION = .70    # 防打穿：累计退缩不超过壁厚 70%
ORACLE_TARGET_FACTOR = 1.1    # 贪心目标 = 1.1 × required
ORACLE_GOAL_FRACTION = .97    # 达标停止：区域达到目标的比例阈值
DURATION_RANGE = (2., 8.)     # 与 rl_env.DURATION_RANGE 一致
RMS_CRITERION_M = .0005       # 01 计划 3.4：全部发次真值高度图 RMS < 0.5 mm

# 求解器双路径参数（e2_6_speedup_equivalence.py 同款口径）。
OLD_PATH = dict(sub_block=False, reinitialize_narrow=None, reinitialize_interval_s=.5)
NEW_PATH = dict(sub_block=True, reinitialize_narrow=.06, reinitialize_interval_s=1.)

# 真值栅格采样线（WallFrame.grid 的同一约定：line=(i+0.5)*res-extent/2）。
_TRUTH_SIZE = int(round(TRUTH_EXTENT/TRUTH_RESOLUTION))
_TRUTH_LINE = (np.arange(_TRUTH_SIZE)+.5)*TRUTH_RESOLUTION - TRUTH_EXTENT/2


def heights_of(sim, phi=None):
    """当前（或指定）φ 的真值前表面高度图，布局与 WallFrame.grid 的 (v, u) 一致。"""
    phi = sim.grid.phi if phi is None else phi
    scene = sim.model.surface_scene(phi, sim.grid.origin, sim.grid.spacing)
    return surface_rays(scene, _TRUTH_LINE, _TRUTH_LINE)


def diff_stats(h_old, h_new):
    """两张高度图逐格差的 RMS / 最大值（只算双侧有限的格子）。"""
    valid = np.isfinite(h_old) & np.isfinite(h_new)
    diff = h_new[valid] - h_old[valid]
    if not diff.size:
        return float('nan'), float('nan'), 0
    return (float(np.sqrt(np.mean(diff*diff))),
            float(np.max(np.abs(diff))), int(valid.sum()))


def greedy_decision(pristine, heights_now, local, region, margin,
                    required, target, limit):
    """真值缺口贪心决策，与 perception_eval.oracle_trajectory 逐条一致。

    Returns:
        (reason, shot)：reason ∈ {'continue', 'goal', 'through_cut'}；
        shot = (u, v, duration)，仅 reason='continue' 时非 None。
    """
    delta = pristine - heights_now
    if np.mean(delta[region] >= target) >= ORACLE_GOAL_FRACTION:
        return 'goal', None
    if np.nanmax(delta[margin]) > limit:
        return 'through_cut', None
    deficit = np.where(region, target - np.nan_to_num(delta, nan=-np.inf), -np.inf)
    flat = int(np.nanargmax(deficit))
    uv = local.reshape(-1, 3)[flat, :2]
    duration = float(np.clip(6.*max(float(deficit.ravel()[flat]), 0.)/required,
                             DURATION_RANGE[0], DURATION_RANGE[1]))
    return 'continue', (float(uv[0]), float(uv[1]), duration)


def spray(sim, u, v, duration, pressure, standoff, attempts=3):
    """执行一发并提交状态；墙钟预算错误带重试，打穿不提交（与生产同语义）。

    Returns:
        (stats, status)：status ∈ {'ok', 'through_cut', 'budget'}。
    """
    action = SprayAction(np.array([u, v, standoff]), np.array([0., 0., -1.]),
                         float(pressure), float(duration))
    for attempt in range(attempts):
        try:
            phi, stats = sim.simulate(action)
        except ValueError as error:
            message = str(error)
            if 'Through-cut detected' in message:
                return None, 'through_cut'
            if 'wall-time budget' not in message:
                raise
            if attempt == attempts-1:
                return None, 'budget'
            time.sleep(4. + 4.*np.random.default_rng(attempt).random())
            continue
        sim.commit(phi)
        return stats, 'ok'
    return None, 'budget'


def check_old_path(mesh):
    """运行时确认旧路径可调用：旧参数构造 + 1 发小喷射；失败即按约定停止。"""
    try:
        sim = SpraySimulation(str(mesh), resolution=(48, 48, 32), dt=.2,
                              wall_budget_s=120., **OLD_PATH)
        grid = sim.grid
        center = grid.origin + np.asarray(grid.resolution)*grid.spacing/2.
        top = grid.origin[2] + grid.resolution[2]*grid.spacing
        action = SprayAction(np.array([center[0], center[1], top+.05]),
                             np.array([0., 0., -1.]), 30., 2.)
        sim.simulate(action)
    except Exception as error:  # noqa: BLE001 —— 任何失败都按"旧路径不可用"处理
        print(f'旧路径不可用，按约定停止并报告：{type(error).__name__}: {error}',
              file=sys.stderr)
        raise SystemExit(2)
    print('[check] 旧路径可调用（全网格 + 全量 skfmm 重初始化，1 发冒烟通过）')


def _snapshot(sim):
    return np.asarray(sim.grid.phi).copy()


def _restore(sim, phi):
    """把快照写回求解器状态（等价于 SurrogateWorld.restore）。"""
    sim.grid.phi = np.asarray(phi).astype(sim.grid.phi.dtype, copy=True)


def _shot_row(name, shot_no, phase, u, v, duration, truth_fraction,
              rms, max_diff, cells, status_old, status_new):
    return {'scenario': name, 'shot': shot_no, 'phase': phase,
            'u': float(u), 'v': float(v), 'duration_s': float(duration),
            'truth_fraction': float(truth_fraction),
            'rms_m': rms, 'max_m': max_diff, 'valid_cells': cells,
            'criterion_ok': bool(rms < RMS_CRITERION_M) if rms == rms else None,
            'status_old': status_old, 'status_new': status_new}


def run_scenario(name, out_root, max_shots, probe=True):
    """单工况：预喷 + 旧路径贪心序列 + 新路径照搬重放 + float32 续跑探针。"""
    spec = TaskSpec.from_yaml(TASK_YAML)
    task = spec.as_dict()
    kernel = spec.erosion_kernel()
    wall = wall_seed(SPLIT, name)
    mesh = splits_lib.mesh_path(ASSETS, wall)
    library = {s.name: s for s in splits_lib.scenarios(SPLIT)}
    presets = as_shots(library[name]) if name in library else ()

    pressure, standoff = task['pressure_mpa'], task['standoff_m']
    work = Path(out_root)/'work'/name
    common = dict(dt=.2, wall_budget_s=180., spacing=task['geometry_spacing_m'],
                  patch_extent=LOCAL_PATCH_EXTENT,
                  wall_thickness=task['wall_thickness_m'], kernel=kernel)
    t0 = time.monotonic()
    sim_old = LocalSpraySimulation(
        str(mesh), task['source_coal_pose'], task['region_center_world'],
        task['wall_normal_world'], str(work/'old'), **OLD_PATH, **common)
    sim_new = LocalSpraySimulation(
        str(mesh), task['source_coal_pose'], task['region_center_world'],
        task['wall_normal_world'], str(work/'new'), **NEW_PATH, **common)
    construct_s = time.monotonic()-t0

    # 真值口径与贪心掩码（两个求解器共用同一任务坐标系）。
    local = sim_old.frame_.grid(TRUTH_EXTENT, TRUTH_RESOLUTION)
    radius = task['diameter']/2
    region = np.linalg.norm(local[..., :2], axis=-1) <= radius
    margin = np.linalg.norm(local[..., :2], axis=-1) <= radius+.1
    required = task['required_depth']
    target = ORACLE_TARGET_FACTOR*required
    limit = MAX_RETREAT_FRACTION*task['wall_thickness_m']
    pristine = heights_of(sim_old, sim_old.initial_phi)
    initial_identical = bool(np.array_equal(sim_old.initial_phi, sim_new.initial_phi))

    rows, old_decisions, old_phis = [], [], []
    stop_reason, shot_no, status_old, status_new = 'max_shots', 0, 'ok', 'ok'

    def _measure_and_record(phase, u, v, duration):
        """逐发比较两路径真值高度图并记行（调用时两路径均已执行该发）。"""
        nonlocal shot_no
        shot_no += 1
        h_old, h_new = heights_of(sim_old), heights_of(sim_new)
        rms, max_diff, cells = diff_stats(h_old, h_new)
        fraction = float(np.mean((pristine-h_old)[region] >= required))
        rows.append(_shot_row(name, shot_no, phase, u, v, duration, fraction,
                              rms, max_diff, cells, status_old, status_new))
        return rms

    # 阶段一：工况预喷（点位固定，两路径同点执行，逐发比对）。
    for (u, v), duration in presets:
        duration = min(float(duration), DURATION_RANGE[1])
        _, status_old = spray(sim_old, u, v, duration, pressure, standoff)
        _, status_new = spray(sim_new, u, v, duration, pressure, standoff)
        _measure_and_record('preset', u, v, duration)
        if status_old != 'ok' or status_new != 'ok':
            stop_reason = f'preset_{status_old}_{status_new}'
            break

    # 阶段二：旧路径贪心决定喷射点，新路径照搬重放，逐发比对。
    # old_phis[i] = 旧路径第 i 发贪心之后的快照（i=0 表示预喷之后）。
    old_phis.append(_snapshot(sim_old))
    while status_old == 'ok' and status_new == 'ok' and len(old_decisions) < max_shots:
        heights_now = heights_of(sim_old)
        reason, shot = greedy_decision(pristine, heights_now, local, region,
                                       margin, required, target, limit)
        if reason != 'continue':
            stop_reason = reason
            break
        u, v, duration = shot
        _, status_old = spray(sim_old, u, v, duration, pressure, standoff)
        if status_old != 'ok':
            stop_reason = status_old
            break
        _, status_new = spray(sim_new, u, v, duration, pressure, standoff)
        old_decisions.append(shot)
        _measure_and_record('greedy', u, v, duration)
        old_phis.append(_snapshot(sim_old))
        if status_new != 'ok':
            stop_reason = status_new
            break

    # 阶段三：float32 缓存续跑探针（5.F 第 4 项）。
    # 三臂分解：f32_new 复现生产组合（float32 起点 + 新路径重决策），
    # f64_new 剥离量化、f32_old 固定求解器，归因 matches_s100_fraction=0.25。
    n = len(old_decisions)
    probe_rows, arms = [], []
    if probe and n >= 2:
        k = n//2
        quantization = float(np.max(np.abs(np.asarray(old_phis[k], np.float32)
                                           - old_phis[k])))
        plans = (('f32_new', sim_new, np.asarray(old_phis[k], np.float32), 'float32', 'new'),
                 ('f64_new', sim_new, old_phis[k], 'float64', 'new'),
                 ('f32_old', sim_old, np.asarray(old_phis[k], np.float32), 'float32', 'old'))
        for label, sim, start, start_dtype, solver in plans:
            _restore(sim, start)
            arm_decisions = []
            for j in range(1, n-k+1):
                heights_now = heights_of(sim)
                reason, shot = greedy_decision(pristine, heights_now, local,
                                               region, margin, required, target, limit)
                if reason != 'continue':
                    break
                u, v, duration = shot
                _, status = spray(sim, u, v, duration, pressure, standoff)
                if status != 'ok':
                    break
                arm_decisions.append(shot)
                ref_phi = old_phis[k+j]
                phi_diff = float(np.max(np.abs(np.asarray(sim.grid.phi)-ref_phi)))
                h_ref, h_arm = heights_of(sim_old, ref_phi), heights_of(sim)
                rms, max_diff, cells = diff_stats(h_ref, h_arm)
                probe_rows.append({
                    'scenario': name, 'arm': label, 'solver': solver,
                    'start_dtype': start_dtype, 'arm_shot': j,
                    'count': float(k+j),
                    'u': float(u), 'v': float(v), 'duration_s': float(duration),
                    'decision_match': bool(shot == old_decisions[k+j-1]),
                    'reference_u': old_decisions[k+j-1][0],
                    'reference_v': old_decisions[k+j-1][1],
                    'reference_duration_s': old_decisions[k+j-1][2],
                    'phi_max_abs_diff_m': phi_diff,
                    'height_rms_m': rms, 'height_max_m': max_diff,
                    'valid_cells': cells})
            final = np.asarray(sim.grid.phi)
            ref_final = np.asarray(old_phis[n], np.float32)
            matches = bool(np.allclose(final, ref_final, rtol=0., atol=1e-5))
            h_final_ref = heights_of(sim_old, old_phis[n])
            rms, max_diff, _ = diff_stats(h_final_ref, heights_of(sim))
            arms.append({'arm': label, 'solver': solver, 'start_dtype': start_dtype,
                         'shots': len(arm_decisions),
                         'decision_matches': sum(r['decision_match']
                                                 for r in probe_rows
                                                 if r['arm'] == label),
                         'matches_s100_style': matches,
                         'final_phi_max_abs_diff_m': float(
                             np.max(np.abs(final-ref_final))),
                         'final_height_rms_m': rms, 'final_height_max_m': max_diff,
                         'start_quantization_m': quantization})

    greedy_rows = [r for r in rows if r['phase'] == 'greedy']
    valid_rows = [r for r in rows if r['rms_m'] == r['rms_m']]
    return {
        'result': {
            'scenario': name, 'wall': int(wall), 'mesh': mesh.name,
            'preset_shots': len(presets), 'greedy_shots': n,
            'total_shots': shot_no, 'stop_reason': stop_reason,
            'construction_s': round(construct_s, 1),
            'initial_phi_identical': initial_identical,
            'criterion_pass': bool(valid_rows and len(valid_rows) == len(rows)
                                   and all(r['criterion_ok'] for r in rows)),
            'max_rms_m': max((r['rms_m'] for r in valid_rows), default=float('nan')),
            'max_height_diff_m': max((r['max_m'] for r in valid_rows),
                                     default=float('nan')),
            'max_rms_greedy_m': max((r['rms_m'] for r in greedy_rows
                                     if r['rms_m'] == r['rms_m']),
                                    default=float('nan')),
            'probe_k': n//2 if probe and n >= 2 else None,
            'probe_arms': arms,
        },
        'rows': rows, 'probe_rows': probe_rows,
    }


def _worker(payload):
    """进程池入口：单工况独立执行（fork 上下文）。"""
    name, out_root, max_shots, probe = payload
    return run_scenario(name, out_root, max_shots, probe)


def _probe_explanation(arms):
    """由三臂探针结果归因 matches_s100_fraction = 0.25 的来源。"""
    if not arms:
        return '探针未运行（贪心发数不足 2，无法取中途快照）'
    by = {a['arm']: a for a in arms}
    lines = [f"S50 快照 float32 量化最大偏差 {by['f32_old']['start_quantization_m']:.3e} m"]
    same = by.get('f32_old', {}).get('matches_s100_style')
    cross = by.get('f32_new', {}).get('matches_s100_style')
    if same and cross:
        lines.append('float32 续跑在两路径下均复现从头跑轨迹：本工况不支持'
                     '量化/路径差异解释，matches_s100 不匹配疑为决策翻转个例')
    elif same and not cross:
        lines.append('同求解器 float32 续跑可复现（f32_old 匹配）、跨求解器不匹配'
                     '（f32_new 不匹配）：差异主要来自求解器路径切换（活动子块 + '
                     '窄带重初始化），float32 量化单独不足以翻转决策')
    elif not same:
        lines.append('同求解器 float32 续跑已不匹配（f32_old 不匹配）：float32 量化'
                     '即可翻转贪心 argmax 造成轨迹分叉，叠加求解器差异后即生产中'
                     'matches_s100_fraction = 0.25 的来源')
    flips = sum(1 for a in arms for _ in range(a['shots']-a['decision_matches']))
    lines.append(f'三臂共 {flips} 处贪心决策与从头跑不一致（逐发记录见 probe_rows.jsonl）')
    return '；'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='E2.6 提速完整贪心序列等价验证（5.F）')
    parser.add_argument('--smoke', action='store_true',
                        help='冒烟：1 个工况、前 3 发，写 smoke 子目录')
    parser.add_argument('--scenarios', default=','.join(SCENARIOS),
                        help='逗号分隔的工况名列表')
    parser.add_argument('--max-shots', type=int, default=80,
                        help='贪心发数预算（预喷不计；生产口径 80）')
    parser.add_argument('--workers', type=int, default=1,
                        help='工况级并行进程数（本机多代理冒烟时 ≤2）')
    parser.add_argument('--output', default=str(OUTPUT))
    parser.add_argument('--no-probe', action='store_true',
                        help='跳过 float32 续跑探针')
    args = parser.parse_args()
    if args.smoke:
        args.scenarios, args.max_shots, args.workers = 'sc_test_000', 3, 1
        args.output = str(Path(OUTPUT)/'smoke')

    names = tuple(s.strip() for s in args.scenarios.split(',') if s.strip())
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    probe = not args.no_probe

    # 先确认旧路径可调用（1 发）；不可用即停止并报告。
    check_old_path(splits_lib.mesh_path(ASSETS, wall_seed(SPLIT, names[0])))

    started = time.time()
    payloads = [(name, str(out_root), args.max_shots, probe) for name in names]
    if args.workers > 1 and len(payloads) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('fork')) as pool:
            outputs = list(pool.map(_worker, payloads))
    else:
        outputs = [_worker(payload) for payload in payloads]

    rows = [row for out in outputs for row in out['rows']]
    probe_rows = [row for out in outputs for row in out['probe_rows']]
    results = [out['result'] for out in outputs]
    with (out_root/'rows.jsonl').open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    with (out_root/'probe_rows.jsonl').open('w') as stream:
        for row in probe_rows:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')

    probe_arms = [arm for result in results for arm in result['probe_arms']]
    summary = {
        'experiment': 'E2.6_speedup/sequence',
        'mode': 'smoke' if args.smoke else 'formal',
        'criterion': {'metric': '真值高度图逐格差 RMS', 'threshold_m': RMS_CRITERION_M,
                      'scope': '全部发次（预喷 + 贪心）'},
        'scenarios': results,
        'pass_all': bool(results) and all(r['criterion_pass'] for r in results),
        'probe_explanation': _probe_explanation(probe_arms),
        'wall_time_s': round(time.time()-started, 1),
    }
    (out_root/'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    manifest = {
        'experiment': 'E2.6_speedup/sequence',
        'plan_section': 'E3v2 补正计划 5.F（01 计划 3.4 节验收）',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'command': ' '.join(sys.argv),
        'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                     capture_output=True, text=True).stdout.strip(),
        'git_dirty': bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                                        capture_output=True, text=True).stdout.strip()),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'split': SPLIT, 'scenarios': list(names), 'max_shots': args.max_shots,
        'solver_old_path': OLD_PATH, 'solver_new_path': NEW_PATH,
        'local_patch_extent_m': LOCAL_PATCH_EXTENT, 'wall_budget_s': 180.,
        'task': {key: task_value for key, task_value in
                 TaskSpec.from_yaml(TASK_YAML).as_dict().items()
                 if key not in ('viewpoints',)},
        'truth_grid': {'extent_m': TRUTH_EXTENT, 'resolution_m': TRUTH_RESOLUTION},
        'greedy_rule': {'target_factor': ORACLE_TARGET_FACTOR,
                        'goal_fraction': ORACLE_GOAL_FRACTION,
                        'max_retreat_fraction': MAX_RETREAT_FRACTION,
                        'duration_clip_s': list(DURATION_RANGE),
                        'source': 'experiments/common/perception_eval.oracle_trajectory'},
        'probe': {'arms': ['f32_new', 'f64_new', 'f32_old'],
                  'matches_metric': 'np.allclose(final_phi, float32(ref), rtol=0, atol=1e-5)'},
        'notes': [
            '旧几何缓存由旧求解器生成：results/thesis/E3.cache/test/*.npz（2026-11-02）'
            '在提速提交之前生成，对应旧路径参数（全网格 + 全量 skfmm）；本实验旧路径'
            '即该求解器口径。',
            'matches_s100_fraction = 0.25 机制：断面续跑从 float32 的 S50 快照恢复、'
            '在提速后的新路径求解器上重新贪心决策，最终 φ 与旧求解器从头轨迹的 '
            'S100（float32）做 atol=1e-5 比对；float32 量化、贪心 argmax 翻转与'
            '新旧求解器差异三者共同作用。',
            '本实验在任务坐标系（WallFrame.from_normal）下执行，不经过 L2 观测会话'
            '拟合；新旧路径共享同一坐标系与同一喷射序列，逐格差判据不受影响。',
        ],
    }
    (out_root/'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str))

    print(f"[done] {len(names)} 个工况，{len(rows)} 发，pass_all={summary['pass_all']}")
    for result in results:
        print(f"  {result['scenario']}: 贪心 {result['greedy_shots']} 发，"
              f"stop={result['stop_reason']}，max_rms={result['max_rms_m']:.3e} m，"
              f"判据 {'通过' if result['criterion_pass'] else '未通过/不完整'}")
    print(f'  探针：{summary["probe_explanation"]}')
    print(f'  输出：{out_root}')


if __name__ == '__main__':
    main()
