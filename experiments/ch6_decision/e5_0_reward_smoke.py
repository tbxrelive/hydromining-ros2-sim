#!/usr/bin/env python3
"""E5.0 奖励性质冒烟（⛔ 关卡）：策略运行不收敛到打穿，且回报排序严格。

在确定性 L0 平壁环境上跑三类回合：
  rule   —— 规则策略（RulePolicy 选点+时长）直到终局/截断，断言不打穿；
  drill  —— 退化反事实（同点 8 s 直钻）到 through_cut，作为打穿回报上样；
  achieved —— 最省达标构造（预喷 + 单步 2 s），作为达标回报下样。
断言：任意打穿回合回报 < 任意达标回合回报（严格），且被公式界包住。
结果三件套写 results/thesis/E5.0/<run>/（manifest/episodes/summary）。
冒烟 ≤2 回合、≤100 步、单进程（机器满载时不启动长任务）。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/hydromining_sim/scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algorithms.perception.kinematics import look_at  # noqa: E402
from algorithms.perception.wall_frame import WallFrame  # noqa: E402
from algorithms.planning.fast_heightfield import FastHeightfieldEnv  # noqa: E402
from algorithms.planning.residual_policy import (  # noqa: E402
    best_through_cut_upper_bound, configure_e5_reward, encode_spray,
    safe_failure_penalty, worst_achieved_lower_bound)
from experiments.common.records import RunWriter  # noqa: E402
import common  # noqa: E402

# 最省达标构造的工况预喷（与 test_e5_reward_residual 同一构造：fraction_lower
# 0.8979 < 0.9、φ0≈0.9482，单步 2 s 在规则 argmax 处翻盘达标）。
A_SCENARIO = [
    ((float(u), float(v)), 6.) for u in np.arange(-.18, .18 + 1e-9, .06)
    for v in np.arange(-.18, .18 + 1e-9, .06) if np.hypot(u, v) <= .18] + [
    ((-.18173536658287048, -.08350003510713577), 6.),
    ((-.08350003510713577, -.18173536658287048), 6.)]


def make_env(max_steps=128, scenarios=None, names=None):
    """确定性 L0 平壁环境（奖励常量走 E5.0 配置，默认安全失败惩罚）。"""
    frame = WallFrame.from_normal([0, 0, 0], [-1, 0, 0])
    pose = look_at(np.array([-.8, 0., 0.]), np.zeros(3))
    intrinsics = np.array([[171.7, 0, 160], [0, 171.7, 120], [0, 0, 1]])
    scenarios = scenarios if scenarios is not None else {'empty': {'shots': []}}
    env = FastHeightfieldEnv(
        np.zeros((144, 144)), frame, [pose], intrinsics, (240, 320),
        pressure=30., standoff=.5, noise_scale=0., max_steps=max_steps,
        scenario_names=names, scenarios=scenarios)
    return env


def run_episode(env, action_fn, max_steps):
    """跑一个回合，返回逐回合记录（回报/步数/判决如实记录）。"""
    obs, info = env.reset(options={'scenario': env.scenario_names_[0], 'mesh_index': 0})
    total, steps, verdict = 0., 0, None
    while verdict is None and steps < max_steps:
        obs, reward, terminated, truncated, step_info = env.step(action_fn(env, obs))
        total += float(reward)
        steps += 1
        if terminated or truncated:
            verdict = step_info['verdict']
    verdict = verdict or 'truncated'
    return {'return': float(total), 'steps': steps, 'verdict': verdict,
            'truth': env.last_assessment_['status'],
            'phi_final': float(env.last_progress_)}


def main():
    args = common.build_parser(__doc__).parse_args()
    params = common.resolve_params(args, 'E5.0')
    env = make_env(max_steps=params['max_steps'])
    penalty = configure_e5_reward(env)
    cost, d_max, d_min = env.cost_spray_per_s_, env.duration_range_[1], env.duration_range_[0]
    lower = worst_achieved_lower_bound(cost, d_max, env.max_steps_, env.terminal_reward_)
    upper = best_through_cut_upper_bound(cost, d_min, penalty, .99, 8.)
    rows = []
    # 三类回合共 ≤ max_steps + 7 步（冒烟 max_steps=30 时 ≤37 步 < 100）。
    kinds = ['rule', 'drill', 'achieved']
    for kind in kinds:
        if kind == 'rule':
            scenarios, names = {'empty': {'shots': []}}, ['empty']
            action = lambda e, obs: e.rule_action()  # noqa: E731
        elif kind == 'drill':
            scenarios, names = {'empty': {'shots': []}}, ['empty']
            action = lambda e, obs: np.array([0., 0., 1.], np.float32)  # noqa: E731
        else:
            scenarios, names = {'a': {'shots': A_SCENARIO}}, ['a']
            action = lambda e, obs: np.append(e.rule_action()[:2], -1.).astype(np.float32)  # noqa: E731
        episode_env = make_env(max_steps=params['max_steps'], scenarios=scenarios, names=names)
        configure_e5_reward(episode_env, penalty)
        record = run_episode(episode_env, action, params['max_steps'])
        record.update(episode=len(rows), policy=kind)
        rows.append(record)
    # ⛔ 断言：策略运行不打穿；打穿/达标回报排序严格；公式界包住样本。
    rule_rows = [r for r in rows if r['policy'] == 'rule']
    through = [r for r in rows if r['verdict'] == 'through_cut']
    achieved = [r for r in rows if r['verdict'] == 'achieved']
    assert all(r['verdict'] != 'through_cut' for r in rule_rows), '规则策略收敛到打穿'
    ordering = all(t['return'] < a['return'] for t in through for a in achieved)
    assert not achieved or not through or ordering, '打穿回报未严格低于达标回报'
    assert all(r['return'] <= upper for r in through)
    assert all(r['return'] >= lower for r in achieved) or not achieved
    with RunWriter(params['output'], 'E5.0', {
            **params, 'penalty': penalty, 'reward_lower_bound': lower,
            'reward_upper_bound': upper}) as writer:
        for record in rows:
            writer.write_episode(record)
        summary = writer.finish(['return', 'steps'], extra={
            'penalty': penalty, 'reward_bounds': {'achieved_lower': lower,
                                                  'through_cut_upper': upper},
            'ordering_strict': bool(ordering),
            'no_through_cut_in_rule': True,
            'through_cut_returns': [r['return'] for r in through],
            'achieved_returns': [r['return'] for r in achieved]})
    print(f"E5.0 冒烟完成: {len(rows)} 回合 -> {params['output']}/summary.json")
    print(f"  安全惩罚 P={penalty:.2f}  达标下界 {lower:.2f}  打穿上界 {upper:.2f}  "
          f"排序严格 {ordering}")


if __name__ == '__main__':
    main()
