"""E5.0 奖励性质与 E5.3 残差/护盾单测（阶段 6 关卡）。

覆盖：
1. E5.0 奖励界：用奖励公式的界证明"任意打穿回合的回报 < 任意达标回合的回报"
   （含误达虚报，同形同罚），并构造最坏达标回合与最好打穿回合断言严格不等式；
   旧失败惩罚 5 不能保证排序（文档化缺陷）。
2. E5.3 防贯穿护盾：执行前预测、回滚语义（状态不变）、与生产 through_cut
   判定及奖励公式逐位一致。
3. E5.3 残差策略：残差关闭/为零时逐位等于纯规则；残差限幅与径向约束。
4. 训练入口（phase7_train_large / phase7_training_jobs）参数解析与
   fidelity 报告签名解析。
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from algorithms.perception.kinematics import look_at
from algorithms.perception.wall_frame import WallFrame
from algorithms.planning import residual_policy
from algorithms.planning.fast_heightfield import FastHeightfieldEnv
from algorithms.planning.observations import potential_reward
from algorithms.planning.residual_policy import (
    ResidualGymEnv, ResidualPolicy, ThroughCutShield, best_through_cut_upper_bound,
    configure_e5_reward, decode_spray, encode_spray, predict_heightfield_retreat,
    rule_action_for, safe_failure_penalty, worst_achieved_lower_bound)

ROOT = Path(__file__).parents[2]

# L0 默认任务参数（与 TaskSpec/测试环境一致）。
COST, TERMINAL, DUR_MAX, DUR_MIN, MAX_STEPS = .3, 10., 8., 2., 128


def make_env(scenarios=None, names=None):
    """与 test_fast_heightfield 同构的小型 L0 环境（确定性、无噪声）。"""
    frame = WallFrame.from_normal([0, 0, 0], [-1, 0, 0])
    pose = look_at(np.array([-.8, 0., 0.]), np.zeros(3))
    intrinsics = np.array([[171.7, 0, 160], [0, 171.7, 120], [0, 0, 1]])
    scenarios = scenarios if scenarios is not None else {'empty': {'shots': []}}
    return FastHeightfieldEnv(np.zeros((144, 144)), frame, [pose], intrinsics,
                              (240, 320), pressure=30., standoff=.5, noise_scale=0.,
                              scenario_names=names, scenarios=scenarios)


def grid_shots(spacing, duration, radius=.18):
    """任务圆内的方形喷射网格（工况预喷用）。"""
    pts = np.arange(-radius, radius + 1e-9, spacing)
    return [((float(u), float(v)), duration) for u in pts for v in pts
            if np.hypot(u, v) <= radius]


# 构造 A 的工况预喷：0.06 m 网格 6 s 覆盖 + 两条 argmax 补喷，使
# fraction_lower 停在 0.9 之下、φ0 最大化（单步 2 s 即可翻盘达标）。
A_SCENARIO = grid_shots(.06, 6.) + [
    ((-.18173536658287048, -.08350003510713577), 6.),
    ((-.08350003510713577, -.18173536658287048), 6.)]


@pytest.fixture(scope='module')
def constructions():
    """极端回合：A 最省达标、B 攒势打穿、B0 空场直钻（最好打穿）。"""
    result = {}
    # --- 构造 A：1 步 / 2 s / 最低潜力增益（-8*φ0 且 φ0 最大）→ 达标
    env = make_env({'s': {'shots': A_SCENARIO}}, ['s'])
    env.reset(options={'scenario': 's', 'mesh_index': 0})
    result['phi0'] = float(env.last_progress_)
    action = env.rule_action()
    action = np.array([action[0], action[1], -1.], np.float32)  # 强制最短时长 2 s
    _, reward, terminated, _, info = env.step(action)
    result.update(ret_a=float(reward), a_verdict=info['verdict'], a_steps=env.steps_used_,
                  a_terminated=bool(terminated))

    # --- 构造 B：8 s 网格攒势（打穿前累积潜力最大）+ 同点钻穿
    env = make_env({'s': {'shots': []}}, ['s'])
    penalty = configure_e5_reward(env)
    result['penalty'] = penalty
    env.reset(options={'scenario': 's', 'mesh_index': 0})
    total, verdict = 0., None
    for (u, v), duration in grid_shots(.08, 8.):
        act = encode_spray(u, v, duration, env.diameter_/2)
        _, reward, terminated, _, info = env.step(act)
        total += reward
        assert not terminated, '攒势阶段不应终局'
    result['b_phi_before_cut'] = float(env.last_progress_)
    for _ in range(20):
        _, reward, terminated, _, info = env.step(np.array([0., 0., 1.], np.float32))
        total += reward
        if terminated:
            verdict = info['verdict']
            result['b_last_r'] = float(reward)
            break
    result.update(ret_b=float(total), b_verdict=verdict)

    # --- 构造 B0：空场直钻到打穿（打穿回报最高的现实构造）
    env = make_env({'s': {'shots': []}}, ['s'])
    configure_e5_reward(env)
    env.reset(options={'scenario': 's', 'mesh_index': 0})
    total, verdict = 0., None
    for _ in range(20):
        _, reward, terminated, _, info = env.step(np.array([0., 0., 1.], np.float32))
        total += reward
        if terminated:
            verdict = info['verdict']
            break
    result.update(ret_b0=float(total), b0_verdict=verdict)
    return result


# --------------------------------------------------------------- E5.0 奖励界
def test_potential_reward_constants_pinned():
    """势函数常量钉住：比例 8、γ=0.99，与 residual_policy 的界用同一组常量。"""
    assert residual_policy.GAMMA == .99
    assert residual_policy.POTENTIAL_SCALE == 8.
    assert potential_reward(0., 1.) == pytest.approx(8.*.99)
    assert potential_reward(1., 0.) == pytest.approx(-8.)
    assert potential_reward(.5, .5, terminal=True) == pytest.approx(-4.)


def test_reward_bounds_universal_ordering():
    """⛔ 公式界证明：任意打穿/误达回合回报 < 任意达标回合回报。

    达标下界 = min(0, terminal - 8(1+(1-γ)(T-1)) - c·d_max·T) = -315.36；
    打穿上界 = 8γ - c·d_min - P = -333.36（P 取安全失败惩罚 340.68）。
    两者严格分离，裕量恰为一个势函数跨度 + 一个终局奖励；误达上界同形，
    同一 P 一并覆盖。
    """
    penalty = safe_failure_penalty(COST, DUR_MAX, MAX_STEPS, TERMINAL)
    assert penalty == pytest.approx(340.68)
    lower = worst_achieved_lower_bound(COST, DUR_MAX, MAX_STEPS, TERMINAL)
    upper = best_through_cut_upper_bound(COST, DUR_MIN, penalty, residual_policy.GAMMA,
                                         residual_policy.POTENTIAL_SCALE)
    assert lower == pytest.approx(-315.36)
    assert upper < lower
    assert lower - upper == pytest.approx(residual_policy.POTENTIAL_SCALE + TERMINAL)


def test_legacy_penalty_breaks_ordering_guarantee(constructions):
    """旧失败惩罚 5 的打穿上界（2.32）高于构造的达标回报：公式允许打穿优于达标。"""
    lower = worst_achieved_lower_bound(COST, DUR_MAX, MAX_STEPS, TERMINAL)
    upper_legacy = best_through_cut_upper_bound(COST, DUR_MIN, 5., residual_policy.GAMMA,
                                                residual_policy.POTENTIAL_SCALE)
    assert upper_legacy == pytest.approx(2.32)
    assert upper_legacy > lower
    assert upper_legacy > constructions['ret_a']


def test_extremal_episodes_strict_ordering(constructions):
    """构造回合：最省达标 A 严格优于攒势打穿 B 与最好打穿 B0。"""
    # A：最小步数 1、最短时长 2 s、最低潜力增益 -8φ0（φ0 最大化）
    assert constructions['a_verdict'] == 'achieved'
    assert constructions['a_terminated'] and constructions['a_steps'] == 1
    assert constructions['phi0'] == pytest.approx(.9482, abs=1e-3)
    assert constructions['ret_a'] == pytest.approx(
        TERMINAL - COST*2. - 8.*constructions['phi0'], abs=1e-9)
    # B / B0：打穿；且回报严格低于 A
    assert constructions['b_verdict'] == 'through_cut'
    assert constructions['b0_verdict'] == 'through_cut'
    assert constructions['b_phi_before_cut'] > .7  # 打穿前确实累积了势函数
    assert constructions['ret_b'] < constructions['ret_a']
    assert constructions['ret_b0'] < constructions['ret_a']
    # 公式界包住构造：达标 ≥ 下界，打穿 ≤ 上界（安全惩罚下）
    penalty = safe_failure_penalty(COST, DUR_MAX, MAX_STEPS, TERMINAL)
    lower = worst_achieved_lower_bound(COST, DUR_MAX, MAX_STEPS, TERMINAL)
    upper = best_through_cut_upper_bound(COST, DUR_MIN, penalty, residual_policy.GAMMA,
                                         residual_policy.POTENTIAL_SCALE)
    assert constructions['ret_a'] >= lower
    assert max(constructions['ret_b'], constructions['ret_b0']) <= upper
    # L0 打穿步奖励 = -P - c·d（生产语义逐位）
    assert constructions['b_last_r'] == pytest.approx(-penalty - COST*DUR_MAX)


# --------------------------------------------------------------- 环境语义（L0）
def test_l0_reward_params_backward_compatible():
    """默认奖励常量 = 旧硬编码常量（逐位不变）；decode_action 与旧内联公式一致。"""
    env = make_env()
    assert (env.cost_spray_per_s_, env.terminal_reward_) == (COST, TERMINAL)
    assert (env.through_cut_penalty_, env.false_achieved_penalty_) == (5., 5.)
    assert env.duration_range_ == (DUR_MIN, DUR_MAX)
    assert decode_spray(env, np.array([.5, -.5, 0.])) == pytest.approx((.1, -.1, 5.))
    u, v, duration = decode_spray(env, np.array([1., 1., 1.]))
    assert pytest.approx(np.hypot(u, v)) == env.diameter_/2  # 径向截断
    assert duration == DUR_MAX


def test_configure_e5_reward():
    """configure_e5_reward 写入环境并返回实际惩罚（L0 与 rl_env 同名属性）。"""
    env = make_env()
    penalty = configure_e5_reward(env)
    assert penalty == pytest.approx(340.68)
    assert env.through_cut_penalty_ == env.false_achieved_penalty_ == pytest.approx(penalty)
    assert configure_e5_reward(env, 7.) == 7.
    assert env.through_cut_penalty_ == 7.


# --------------------------------------------------------------- E5.3 护盾
def test_shield_rollback_and_production_equivalence():
    """护盾：预测贯穿则不喷射（状态回滚）且奖励/判决与生产 through_cut 逐位一致。"""
    drill = np.array([0., 0., 1.], np.float32)
    envs = []
    for _ in range(2):
        env = make_env()
        configure_e5_reward(env)
        env.reset()
        for _ in range(5):  # 钻到下一步即贯穿的深度
            _, _, terminated, _, _ = env.step(drill)
            assert not terminated
        envs.append(env)
    shielded, raw = envs
    before = shielded.heights_.copy()
    # 生产路径：同一步真实贯穿
    _, raw_reward, raw_terminated, _, raw_info = raw.step(drill)
    assert raw_info['verdict'] == 'through_cut' and raw_terminated
    # 护盾路径：预测贯穿 -> 不执行喷射
    wrapper = ResidualGymEnv(shielded, use_residual=False, shield=True)
    wrapper.last_base_action_ = drill  # 已钻 5 步的状态，绕过 reset
    _, reward, terminated, _, info = wrapper.step(drill)
    assert info['verdict'] == 'through_cut' and info['shield'] is True and terminated
    assert np.array_equal(shielded.heights_, before)  # 回滚：状态未被改动
    assert reward == pytest.approx(raw_reward)  # 同一奖励公式、同一惩罚
    # 阈值谓词与生产判定一致（>= 壁厚）
    shield = ThroughCutShield(shielded)
    assert shield.breach(drill)
    assert predict_heightfield_retreat(shielded, *decode_spray(shielded, drill)) >= shielded.wall_thickness_


def test_shield_pass_through_unchanged():
    """不触发护盾时与裸环境逐步逐位一致（奖励、状态、判决）。"""
    action = encode_spray(.05, 0., 4., .2)
    raw = make_env()
    wrapped_env = make_env()
    raw.reset()
    wrapper = ResidualGymEnv(wrapped_env, use_residual=False, shield=True)
    wrapper.reset()
    raw_out = raw.step(wrapper.last_base_action_)
    wrapped_out = wrapper.step(wrapper.last_base_action_)
    assert raw_out[1] == wrapped_out[1]  # 奖励逐位
    assert raw_out[2:4] == wrapped_out[2:4]
    assert wrapped_out[4]['shield'] is False
    assert np.array_equal(raw.heights_, wrapped_env.heights_)
    assert np.allclose(raw.last_progress_, wrapped_env.last_progress_)


# --------------------------------------------------------------- E5.3 残差
def test_residual_zero_and_disabled_equal_rule():
    """残差为零/关闭时逐位等于纯规则；与裸规则循环逐步一致。"""
    env = make_env()
    wrapper = ResidualGymEnv(env, use_residual=False, shield=False)
    assert np.array_equal(wrapper.policy_.combine(wrapper.policy_.env_.rule_action(), np.zeros(3)),
                          wrapper.policy_.env_.rule_action())
    raw = make_env()
    raw.reset()
    wrapper.reset()
    for _ in range(3):
        base = rule_action_for(env)
        assert np.array_equal(wrapper.last_base_action_, base)
        _, reward, terminated, _, info = wrapper.step(np.ones(3))  # 残差被忽略
        _, raw_reward, raw_terminated, _, raw_info = raw.step(raw.rule_action())
        assert reward == raw_reward and terminated == raw_terminated
        assert info['verdict'] == raw_info['verdict']
        assert np.array_equal(env.heights_, raw.heights_)
        if terminated:
            break


def test_residual_clipping_and_constraints():
    """残差按物理限幅（Δuv ≤ 5 cm、Δ时长 ≤ 2 s），并保持任务圆/时长区间约束。"""
    env = make_env()
    policy = ResidualPolicy(env, duv_limit=.05, dduration_limit=2.)
    base = encode_spray(.19, 0., 8., env.diameter_/2)
    combined = policy.combine(base, np.array([2., -3., 5.]))  # 全部超限 -> 截断
    u, v, duration = decode_spray(env, combined)
    assert np.hypot(u, v) == pytest.approx(env.diameter_/2)  # 径向截断到任务圆
    assert duration == DUR_MAX  # 8 + 2 截断到上限
    combined = policy.combine(encode_spray(0., 0., 5., env.diameter_/2),
                              np.array([-1., 0., -1.]))
    u, v, duration = decode_spray(env, combined)
    assert u == pytest.approx(-.05) and duration == pytest.approx(3.)
    assert np.array_equal(policy.combine(base, np.zeros(3)), base)  # 零残差逐位


# --------------------------------------------------------------- rl_env 奖励路径
def _stub_rl_env():
    """test_ddpg_extensions 同款桩世界：只驱动奖励路径，不触碰几何。"""
    from algorithms.planning.rl_env import HydrominingSurrogateEnv
    world = SimpleNamespace(spray_tcp=lambda *a: {'volume_removed_m3': .001},
                            truth_heights=lambda *a: np.zeros((2, 2)))
    task = {'region_center_world': [0, 0, 0], 'wall_normal_world': [0, 0, 1],
            'pressure_mpa': 30., 'standoff_m': .5, 'diameter': .4,
            'required_depth': .05, 'required_fraction': .9}
    env = HydrominingSurrogateEnv(world, {}, task, max_steps=2,
                                  scenarios={'empty': {'shots': []}})
    env.frame_ = WallFrame.from_normal([0, 0, 0], [0, 0, 1])
    env.pristine_ = np.zeros((2, 2))
    env.truth_extent_ = getattr(env, 'truth_extent_', 1.)
    env.truth_resolution_ = getattr(env, 'truth_resolution_', 1.)
    surface = SimpleNamespace(centers_=np.zeros((2, 2, 3)))
    change = {'delta': np.zeros((2, 2)), 'sigma': np.zeros((2, 2)),
              'valid': np.ones((2, 2), bool), 'significant': np.zeros((2, 2), bool)}
    env.last_progress_ = 0.
    env.last_evaluated_ = {'report': {'assessment': {
        'status': 'not_achieved', 'fraction_lower': 0., 'coverage': 1.}},
        'surface': surface, 'change': change}
    return env, surface, change


def _patch_truth(monkeypatch, status='not_achieved'):
    from algorithms.planning import rl_env as rl_module
    monkeypatch.setattr(rl_module, 'truth_change', lambda *a, **k: {
        'status': status, 'fraction_ge_threshold': 1. if status == 'achieved' else 0.,
        'removed_volume_m3': 0., 'valid_fraction': 1.})


def test_rl_env_through_cut_reward(monkeypatch):
    """rl_env 打穿路径：奖励 = -P - c·d，判决 through_cut，终止。"""
    env, surface, change = _stub_rl_env()
    _patch_truth(monkeypatch)
    monkeypatch.setattr(env, '_state_tensor', lambda e: np.zeros(2, np.float32))
    penalty = configure_e5_reward(env)
    env.world_.spray_tcp = lambda *a, **k: (_ for _ in ()).throw(ValueError('Through-cut detected'))
    action = np.array([0., 0., 1.])
    duration = decode_spray(env, action)[2]
    _, reward, terminated, truncated, info = env.step(action)
    assert info['verdict'] == 'through_cut'
    assert reward == pytest.approx(-penalty - env.cost_spray_per_s_*duration)
    assert terminated and not truncated


def test_rl_env_false_achieved_penalty(monkeypatch):
    """rl_env 误达路径：虚报达标重罚；真达标拿终局奖励（默认常量逐位不变）。"""
    env, surface, change = _stub_rl_env()
    _patch_truth(monkeypatch)
    monkeypatch.setattr(env, '_state_tensor', lambda e: np.zeros(2, np.float32))
    penalty = configure_e5_reward(env)
    after = {'status': 'achieved', 'fraction_lower': 1., 'coverage': 1.}
    env._do_evaluate = lambda **kw: {'report': {'assessment': after},
                                     'surface': surface, 'change': change}
    action = np.zeros(3)
    duration = decode_spray(env, action)[2]
    _, reward, terminated, _, info = env.step(action)
    assert info['verdict'] == 'achieved' and info['truth'] == 'not_achieved'
    # 势能增量为 0（change 全 0），只剩喷射成本与误达惩罚
    assert reward == pytest.approx(-env.cost_spray_per_s_*duration - penalty)
    assert terminated
    # 真达标：+terminal_reward（同构第二个环境）
    env, surface, change = _stub_rl_env()
    _patch_truth(monkeypatch, status='achieved')
    monkeypatch.setattr(env, '_state_tensor', lambda e: np.zeros(2, np.float32))
    env._do_evaluate = lambda **kw: {'report': {'assessment': after},
                                     'surface': surface, 'change': change}
    _, reward, terminated, _, info = env.step(action)
    assert info['truth'] == 'achieved'
    assert reward == pytest.approx(-env.cost_spray_per_s_*duration + env.terminal_reward_)


# --------------------------------------------------------------- 训练入口
def test_training_entry_parsing(tmp_path):
    """训练入口参数解析：默认值、算法选择、fidelity 报告解析与签名核对。"""
    sys.path.insert(0, str(ROOT / 'test_scripts'))
    import phase7_train_large as train
    import phase7_training_jobs as jobs

    parser = train.build_parser()
    args = parser.parse_args(['--algorithm', 'sac', '--assets', 'a', '--output', 'o'])
    assert args.timesteps == 50000 and args.num_envs == 2 and args.seed == 0
    assert args.reward == 'e5'
    assert args.fidelity_report == 'results/thesis/E2.6_speedup/fidelity/fidelity.json'
    with pytest.raises(SystemExit):  # 非法算法被 choices 拒绝
        parser.parse_args(['--algorithm', 'ppo', '--assets', 'a', '--output', 'o'])

    job_parser = jobs.build_parser()
    job_args = job_parser.parse_args([])
    assert job_args.algorithms == 'ddpg,td3,sac'
    assert job_args.seeds == 3 and job_args.num_envs == 2 and job_args.timesteps == 50000
    assert job_args.reward == 'e5'

    # fidelity 报告解析：签名匹配优先；两者都不匹配则报错。
    primary = tmp_path / 'primary.json'
    fallback = tmp_path / 'fallback.json'
    primary.write_text(json.dumps({'passed': True, 'scope': 'full case set',
                                   'signature': 'OLD'}))
    fallback.write_text(json.dumps({'passed': True, 'scope': 'full case set',
                                    'signature': 'NEW'}))
    assert train.resolve_fidelity_report(str(primary), str(fallback),
                                         signature='NEW') == str(fallback)
    assert train.resolve_fidelity_report(str(primary), str(fallback),
                                         signature='OLD') == str(primary)
    with pytest.raises(RuntimeError):
        train.resolve_fidelity_report(str(primary), str(fallback), signature='OTHER')
