#!/usr/bin/env python3
"""E5.3 残差策略评估：规则 / 随机残差 / 学习残差，三种强度场条件。

同质条件下规则基线已经 100%（E5.1-v2 实测），残差学习没有提升空间；真正
要验证的是**非均质**（对数正态强度场 + 硬块夹矸）下规则退化时残差能否补回。
对策略不可见强度场——它只出现在环境内部。

用法：
    python experiments/ch6_decision/e5_3_residual_eval.py \
        --checkpoint results/phase7_training_v2/residual/seed_0 \
        --output results/thesis/E5.3/residual_eval/test --episodes 4

策略列：
    rule    当前规则动作（残差恒为零）
    random  规则 + 随机残差（同一限幅）
    drl     规则 + 网络残差
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src/hydromining_sim/scripts'))
sys.path.insert(0, str(ROOT))
from algorithms.planning.residual_policy import ResidualGymEnv  # noqa: E402
from algorithms.strength_field import StrengthField  # noqa: E402
from experiments.common.large_env import make_fast_env  # noqa: E402

TASK = ROOT/'src/hydromining_robot/config/phase7_large_task.yaml'
ASSETS = ROOT/'results/phase7_training/assets'
# 非均质条件：相关长度 15 cm、对数正态 σ=0.3、中央硬块（乘子 0.4）。
# 硬块半径随任务直径缩放：0.4 m 任务下即 (0,0,.05,.05,.4)，与 E5.1-v2 一致；
# 宽任务（0.8 m）另补一块偏心硬区。
FIELDS = {'homogeneous': None, 'heterogeneous': 101}


def inclusions_for(diameter):
    """按任务直径缩放的夹杂物表（训练脚本 _apply_strength 的同一口径）。"""
    radius = float(diameter)*.125
    table = [(0., 0., radius, radius, .4)]
    if float(diameter) > .5:
        table.append((-float(diameter)*.30, float(diameter)*.30,
                      float(diameter)*.15, float(diameter)*.15, .3))
    return table


def load_policy(checkpoint):
    """按 metadata 加载 SB3 模型；返回 (model, metadata)。"""
    import stable_baselines3 as sb3
    root = Path(checkpoint)
    metadata = json.loads((root/'metadata.json').read_text())
    cls = {'ddpg': sb3.DDPG, 'ddpg_demo': sb3.DDPG, 'td3': sb3.TD3, 'sac': sb3.SAC}[metadata['algorithm']]
    return cls.load(str(root/'checkpoint'), device='cpu'), metadata


def make_env(strength_seed, seed, task_name='large', obs_grid=25):
    """L0 环境 + 可选强度场 + 训练同款观测降维（参数与训练一致）。"""
    from experiments.common.env_wrappers import DownsampleObs
    env = make_fast_env(str(ASSETS), seed, 'test', task_name=task_name)
    if strength_seed is not None:
        env.strength_field_ = StrengthField(
            seed=strength_seed, correlation_length=.15, sigma=.3,
            inclusions=inclusions_for(getattr(env, 'diameter_', .4)))
    if obs_grid and obs_grid < 25:
        env = DownsampleObs(env, obs_grid)
    return env


def run_episode(env, act, max_steps, options):
    """完整回合；判决与真值都按环境口径记录，不做美化。"""
    obs, info = env.reset(options=options)
    total, steps, verdict = 0., 0, None
    while verdict is None and steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(act(obs))
        total += float(reward)
        steps += 1
        if terminated or truncated:
            verdict = info.get('verdict')
    return {'return': total, 'steps': steps, 'verdict': verdict or 'truncated',
            'truth': info.get('truth'), 'truth_fraction': info.get('truth_fraction'),
            'success': bool(verdict == 'achieved' and info.get('truth') == 'achieved')}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--max-steps', type=int, default=128)
    parser.add_argument('--policies', default='rule,random,drl')
    parser.add_argument('--duration-ratio', type=float, default=.7,
                        help='"tuned" 对照策略的规则时长倍率')
    parser.add_argument('--task-name', choices=('large', 'fine', 'wide'), default='large')
    parser.add_argument('--fields', default='homogeneous,heterogeneous',
                        help='只跑指定强度场条件（逗号分隔），便于分进程并行')
    parser.add_argument('--obs-grid', type=int, default=25,
                        help='与训练一致的观测边长；25 表示不降维')
    args = parser.parse_args()

    model, metadata = load_policy(args.checkpoint)
    obs_grid = metadata.get('obs_grid', args.obs_grid) or 25
    policies = [p.strip() for p in args.policies.split(',') if p.strip()]
    rng = np.random.default_rng(args.seed)
    rows = []
    selected = [name.strip() for name in args.fields.split(',') if name.strip()]
    fields = {k: v for k, v in FIELDS.items() if k in selected}
    for field_name, field_seed in fields.items():
        for episode in range(args.episodes):
            scenario = ('test_empty', 'test_offset', 'test_vertical_pair', 'test_triangle')[episode % 4]
            mesh_index = episode % 3
            options = {'scenario': scenario, 'mesh_index': mesh_index}
            for policy in policies:
                # 非均质条件每个回合换一张未见过的强度图（field_seed+episode），
                # 考的是策略对新地层的适应，不是对训练场的记忆。
                field = None if field_seed is None else field_seed+episode
                base = make_env(field, args.seed+episode,
                                task_name=args.task_name, obs_grid=obs_grid)
                env = ResidualGymEnv(base, duv_limit=metadata.get('duv_limit', .05),
                                     dduration_limit=metadata.get('dduration_limit', 2.),
                                     use_residual=True,
                                     shield=not metadata.get('no_shield', False),
                                     residual_penalty=0.)
                if policy == 'rule':
                    act = lambda obs: np.zeros(3, np.float32)
                elif policy == 'random':
                    act = lambda obs: rng.uniform(-1., 1., 3).astype(np.float32)
                elif policy == 'tuned':
                    # 人工调校对照：把规则时长按固定倍率缩短（只用残差的时长维）。
                    # 用途是证明"缩短时长能避免贯穿"不是学习独有，属诚实对照。
                    def act(_obs, env=env, ratio=args.duration_ratio):
                        base = env.last_base_action_
                        duration = 5. + 3.*float(base[2])
                        delta = (ratio-1.)*duration
                        return np.array([0., 0., np.clip(delta/env.policy_.dduration_limit_, -1., 1.)],
                                        np.float32)
                else:
                    act = lambda obs: model.predict(obs, deterministic=True)[0]
                record = run_episode(env, act, args.max_steps, options)
                record.update(field=field_name, episode=episode, policy=policy,
                              scenario=scenario, mesh_index=mesh_index)
                rows.append(record)
                env.close()

    summary = {}
    for field_name in fields:
        summary[field_name] = {
            policy: (lambda group: {
                'episodes': len(group),
                'success_rate': sum(r['success'] for r in group)/len(group) if group else None,
                'mean_steps': float(np.mean([r['steps'] for r in group])) if group else None,
                'mean_return': float(np.mean([r['return'] for r in group])) if group else None,
                'verdicts': {v: sum(r['verdict'] == v for r in group)
                             for v in sorted({r['verdict'] for r in group})},
            })([r for r in rows if r['field'] == field_name and r['policy'] == policy])
            for policy in policies}

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'rows.json').write_text(json.dumps(rows, indent=2))
    (output/'summary.json').write_text(json.dumps({
        'checkpoint': str(args.checkpoint), 'algorithm': metadata.get('algorithm'),
        'residual': bool(metadata.get('residual')), 'episodes': args.episodes,
        'fields': fields, 'summary': summary}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
