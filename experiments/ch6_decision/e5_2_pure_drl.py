#!/usr/bin/env python3
"""E5.2 纯 DRL vs 规则基线：非均质煤体（强度场未知）对比评估。

同一 L0 环境、同一组强度场种子下，规则策略（RulePolicy）与纯 DRL 检查点
各自跑完整回合，回报/步数/判决如实记录，不预设好坏。非均质来自
strength_field.StrengthField（对数正态起伏 + 硬块夹矸），评估时对策略不可见。
无 --checkpoint 时只跑规则基线并在 summary 中标注跳过原因。
冒烟：≤2 回合、≤100 步、单进程；结果三件套写 results/thesis/E5.2/<run>/。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src/hydromining_sim/scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from algorithms.planning.residual_policy import configure_e5_reward  # noqa: E402
from algorithms.strength_field import StrengthField  # noqa: E402
from experiments.common.records import RunWriter  # noqa: E402
import common  # noqa: E402

# 强度场种子（正式 4 个、冒烟 1 个）；硬块夹矸：10×10 cm、破煤速率乘子 0.4。
FIELD_SEEDS = (101, 102, 103, 104)
INCLUSIONS = [(0., 0., .05, .05, .4)]


def make_env(params, seed):
    """L0 环境：优先用 --assets 网格墙面，缺资产时退化为平壁（结果均如实记录）。"""
    assets = Path(params['assets'])
    if assets.is_dir() and any(assets.glob('coal_*.obj')):
        from experiments.common.large_env import make_fast_env
        env = make_fast_env(str(assets), seed, 'test')
        source = 'assets'
    else:
        from e5_0_reward_smoke import make_env as make_flat_env
        env = make_flat_env(max_steps=params['max_steps'])
        source = 'flat_wall'
    return env, source


def load_model(checkpoint):
    """按 metadata.json 的算法名加载 SB3 检查点。"""
    import json
    import stable_baselines3
    root = Path(checkpoint)
    if root.is_dir() and (root/'latest'/'checkpoint.zip').exists():
        root = root/'latest'/'checkpoint.zip'   # 训练产物目录：取最新快照
    metadata_path = (Path(checkpoint)/'metadata.json') if Path(checkpoint).is_dir() \
        else Path(checkpoint).parent/'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    algorithm = metadata['algorithm']
    cls = {'ddpg': stable_baselines3.DDPG, 'ddpg_demo': stable_baselines3.DDPG,
           'td3': stable_baselines3.TD3, 'sac': stable_baselines3.SAC}[algorithm]
    return cls.load(str(root)), algorithm


def run_episode(env, act, max_steps):
    """完整回合；返回回报/步数/判决/真值（不美化）。"""
    obs, _ = env.reset()
    total, steps, verdict = 0., 0, None
    while verdict is None and steps < max_steps:
        obs, reward, terminated, truncated, info = env.step(act(env, obs))
        total += float(reward)
        steps += 1
        if terminated or truncated:
            verdict = info['verdict']
    truth = env.last_assessment_['status']
    return {'return': float(total), 'steps': steps, 'verdict': verdict or 'truncated',
            'truth': truth,
            'success': verdict == 'achieved',
            'false_achieved': verdict == 'achieved' and truth != 'achieved'}


def main():
    args = common.build_parser(__doc__).parse_args()
    params = common.resolve_params(args, 'E5.2')
    model, algorithm = (load_model(params['checkpoint'])
                        if params['checkpoint'] else (None, None))
    field_seeds = FIELD_SEEDS[:1] if params['smoke'] else FIELD_SEEDS
    rows = []
    source = None
    for field_seed in field_seeds:
        for policy in ('rule', 'drl'):
            if policy == 'drl' and model is None:
                continue
            env, source = make_env(params, params['seed'])
            configure_e5_reward(env)
            env.strength_field_ = StrengthField(
                seed=field_seed, correlation_length=.15, sigma=.3,
                inclusions=INCLUSIONS)
            act = ((lambda e, obs: e.rule_action()) if policy == 'rule'
                   else (lambda e, obs: model.predict(obs, deterministic=True)[0]))
            record = run_episode(env, act, params['max_steps'])
            record.update(episode=len(rows), policy=policy, field_seed=field_seed)
            rows.append(record)
            env.close()
    by_policy = {policy: [r for r in rows if r['policy'] == policy]
                 for policy in ('rule', 'drl')}
    success = {policy: (sum(r['success'] for r in group)/len(group) if group else None)
               for policy, group in by_policy.items()}
    with RunWriter(params['output'], 'E5.2', {
            **params, 'algorithm': algorithm, 'field_seeds': list(field_seeds),
            'inclusions': INCLUSIONS, 'env_source': source}) as writer:
        for record in rows:
            writer.write_episode(record)
        writer.finish(['return', 'steps'], extra={
            'success_rate': success,
            'false_achieved': {p: sum(r['false_achieved'] for r in g)
                               for p, g in by_policy.items()},
            'drl_skipped': None if model is not None else 'no --checkpoint given',
            'note': '非均质强度场对策略不可见；好坏如实记录'})
    print(f"E5.2 完成: {len(rows)} 回合 -> {params['output']}/summary.json")
    for policy, rate in success.items():
        print(f"  {policy}: success_rate={rate}")


if __name__ == '__main__':
    main()
