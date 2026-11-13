#!/usr/bin/env python3
"""User-run SB3 learners for the local task; smoke runs are strictly bounded."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
import yaml
from stable_baselines3 import DDPG, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.common.large_env import TASK, TASKS, fidelity_signature, make_fast_env
from experiments.common.checkpoint import CheckpointCallback
from algorithms.planning.ddpg_optimized import DemonstrationDDPG, DemonstrationReplayBuffer
from algorithms.planning.residual_policy import configure_e5_reward, configure_e5_training

ALGORITHMS = {'ddpg': DDPG, 'ddpg_demo': DemonstrationDDPG, 'td3': TD3, 'sac': SAC}
# E5.1：默认保真度报告指向当前实际签名所在目录；签名因算法库增量改动而
# 变化时回退到 E5.0 重跑的报告（见 resolve_fidelity_report）。
DEFAULT_FIDELITY_REPORT = 'results/thesis/E2.6_speedup/fidelity/fidelity.json'
FALLBACK_FIDELITY_REPORT = 'results/thesis/E5.0/fidelity/fidelity.json'


def resolve_fidelity_report(primary=None, fallback=None, signature=None, task_name='large'):
    """按签名核对挑一个可用的保真度报告路径。

    优先用 primary（默认 E2.6_speedup），其签名与当前代码不匹配时回退
    fallback（默认 E5.0 重跑结果）；两者都对不上则明确报错，不静默放行。
    task_name='fine' 时签名按细射流任务算，报告路径也改用细射流专属目录。
    """
    if task_name == 'fine':
        primary = 'results/thesis/E5.0_fine/fidelity/fidelity.json'
        fallback = primary
    elif task_name == 'wide':
        primary = 'results/thesis/E5.0_wide/fidelity/fidelity.json'
        fallback = primary
    primary = DEFAULT_FIDELITY_REPORT if primary is None else primary
    fallback = FALLBACK_FIDELITY_REPORT if fallback is None else fallback
    if signature is None:
        from experiments.common.large_env import TASKS
        signature = fidelity_signature(TASKS[task_name])
    for path in (primary, fallback):
        if Path(path).exists():
            report = json.loads(Path(path).read_text())
            if report.get('signature') == signature:
                return path
    raise RuntimeError(
        f'no fidelity report matches the current signature {signature[:12]}…; '
        f'run test_scripts/phase7_fidelity_benchmark.py --task-name {task_name} '
        f'to {fallback} first')


def build_parser():
    """命令行入口（与 phase7_training_jobs 的调度共用参数语义）。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--algorithm', choices=ALGORITHMS, default='ddpg_demo')
    parser.add_argument('--assets', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fidelity-report', default=DEFAULT_FIDELITY_REPORT)
    parser.add_argument('--timesteps', type=int, default=50000)
    parser.add_argument('--num-envs', type=int, default=2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--demo-path')
    parser.add_argument('--collect-demo', action='store_true')
    parser.add_argument('--demo-episodes', type=int, default=24)
    parser.add_argument('--demo-max-steps', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--bc-updates', type=int, default=1000)
    parser.add_argument('--demo-fraction', type=float, default=.25,
                        help='回放批中规则示范的比例（E5.1-v2：稀疏奖励下提高成功率的关键）')
    parser.add_argument('--noise-scale', type=float, default=0.)
    parser.add_argument('--schedule-steps', type=int, default=50000)
    # E5.0/E5.3：e5 = 安全失败惩罚（公式界保证打穿 < 达标），legacy = 旧常量 5。
    parser.add_argument('--reward', choices=('e5', 'legacy', 'e5-v2'), default='e5')
    # E5.1-v2：奖励尺度与训练超参（省略时保持 E5.0 旧行为）。
    parser.add_argument('--cost-per-s', type=float, default=None)
    parser.add_argument('--terminal-reward', type=float, default=None)
    parser.add_argument('--failure-penalty', type=float, default=None)
    parser.add_argument('--learning-starts', type=int, default=None)
    parser.add_argument('--buffer-size', type=int, default=None)
    parser.add_argument('--actor-lr', type=float, default=None)
    parser.add_argument('--action-noise', type=float, default=.2)
    parser.add_argument('--net-arch', default='256,256')
    parser.add_argument('--batch-size', type=int, default=None)
    # E5.3：残差 RL（规则动作 + 有界残差 + 防贯穿护盾）。
    parser.add_argument('--residual', action='store_true',
                        help='在规则动作上学习有界残差（观测多 3 维规则动作特征）')
    parser.add_argument('--duv-limit', type=float, default=.05)
    parser.add_argument('--dduration-limit', type=float, default=2.)
    parser.add_argument('--no-shield', action='store_true',
                        help='关闭执行前的防贯穿护盾')
    parser.add_argument('--residual-penalty', type=float, default=0.,
                        help='残差幅度的 L2 惩罚系数；>0 时把策略锚在规则附近')
    parser.add_argument('--strength-seed', type=int, default=None,
                        help='训练环境叠加非均质强度场（E5.3 核心条件）；'
                             '省略时与既定训练口径一致（均质）')
    parser.add_argument('--strength-sigma', type=float, default=.3)
    parser.add_argument('--safety-obs', action='store_true',
                        help='观测追加「最深处/壁厚」标量（3757 维），让策略知道何时会贯穿')
    parser.add_argument('--task-name', choices=('large', 'fine', 'wide'), default='large',
                        help='large = 40cm/靶距0.5m（旧口径）；fine = 靶距0.20m 细射流')
    parser.add_argument('--obs-grid', type=int, default=25,
                        help='观测图层边长；25 = 原始 v3，13 等更小值会把输入'
                             '从 3756 维降到 1k 量级（只改分辨率，不改语义）')
    parser.add_argument('--fixed-duration', type=float, default=None,
                        help='固定喷射时长（秒），动作退化为二维选点；'
                             '用于分离"选点"与"时长"两个子问题')
    parser.add_argument('--deficit-hint', action='store_true',
                        help='在观测末尾追加缺口最大点坐标（2 维人工特征），'
                             '让网络不必从图层里学 argmax')
    return parser


def _wrap_observation(env, args):
    """按 --obs-grid / --deficit-hint 处理观测（都不指定时原样返回）。"""
    from experiments.common.env_wrappers import DeficitHint, DownsampleObs
    grid = getattr(args, 'obs_grid', 25) if args is not None else 25
    if grid and grid < 25:
        env = DownsampleObs(env, grid)
        grid = grid
    else:
        grid = 25
    if getattr(args, 'deficit_hint', False) if args is not None else False:
        env = DeficitHint(env, grid=grid)
    return env


def _apply_strength(env, args, offset=0):
    """按 --strength-seed 给环境叠加空间强度场（省略时原样返回）。

    夹杂物尺寸随任务直径缩放：默认 0.4 m 任务下与既定配置逐位一致
    （(0,0,.05,.05,.4)）；宽任务（0.8 m）再补一块偏心硬区，让"该往哪喷"
    真正受强度分布影响。

    offset 是并行环境序号：实际种子取 strength_seed+offset，使各并行环境
    看到不同的非均质地层，避免策略把某一张强度图背下来。
    """
    seed = getattr(args, 'strength_seed', None) if args is not None else None
    if seed is None:
        return env
    from algorithms.strength_field import StrengthField
    diameter = float(getattr(env, 'diameter_', .4))
    radius = diameter*.125
    inclusions = [(0., 0., radius, radius, .4)]
    if diameter > .5:
        # 偏心硬区也按直径缩放：0.8 m 任务下即 (-.24,.24,.12,.12,.3)。
        inclusions.append((-diameter*.30, diameter*.30, diameter*.15, diameter*.15, .3))
    env.strength_field_ = StrengthField(
        seed=int(seed)+int(offset), correlation_length=.15,
        sigma=getattr(args, 'strength_sigma', .3), inclusions=inclusions)
    return env


def _wrap_duration(env, args):
    """按 --fixed-duration 把动作压成二维（未指定时原样返回）。"""
    duration = getattr(args, 'fixed_duration', None) if args is not None else None
    if duration is None:
        return env
    from experiments.common.env_wrappers import FixedDuration
    return FixedDuration(env, duration)


def _wrap_residual(env, args):
    """按命令行参数把基础环境包成残差 Gym 包装（未启用时原样返回）。"""
    if not getattr(args, 'residual', False):
        return env
    from algorithms.planning.residual_policy import ResidualGymEnv
    return ResidualGymEnv(env, duv_limit=args.duv_limit,
                          dduration_limit=args.dduration_limit,
                          use_residual=True, shield=not args.no_shield,
                          residual_penalty=args.residual_penalty)


def _make_factory(assets, seed, split, noise_scale, reward, args=None, index=0):
    """环境工厂；reward 写入安全失败惩罚（进程内生效，Subproc 同样适用）。

    reward='e5-v2' 先按 E5.1-v2 重标定成本与终局奖励，再算惩罚；'e5' 保持
    E5.0 的原尺度，'legacy' 完全不改。
    """
    def factory():
        env = make_fast_env(assets, seed, split, noise_scale,
                            task_name=getattr(args, 'task_name', 'large'),
                            include_safety_obs=getattr(args, 'safety_obs', False))
        if reward == 'e5-v2':
            configure_e5_training(
                env,
                cost_per_s=getattr(args, 'cost_per_s', None),
                terminal_reward=getattr(args, 'terminal_reward', None),
                penalty=getattr(args, 'failure_penalty', None))
        elif reward == 'e5':
            configure_e5_reward(env, penalty=getattr(args, 'failure_penalty', None))
        env = _apply_strength(env, args, index)
        return _wrap_residual(_wrap_duration(_wrap_observation(env, args), args), args) \
            if args is not None else env
    return factory


def collect_demonstrations(path, assets, episodes, seed, max_steps=None, reward='e5',
                           args=None):
    """规则示范只使用训练划分的墙面与工况；奖励按当前训练口径记录。

    示范的 (obs, next_obs, action, reward, done) 会被回放缓冲直接采样，所以
    reward 必须与在线训练同一尺度（e5-v2 时先重标定再记录）。
    """
    env = make_fast_env(assets, seed, 'train',
                        task_name=getattr(args, 'task_name', 'large'),
                        include_safety_obs=getattr(args, 'safety_obs', False))
    if reward == 'e5-v2':
        configure_e5_training(env, cost_per_s=getattr(args, 'cost_per_s', None),
                              terminal_reward=getattr(args, 'terminal_reward', None),
                              penalty=getattr(args, 'failure_penalty', None))
    elif reward == 'e5':
        configure_e5_reward(env, penalty=getattr(args, 'failure_penalty', None))
    arrays = {k: [] for k in ('observations', 'next_observations', 'actions', 'rewards', 'dones')}
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed+episode)
            while True:
                action = env.rule_action()
                new, reward, terminated, truncated, _ = env.step(action)
                for key, value in zip(arrays, (obs, new, action, reward, float(terminated))):
                    arrays[key].append(value)
                obs = new
                if terminated or truncated or (max_steps and len(arrays['actions']) >= max_steps):
                    break
            if max_steps and len(arrays['actions']) >= max_steps:
                break
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})
        path.with_suffix('.json').write_text(json.dumps({'split': 'train', 'seed': seed,
            'episodes_requested': episodes, 'samples': len(arrays['actions']),
            'observation_version': 'v3'}, indent=2))
    finally:
        env.close()


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.residual and args.fixed_duration is not None:
        parser.error('--residual 与 --fixed-duration 互斥：残差需要三维基准动作')
    if args.collect_demo:
        collect_demonstrations(args.output, args.assets, args.demo_episodes, args.seed,
                               args.demo_max_steps, reward=args.reward, args=args)
        return
    if args.smoke:
        if args.timesteps > 100 or args.bc_updates > 100:
            parser.error('smoke requires timesteps and BC updates <=100')
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s smoke limit')))
        signal.alarm(120)
    else:
        # 签名核对：默认报告签名不匹配时自动回退 E5.0 重跑报告；
        # 两者都对不上则报错，不静默放行（见 resolve_fidelity_report）。
        args.fidelity_report = resolve_fidelity_report(
            args.fidelity_report, task_name=getattr(args, 'task_name', 'large'))
        report = json.loads(Path(args.fidelity_report).read_text())
        if not report['passed'] or report.get('scope') != 'full case set':
            raise RuntimeError('L0 fidelity gate has not passed; run the full fidelity benchmark first')
    if args.algorithm == 'ddpg_demo' and not args.demo_path:
        parser.error('ddpg_demo requires training demonstrations')
    torch.set_num_threads(1)
    if args.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.6, torch.device(args.device))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.update(task='large', fidelity='L0', observation_version='v3',
                  task_name=getattr(args, 'task_name', 'large'),
                  physical_gpu_mask=os.environ.get('CUDA_VISIBLE_DEVICES', 'unset'),
                  target_timesteps=args.timesteps, timesteps=args.timesteps if args.smoke else args.schedule_steps,
                  retain_steps=[15000])
    # 任务参数按 --task-name 记录：模型加载时（learned_spray_policy）用它核对
    # 当前仿真的任务口径，写错会让宽/细射流模型在 GUI 里被判为不匹配。
    task_path = TASKS[getattr(args, 'task_name', 'large')]
    task = yaml.safe_load(task_path.read_text())
    config['task_parameters'] = {key: task[key] for key in
        ('diameter', 'required_depth', 'required_fraction', 'pressure_mpa', 'standoff_m', 'max_steps')}
    sources = sorted(Path('src/hydromining_sim/scripts/algorithms').rglob('*.py')) + [task_path]
    config['source_sha256'] = hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()
    if args.demo_path:
        config['demo_sha256'] = hashlib.sha256(Path(args.demo_path).read_bytes()).hexdigest()
        if json.loads(Path(args.demo_path).with_suffix('.json').read_text())['split'] != 'train':
            raise ValueError('demonstrations must use the training split')
    # E5.1：每作业独立 manifest（配置、代码哈希、开始时间）。
    (output/'manifest.json').write_text(json.dumps({
        'config': config, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')},
        indent=2, default=str))
    env = None
    try:
        factories = [_make_factory(args.assets, args.seed+i, 'train', args.noise_scale, args.reward, args, i)
                     for i in range(args.num_envs)]
        env = SubprocVecEnv(factories, start_method='spawn') if args.num_envs > 1 else factories[0]()
        cls = ALGORITHMS[args.algorithm]
        if args.resume:
            old = json.loads((output/'metadata.json').read_text())
            for key in ('algorithm', 'observation_version', 'num_envs', 'seed', 'source_sha256', 'smoke', 'demo_sha256', 'reward'):
                if old.get(key) != config.get(key):
                    raise ValueError(f'resume {key} mismatch')
            config['prior_wall_s'] = old['wall_s']
            model = cls.load(str(output/'checkpoint'), env=env, device=args.device)
            model.load_replay_buffer(str(output/'replay.pkl'))
            rng = torch.load(output/'rng.pt', weights_only=False)
            np.random.set_state(rng['numpy'])
            torch.set_rng_state(rng['torch'])
            if rng['cuda'] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng['cuda'])
        else:
            arch = [int(x) for x in args.net_arch.split(',') if x.strip()]
            kwargs = dict(seed=args.seed, device=args.device,
                          buffer_size=128 if args.smoke else (args.buffer_size or 50000),
                          learning_starts=2 if args.smoke else (args.learning_starts if args.learning_starts is not None else 500),
                          batch_size=args.batch_size or (16 if args.smoke else 256),
                          tau=.005, gamma=.99, train_freq=(1, 'step'), gradient_steps=-1,
                          policy_kwargs={'net_arch': arch}, verbose=1)
            if args.actor_lr is not None:
                kwargs['learning_rate'] = args.actor_lr
            if args.algorithm in ('ddpg', 'ddpg_demo', 'td3'):
                kwargs['action_noise'] = NormalActionNoise(np.zeros(3), args.action_noise*np.ones(3))
            if args.algorithm == 'ddpg_demo':
                kwargs.update(actor_lr=1e-4, critic_lr=1e-3, bc_weight=.1, q_filter=True,
                              replay_buffer_class=DemonstrationReplayBuffer,
                              replay_buffer_kwargs={'demo_path': args.demo_path,
                                                    'demo_fraction': args.demo_fraction})
            model = cls('MlpPolicy', env, **kwargs)
            if args.algorithm == 'ddpg_demo':
                model.pretrain_actor(args.bc_updates, 16 if args.smoke else 256)
        callback = CheckpointCallback(output, config)
        remaining = max(args.timesteps-model.num_timesteps, 0)
        if remaining:
            model.learn(remaining, callback=callback, reset_num_timesteps=not args.resume)
        callback.model = model
        callback.save()
        (output/'result.json').write_text(json.dumps({'timesteps': model.num_timesteps,
            'updates': model._n_updates, 'algorithm': args.algorithm, 'smoke': args.smoke,
            'performance_evaluated': False}, indent=2))
    finally:
        if env is not None:
            env.close()
        if args.smoke:
            signal.alarm(0)


if __name__ == '__main__':
    main()
