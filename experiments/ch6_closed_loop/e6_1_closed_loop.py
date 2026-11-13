"""E6.1 Gazebo 三组闭环对照（本文 NBV+残差 RL / 体积 IG+规则 / 固定视点+规则）。

每组 ≥5 回合，大任务、无 GUI。Gazebo 单回合约 20–70 min，按 GPU 1–3 并行
（0 号卡不用于计算）。长跑由协调者启动；默认只生成调度。

运行：
    python experiments/ch6_closed_loop/e6_1_closed_loop.py --smoke
    python experiments/ch6_closed_loop/e6_1_closed_loop.py --workers 3
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.common.scenarios import episode_seed  # noqa: E402

METHODS = {
    'ours': {'nbv': 'full', 'model': 'residual'},   # 残差 RL 由 --residual 指定
    'volume_rules': {'nbv': 'volume', 'model': None},
    'fixed_rules': {'nbv': 'fixed', 'model': None},
}
# 大任务（--task large）的工况名来自 fast_heightfield：只有 4 个测试工况，
# 每组 5 回合按循环使用（同一工况可在不同回合复用）。
SCENARIOS = ('tri_r5', 'ring_r6', 'dense', 'pair', 'single')
ROUNDS = 5


def command(method, index, output, residual=None):
    spec = METHODS[method]
    cmd = [sys.executable, 'test_scripts/phase7_real_loop.py',
           '--task', 'legacy', '--scenario', SCENARIOS[index % len(SCENARIOS)],
           '--nbv-mode', spec['nbv'], '--max-steps', '24',
           '--output', str(output)]
    model = residual if spec['model'] == 'residual' else None
    if model:
        cmd.extend(['--model', str(model)])
    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(ROOT / 'results/thesis/E6.1/run'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--residual', default=None,
                        help='残差 RL 检查点目录（ours 组使用）')
    parser.add_argument('--rounds', type=int, default=ROUNDS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    rounds = 1 if args.smoke else args.rounds
    output = Path('/tmp/e6_1_smoke' if args.smoke else args.output)
    output.mkdir(parents=True, exist_ok=True)
    schedule = []
    for method in METHODS:
        for index in range(rounds):
            run_dir = output / f'{method}_{index}'
            # EGL 供应商必须显式指定，否则 gz 服务器渲染失败、传感器无数据。
            env = dict(os.environ,
                       __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json',
                       ROS_DOMAIN_ID=str(20 + index % 3),
                       GZ_PARTITION=f'e61_{index}')
            schedule.append({'method': method, 'round': index,
                             'run_dir': str(run_dir),
                             'env': {'__EGL_VENDOR_LIBRARY_FILENAMES':
                                     env['__EGL_VENDOR_LIBRARY_FILENAMES'],
                                     'ROS_DOMAIN_ID': env['ROS_DOMAIN_ID'],
                                     'GZ_PARTITION': env['GZ_PARTITION']},
                             'command': ' '.join(command(method, index, run_dir,
                                                         args.residual))})
    (output / 'schedule.json').write_text(json.dumps({
        'experiment': 'E6.1', 'rounds_per_method': rounds, 'schedule': schedule,
        'executed': bool(args.execute)}, indent=2, ensure_ascii=False))
    if not args.execute:
        print(f'调度已生成（{len(schedule)} 回合）→ {output}')
        return
    failures = []

    def run(item):
        env = dict(os.environ, **item['env'])
        code = subprocess.call(item['command'], shell=True, env=env,
                               cwd=str(ROOT))
        if code != 0:
            failures.append(item['run_dir'])
        return code

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(run, schedule))
    (output / 'run_summary.json').write_text(json.dumps({
        'runs': len(schedule), 'failures': failures}, indent=2))
    print(f'完成 {len(schedule)-len(failures)}/{len(schedule)}，失败 {failures}')


if __name__ == '__main__':
    main()
