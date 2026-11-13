#!/usr/bin/env python3
"""E5.5 Gazebo 抽查调度骨架：≥5 回合计划，不默认执行。

命令指向现有 test_scripts/phase7_real_loop.py（--model 加载训练检查点、
--task large、无 GUI、CUDA_VISIBLE_DEVICES=1,2 不用 0 号卡）。回合种子用
experiments.common.scenarios.episode_seed 派生，可复现。冒烟缩到 2 回合。
默认只产出 schedule.json / commands.txt / manifest.json；--execute 由协调者
在正式抽查时启用（本脚本冒烟不执行）。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.common.scenarios import episode_seed  # noqa: E402
import common  # noqa: E402

SCENARIOS = ['test_empty', 'test_offset', 'test_vertical_pair', 'test_triangle', 'center']
EPISODES_FORMAL, EPISODES_SMOKE = 5, 2


def build_schedule(params):
    """≥5 回合（冒烟 2）抽查计划，含可直接执行的命令行。"""
    episodes = EPISODES_SMOKE if params['smoke'] else EPISODES_FORMAL
    entries = []
    for index in range(episodes):
        scenario = SCENARIOS[index % len(SCENARIOS)]
        seed = episode_seed('test', f'e5_5.{scenario}.{index}', 0)
        output = f"{params['output']}/gazebo/{scenario}_{index}"
        command = [
            sys.executable, 'test_scripts/phase7_real_loop.py',
            '--scenario', scenario, '--task', 'large',
            '--output', output, '--max-steps', str(params['max_steps']),
        ]
        if params['checkpoint']:
            command += ['--model', str(params['checkpoint'])]
        entries.append({
            'scenario': scenario, 'episode_index': index,
            'seed': int(seed), 'command': command,
            'env': {'CUDA_VISIBLE_DEVICES': '1,2'},  # 0 号卡不用
            'output': output,
        })
    return episodes, entries


def main():
    parser = common.build_parser(__doc__)
    parser.add_argument('--execute', action='store_true',
                        help='按计划顺序执行（正式抽查；冒烟不执行）')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E5.5')
    episodes, entries = build_schedule(params)
    output = Path(params['output'])
    output.mkdir(parents=True, exist_ok=True)
    schedule = {
        'experiment': 'E5.5', 'episodes': episodes, 'entries': entries,
        'gui': False, 'task': 'large', 'model': params['checkpoint'],
        'gpu_policy': 'CUDA_VISIBLE_DEVICES=1,2（不用 0 号卡）',
        'note': '正式抽查由协调者启动；phase7_real_loop 为真实闭环回放',
    }
    common.write_json(output/'schedule.json', schedule)
    (output/'commands.txt').write_text('\n'.join(
        f"CUDA_VISIBLE_DEVICES=1,2 {' '.join(entry['command'])}"
        for entry in entries) + '\n')
    common.write_json(output/'manifest.json', common.make_manifest('E5.5', params))
    common.write_json(output/'summary.json', {
        'experiment': 'E5.5', 'episodes': episodes, 'executed': bool(args.execute),
        'schedule': f'{output}/schedule.json'})
    print(f"E5.5 计划: {episodes} 回合 -> {output}/schedule.json")
    if args.execute:
        for entry in entries:
            env = {**os.environ, **entry['env']}
            result = subprocess.run(entry['command'], env=env)
            print(f"{entry['scenario']}_{entry['episode_index']}: exit={result.returncode}")
    else:
        print('未执行（默认只出计划）；--execute 才按计划调用 phase7_real_loop.py')


if __name__ == '__main__':
    main()
