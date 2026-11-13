#!/usr/bin/env python3
"""E4.8 Gazebo 抽查调度骨架：生成复核计划，不默认执行。

每方法 ≥5 回合；命令指向现有 test_scripts/phase7_real_loop.py（--task large、
无 GUI、不用 0 号卡：CUDA_VISIBLE_DEVICES 取 1,2）。回合种子用
experiments.common.scenarios.episode_seed 派生，可复现。
默认只产出 schedule.json / commands.txt / manifest.json；--execute 时按计划
顺序调用（正式抽查由协调者启动，本脚本冒烟不执行）。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from experiments.common.scenarios import episode_seed  # noqa: E402

METHODS = ['fixed', 'volume_ig', 'full']
EPISODES_PER_METHOD = 5
# 复核场景沿用 phase7_real_loop 的测试场景名（SCENARIOS 的合法选项）。
REVIEW_SCENARIOS = ['test_empty', 'test_offset', 'test_vertical_pair',
                    'test_triangle', 'center']


def build_schedule(params):
    """方法 × ≥5 回合的抽查计划（含可直接执行的命令行）。"""
    entries = []
    for method in METHODS:
        for index in range(EPISODES_PER_METHOD):
            scenario = REVIEW_SCENARIOS[index % len(REVIEW_SCENARIOS)]
            seed = episode_seed(params['split'], f'e4_8.{method}.{scenario}.{index}', 0)
            output = f"{params['output']}/gazebo/{method}/{scenario}_{index}"
            command = [
                'python3', 'test_scripts/phase7_real_loop.py',
                '--scenario', scenario, '--task', 'large',
                '--output', output, '--max-steps', '24',
            ]
            entries.append({
                'method': method, 'scenario': scenario, 'episode_index': index,
                'seed': int(seed), 'command': command,
                'env': {'CUDA_VISIBLE_DEVICES': '1,2'},  # 0 号卡不用
                'output': output,
            })
    return entries


def main():
    parser = common.build_parser('E4.8 Gazebo 抽查调度骨架（默认只出计划）')
    parser.add_argument('--execute', action='store_true',
                        help='按计划顺序执行（正式抽查；冒烟不执行）')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.8')
    params['policy_names'] = METHODS
    entries = build_schedule(params)
    output = Path(params['output'])
    output.mkdir(parents=True, exist_ok=True)
    schedule = {
        'experiment': 'E4.8', 'methods': METHODS,
        'episodes_per_method': EPISODES_PER_METHOD,
        'gpu_policy': 'CUDA_VISIBLE_DEVICES=1,2（不用 0 号卡）',
        'gui': False, 'task': 'large', 'entries': entries,
        'note': '正式抽查由协调者启动；phase7_real_loop 为规则闭环回放',
    }
    (output/'schedule.json').write_text(
        json.dumps(schedule, ensure_ascii=False, indent=2, default=float))
    (output/'commands.txt').write_text('\n'.join(
        f"CUDA_VISIBLE_DEVICES=1,2 {' '.join(entry['command'])}"
        for entry in entries) + '\n')
    (output/'manifest.json').write_text(json.dumps(
        common.make_manifest('E4.8', params, []), ensure_ascii=False, indent=2,
        default=float))
    print(f"E4.8 计划: {len(entries)} 条 -> {output}/schedule.json")
    if args.execute:
        for entry in entries:
            env = {**os.environ, **entry['env']}
            result = subprocess.run(entry['command'], env=env)
            print(f"{entry['method']}/{entry['scenario']}_{entry['episode_index']}: "
                  f"exit={result.returncode}")
    else:
        print('未执行（默认只出计划）；--execute 才按计划调用 phase7_real_loop.py')


if __name__ == '__main__':
    main()
