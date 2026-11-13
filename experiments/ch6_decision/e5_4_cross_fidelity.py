#!/usr/bin/env python3
"""E5.4 跨保真度评估：L0 训练模型在 L0/L1/L2 上评估，报告排序保持性。

通过 test_scripts/phase7_evaluate_large.py 逐保真度调用（含 --include-reference
的 rule/random 基线），汇总各方法成功率并比较三档保真度的方法排序是否一致。
无 --checkpoint 时只产出可执行计划（schedule.json / commands.txt），不执行。
冒烟：每档 2 回合、顺序单进程；正式参数由协调者启动。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import common  # noqa: E402

FIDELITIES = ('L0', 'L1', 'L2')
METHODS = ('rule', 'random', 'drl')


def build_commands(params):
    """每保真度一条 phase7_evaluate_large 命令（顺序执行，单进程语义）。"""
    commands = []
    for fidelity in FIDELITIES:
        output = f"{params['output']}/evaluation_{fidelity}.json"
        command = [
            sys.executable, 'test_scripts/phase7_evaluate_large.py',
            '--checkpoint', str(params['checkpoint']),
            '--assets', str(params['assets']),
            '--output', output,
            '--episodes', str(params['episodes']),
            '--fidelity', fidelity, '--include-reference',
            '--max-steps', str(params['max_steps'])]
        commands.append({'fidelity': fidelity, 'command': command, 'output': output})
    return commands


def load_rates(path, methods=METHODS):
    """从评估 json 取各方法成功率（needs_work 口径，与训练聚合一致）。"""
    result = json.loads(Path(path).read_text())
    rates = {}
    for method in methods:
        key = 'drl' if method == 'drl' else method
        entry = result.get(result.get('algorithm') or key, result.get(key))
        if entry is None and method == 'drl':
            entry = result.get(result.get('algorithm', ''), None)
        if entry is not None:
            rates[method] = entry['summary']['needs_work']['success_rate']
    return rates


def ranking(rates):
    """按成功率降序的方法排序（None 视为最低并如实保留）。"""
    return [m for m, _ in sorted(rates.items(),
                                 key=lambda kv: (kv[1] is not None, kv[1] or 0.),
                                 reverse=True)]


def main():
    args = common.build_parser(__doc__).parse_args()
    params = common.resolve_params(args, 'E5.4')
    output = Path(params['output'])
    output.mkdir(parents=True, exist_ok=True)
    manifest = common.make_manifest('E5.4', params)
    if not params['checkpoint']:
        # 无检查点：只产出计划（正式训练完成后由协调者补跑）。
        entries = [{'fidelity': f, 'command': None} for f in FIDELITIES]
        common.write_json(output/'schedule.json', {
            'experiment': 'E5.4', 'fidelities': FIDELITIES,
            'note': 'no --checkpoint given; run after training to evaluate'})
        common.write_json(output/'manifest.json', manifest)
        common.write_json(output/'summary.json', {
            'experiment': 'E5.4', 'episodes': 0,
            'skipped': 'no --checkpoint given', 'entries': entries})
        print(f"E5.4 无检查点：计划 -> {output}/schedule.json（未执行）")
        return
    commands = build_commands(params)
    common.write_json(output/'schedule.json', {
        'experiment': 'E5.4', 'entries': commands,
        'gpu_policy': 'CUDA_VISIBLE_DEVICES=1,2（不用 0 号卡）'})
    (output/'commands.txt').write_text('\n'.join(
        f"CUDA_VISIBLE_DEVICES=1,2 {' '.join(e['command'])}" for e in commands) + '\n')
    rates_by_fidelity = {}
    for entry in commands:
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '1,2'}
        result = subprocess.run(entry['command'], env=env)
        if result.returncode != 0:
            raise RuntimeError(f"{entry['fidelity']} evaluation exited {result.returncode}")
        rates_by_fidelity[entry['fidelity']] = load_rates(entry['output'])
    rankings = {fidelity: ranking(rates) for fidelity, rates in rates_by_fidelity.items()}
    orders = [tuple(order) for order in rankings.values()]
    preserved = len(set(orders)) == 1
    rows = [{'episode': index, 'fidelity': fidelity, **rates}
            for index, (fidelity, rates) in enumerate(rates_by_fidelity.items())]
    from experiments.common.records import RunWriter
    with RunWriter(params['output'], 'E5.4', {**params, 'methods': list(METHODS)}) as writer:
        for row in rows:
            writer.write_episode(row)
        writer.finish([], extra={
            'success_rates': rates_by_fidelity,
            'rankings': rankings,
            'ranking_preserved': preserved,
            'note': '排序保持性如实记录；不预设 L0 训练模型在 L1/L2 的表现'})
    print(f"E5.4 完成: 排序保持 {preserved} -> {params['output']}/summary.json")
    for fidelity, order in rankings.items():
        print(f"  {fidelity}: {' > '.join(order)}")


if __name__ == '__main__':
    main()
