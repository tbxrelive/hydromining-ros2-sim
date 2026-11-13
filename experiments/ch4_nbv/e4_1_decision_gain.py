#!/usr/bin/env python3
"""E4.1 判决导向增益：decision_gain 与 volume_ig 同预算对比。

对照口径：同一视点预算、同一缓存快照，只换打分函数（判决歧义减量 vs σ 改善）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ARMS = ['decision_gain', 'volume_ig']
PAIRS = [('decision_gain', 'volume_ig')]


def main():
    parser = common.build_parser('E4.1 判决导向增益 vs 体积 σ 改善')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.1')
    params['policy_names'] = ARMS
    factories = common.policy_factories_from(ARMS, params['stop_gain_min'])
    rows, summary, output = common.run_experiment(
        'E4.1', params, factories, pairs=PAIRS)
    ok, mismatches = common.verify_output(output)
    print(f"E4.1 完成: {len(rows)} 回合 -> {output}")
    print(f"配对检验: {summary['paired']}")
    print(f"episodes.jsonl 复算 summary 一致: {ok} {mismatches if not ok else ''}")


if __name__ == '__main__':
    main()
