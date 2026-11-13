#!/usr/bin/env python3
"""E4.2 运动代价：加入运动代价前后的视点选择对比。

decision_gain（纯增益）vs decision_gain_motion（增益/运动时间），同一预算。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ARMS = ['decision_gain', 'decision_gain_motion']
PAIRS = [('decision_gain_motion', 'decision_gain')]


def main():
    parser = common.build_parser('E4.2 运动代价消融：增益 vs 增益/运动时间')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.2')
    params['policy_names'] = ARMS
    factories = common.policy_factories_from(ARMS, params['stop_gain_min'])
    rows, summary, output = common.run_experiment(
        'E4.2', params, factories, pairs=PAIRS)
    ok, mismatches = common.verify_output(output)
    print(f"E4.2 完成: {len(rows)} 回合 -> {output}")
    print(f"配对检验: {summary['paired']}")
    print(f"episodes.jsonl 复算 summary 一致: {ok} {mismatches if not ok else ''}")


if __name__ == '__main__':
    main()
