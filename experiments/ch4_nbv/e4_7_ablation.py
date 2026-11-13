#!/usr/bin/env python3
"""E4.7 组件消融：full 依次去掉 判决加权/退化/运动代价/顺序停止。

消融臂：full_no_decision（换 volume 增益）/ full_no_degradation /
full_no_motion / full_no_stop，均与 full 配对。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ARMS = ['full', 'full_no_decision', 'full_no_degradation', 'full_no_motion',
        'full_no_stop']
PAIRS = [('full', 'full_no_decision'), ('full', 'full_no_degradation'),
         ('full', 'full_no_motion'), ('full', 'full_no_stop')]


def main():
    parser = common.build_parser('E4.7 full 组件消融（判决加权/退化/运动/停止）')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.7')
    params['policy_names'] = ARMS
    factories = common.policy_factories_from(ARMS, params['stop_gain_min'])
    rows, summary, output = common.run_experiment(
        'E4.7', params, factories, pairs=PAIRS)
    ok, mismatches = common.verify_output(output)
    print(f"E4.7 完成: {len(rows)} 回合 -> {output}")
    print(f"配对检验: {list(summary['paired'])}")
    print(f"episodes.jsonl 复算 summary 一致: {ok} {mismatches if not ok else ''}")


if __name__ == '__main__':
    main()
