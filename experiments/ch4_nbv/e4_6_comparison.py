#!/usr/bin/env python3
"""E4.6 方法总对比：fixed/random/volume_ig/volume_ig_motion/full × 干扰等级。

分组统计见 summary 的 by_policy 与 by_policy_level；配对检验覆盖
fixed→volume_ig→full 的递进链。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ARMS = ['fixed', 'random', 'volume_ig', 'volume_ig_motion', 'full']
PAIRS = [('volume_ig', 'fixed'), ('full', 'volume_ig'),
         ('full', 'volume_ig_motion'), ('full', 'random')]


def main():
    parser = common.build_parser('E4.6 方法 × 干扰等级总对比')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.6')
    params['policy_names'] = ARMS
    factories = common.policy_factories_from(ARMS, params['stop_gain_min'])
    rows, summary, output = common.run_experiment(
        'E4.6', params, factories, pairs=PAIRS)
    ok, mismatches = common.verify_output(output)
    print(f"E4.6 完成: {len(rows)} 回合 -> {output}")
    print(f"分组: {list(summary['by_policy'])} / {list(summary['by_policy_level'])}")
    print(f"episodes.jsonl 复算 summary 一致: {ok} {mismatches if not ok else ''}")


if __name__ == '__main__':
    main()
