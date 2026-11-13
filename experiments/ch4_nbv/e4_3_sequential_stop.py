#!/usr/bin/env python3
"""E4.3 顺序停止：加入顺序停止判据前后的对比。

full（含顺序停止）vs full_no_stop（用满预算）。关注：平均视点数下降，
误达率与证据不足比例不升。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ARMS = ['full', 'full_no_stop']
PAIRS = [('full', 'full_no_stop')]


def main():
    parser = common.build_parser('E4.3 顺序停止消融：full vs full_no_stop')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.3')
    params['policy_names'] = ARMS
    factories = common.policy_factories_from(ARMS, params['stop_gain_min'])
    rows, summary, output = common.run_experiment(
        'E4.3', params, factories, pairs=PAIRS)
    ok, mismatches = common.verify_output(output)
    print(f"E4.3 完成: {len(rows)} 回合 -> {output}")
    print(f"配对检验: {summary['paired']}")
    print(f"episodes.jsonl 复算 summary 一致: {ok} {mismatches if not ok else ''}")


if __name__ == '__main__':
    main()
