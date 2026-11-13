#!/usr/bin/env python3
"""E4.5 退化感知：full 与去掉退化感知的对比。

full_no_degradation 把预测 σ 的噪声膨胀因子固定为 1（σ 模型不随干扰调整）。
关注高干扰等级下的正确率与证据不足比例。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ARMS = ['full', 'full_no_degradation']
PAIRS = [('full', 'full_no_degradation')]


def main():
    parser = common.build_parser('E4.5 退化感知消融：full vs full_no_degradation')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.5')
    params['policy_names'] = ARMS
    factories = common.policy_factories_from(ARMS, params['stop_gain_min'])
    rows, summary, output = common.run_experiment(
        'E4.5', params, factories, pairs=PAIRS)
    ok, mismatches = common.verify_output(output)
    print(f"E4.5 完成: {len(rows)} 回合 -> {output}")
    print(f"配对检验: {summary['paired']}")
    print(f"episodes.jsonl 复算 summary 一致: {ok} {mismatches if not ok else ''}")


if __name__ == '__main__':
    main()
