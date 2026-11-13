#!/usr/bin/env python3
"""E4.0 可行性验证：NBV 补看能否显著改善判决（上界对照 gate）。

三臂：fixed（只看初始视点）/ volume_ig（σ 改善 NBV）/ oracle_upper（真值上界，
只作对照、不参与方法比较）。关卡判据（不放宽）：
  上界与 fixed 的判决正确率差 ≥ 10 个百分点，或所需视点数差 ≥ 30%。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ARMS = ['fixed', 'volume_ig', 'oracle_upper']
PAIRS = [('oracle_upper', 'fixed'), ('volume_ig', 'fixed')]


def gate(summary, rows):
    """计算 E4.0 关卡：正确率差（百分点）与所需视点数差（比例）。"""
    fixed = summary['by_policy'].get('fixed', {})
    oracle = summary['by_policy'].get('oracle_upper', {})
    acc_fixed = (fixed.get('accuracy') or {}).get('rate')
    acc_oracle = (oracle.get('accuracy') or {}).get('rate')
    views_fixed = fixed.get('views_to_correct_mean')
    views_oracle = oracle.get('views_to_correct_mean')
    acc_gap_pp = None
    if acc_fixed is not None and acc_oracle is not None:
        acc_gap_pp = 100.*(acc_oracle - acc_fixed)
    views_gap = None
    if views_fixed and views_oracle is not None:
        views_gap = (views_fixed - views_oracle)/views_fixed
    passed = bool((acc_gap_pp is not None and acc_gap_pp >= 10.) or
                  (views_gap is not None and views_gap >= .30))
    summary['gate'] = {
        'criterion': 'acc_gap_pp>=10 或 views_gap>=0.30',
        'acc_gap_pp': acc_gap_pp, 'views_gap': views_gap,
        'gate_pass': passed,
    }
    return summary


def main():
    parser = common.build_parser(
        'E4.0 可行性验证：fixed / volume_ig / oracle_upper，含 gate 判定')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.0')
    params['policy_names'] = ARMS
    factories = common.policy_factories_from(ARMS, params['stop_gain_min'])
    rows, summary, output = common.run_experiment(
        'E4.0', params, factories, pairs=PAIRS, postprocess=gate)
    ok, mismatches = common.verify_output(output)
    print(f"E4.0 完成: {len(rows)} 回合 -> {output}")
    print(f"gate: {summary['gate']}")
    print(f"episodes.jsonl 复算 summary 一致: {ok} {mismatches if not ok else ''}")


if __name__ == '__main__':
    main()
