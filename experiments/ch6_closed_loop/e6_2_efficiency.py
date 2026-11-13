"""E6.2 效率分析与整墙外推：读取 E6.1 的三组回合摘要。

输出每组的成功率、单区域耗时/耗水，以及按面积（任务圆 0.45 m² 口径沿用
真机脚本）外推的整墙估计；耗水从 spray 记录累计。

运行：
    python experiments/ch6_closed_loop/e6_2_efficiency.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.common.stats import summarize, wilson_ci  # noqa: E402

WALL_AREA_M2 = 9.0     # 整墙面积（与 phase7_real_loop 的 whole_wall_estimate 同口径）
REGION_AREA_M2 = 0.45  # 单任务区面积


def load_rounds(root):
    rows = []
    for path in sorted(Path(root).glob('*/summary.json')):
        try:
            data = json.loads(path.read_text())
        except Exception:  # noqa: BLE001
            continue
        method = data.get('nbv_mode') or path.parent.name.rsplit('_', 1)[0]
        method = {'ours': 'ours', 'volume': 'volume_rules',
                  'fixed': 'fixed_rules'}.get(method, method)
        steps = data.get('steps') or data.get('step_log') or []
        if isinstance(steps, int):
            n_steps = steps
            duration = 0.
        else:
            n_steps = len(steps)
            duration = sum(float(step.get('duration_s', 0.)) for step in steps)
        if not duration:
            duration = float(data.get('wall_time_s', 0.)
                             or data.get('episode_wall_s', 0.) or 0.)
        rows.append({'method': method, 'passed': bool(data.get('passed')),
                     'duration_s': duration,
                     'sprays': int(data.get('sprays', n_steps))})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=str(ROOT / 'results/thesis/E6.1/run'))
    parser.add_argument('--output', default=str(ROOT / 'results/thesis/E6.2/run'))
    args = parser.parse_args()
    rows = load_rounds(args.input)
    groups = {}
    for row in rows:
        groups.setdefault(row['method'], []).append(row)
    summary = {'experiment': 'E6.2 效率分析', 'input': args.input,
               'wall_area_m2': WALL_AREA_M2, 'region_area_m2': REGION_AREA_M2,
               'groups': {}}
    for method, items in sorted(groups.items()):
        passed = int(sum(item['passed'] for item in items))
        single = float(np.mean([item['duration_s'] for item in items])) if items else 0.
        summary['groups'][method] = {
            'rounds': len(items),
            'success_rate': passed / max(len(items), 1),
            'success_ci': wilson_ci(passed, len(items)),
            'single_region_duration_s': single,
            'whole_wall_duration_s': (single * WALL_AREA_M2 / REGION_AREA_M2
                                      if single else None),
            'sprays_mean': float(np.mean([item['sprays'] for item in items]))
            if items else None,
        }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2,
                                                    ensure_ascii=False))
    print(json.dumps(summary['groups'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
