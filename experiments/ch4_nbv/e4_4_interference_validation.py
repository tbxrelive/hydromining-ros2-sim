#!/usr/bin/env python3
"""E4.4 干扰—有效回波验证：逐视点预测有效回波比例 vs Gazebo 实测。

预测量从缓存快照直接统计（可观测量）：
- depth 通道 = 有限深度像素比例（3 帧平均）；
- lidar 通道 = 每帧回波点数（渲染器不暴露射线级分母，如实记录点数而非比例）。

Gazebo 实测列（gazebo_measured）目前**没有实测数据**：验证对象需待 E4.3
（顺序停止）后定（E2.3e 实测粒子层最强受扰 2.52%），此处如实输出
'待 E4.3 后定' 占位，绝不伪造实测值。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NOTE = '待 E4.3 后定：验证对象与实测采样在顺序停止实验后确定；无实测数据'


def echo_rows(params):
    """逐（工况 × 条件 × 断面 × 视点）统计预测有效回波。"""
    common._bootstrap({**params, 'policy_factories': []})
    from experiments.common.splits import scenarios as split_scenarios
    rows = []
    for scenario in split_scenarios(params['split'])[:params['limit']]:
        for level in params['levels']:
            for lighting in params['lighting']:
                for gear in params['gears']:
                    condition = common._task_condition(
                        (scenario.name, scenario.family, level, lighting, gear))
                    for label, section in condition['sections'].items():
                        for view, snapshots in section['snapshots'].items():
                            depth_fractions = [float(np.isfinite(s['depth']).mean())
                                               for s in snapshots]
                            lidar_counts = [int(np.asarray(s['lidar_local']).shape[0])
                                            for s in snapshots]
                            rows.append({
                                'experiment': 'E4.4', 'scenario': scenario.name,
                                'family': scenario.family, 'wall':
                                common.scenario_wall_seed(params['split'], scenario.name),
                                'level': level, 'lighting': lighting,
                                'noise_gear': float(gear), 'section': label, 'view': view,
                                'predicted_valid_echo_fraction':
                                    float(np.mean(depth_fractions)),
                                'lidar_returns_per_frame':
                                    float(np.mean(lidar_counts)),
                                'gazebo_measured': None,
                            })
    return rows


def main():
    parser = common.build_parser('E4.4 预测有效回波比例 vs Gazebo 实测（占位）')
    args = parser.parse_args()
    params = common.resolve_params(args, 'E4.4')
    params['policy_names'] = []
    rows = echo_rows(params)
    output = Path(params['output'])
    output.mkdir(parents=True, exist_ok=True)
    with open(output/'episodes.jsonl', 'w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
    by_condition = {}
    for row in rows:
        key = f"{row['level']}_{row['lighting']}_{row['noise_gear']:g}"
        by_condition.setdefault(key, []).append(row['predicted_valid_echo_fraction'])
    summary = {
        'status': NOTE, 'rows': len(rows),
        'by_condition': {key: {'mean_predicted_valid_echo_fraction': float(np.mean(v)),
                               'n': len(v)} for key, v in sorted(by_condition.items())},
        'gazebo_measured_available': False,
    }
    (output/'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    (output/'manifest.json').write_text(json.dumps(
        common.make_manifest('E4.4', params, rows), ensure_ascii=False, indent=2,
        default=float))
    print(f"E4.4 完成: {len(rows)} 行 -> {output}")
    print(f"status: {NOTE}")


if __name__ == '__main__':
    main()
