"""E6.3 GUI 演示：调用现有 run_gui_demo.sh 并归档截图/录像，供人工目视验收。

运行：
    python experiments/ch6_closed_loop/e6_3_gui_demo.py --execute
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(ROOT / 'results/thesis/E6.3/demo'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    command = (f'./scripts/run_gui_demo.sh --output {output}')
    (output / 'schedule.json').write_text(json.dumps({
        'experiment': 'E6.3 GUI 演示', 'command': command,
        'acceptance': '人工目视验收；确认喷射、补看、收尾与截图完整',
        'executed': bool(args.execute)}, indent=2, ensure_ascii=False))
    if args.execute:
        code = subprocess.call(command, shell=True, cwd=str(ROOT))
        print(f'run_gui_demo.sh exit={code}')
    else:
        print(f'调度已写入 {output}/schedule.json')


if __name__ == '__main__':
    main()
