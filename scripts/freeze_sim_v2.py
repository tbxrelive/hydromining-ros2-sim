"""冻结仿真基准 v2：生成 configs/sim_v2.lock.json（E3-v2 修订计划 3.6 节）。

sim-v2 在 sim-v1b 基础上包含：传感器模型 v2（相机退化/低光照、Livox Mid-70 级
非重复扫描 LiDAR、在线退化特征）、动态水雾、Level Set 提速（数值等价）与
验证集扩充。锁定集合与 v1 相同；改动任一文件都必须升版本号并重记规则基线。

命令：
    python scripts/freeze_sim_v2.py            # 写入/更新锁文件
    python scripts/freeze_sim_v2.py --check    # 只检查，不写
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT))

from freeze_sim_v1 import LOCKED_FILES, digest  # noqa: E402

LOCK = ROOT/'configs/sim_v2.lock.json'
VERSION = 'sim-v2'


def build():
    """构造锁文件内容。"""
    return {'version': VERSION,
            'frozen_at': '2026-11-03',
            'supersedes': 'sim-v1b',
            'note': '传感器模型 v2 + 动态水雾 + Level Set 提速（数值等价）+ 验证集 ≥30 工况；'
                    '破煤核物理不变',
            'files': {path: digest(path) for path in LOCKED_FILES}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    current = build()
    missing = [path for path in LOCKED_FILES if not (ROOT/path).exists()]
    if missing:
        raise SystemExit(f'缺少待冻结的文件：{missing}')
    if args.check:
        if not LOCK.exists():
            raise SystemExit('锁文件不存在，先运行 scripts/freeze_sim_v2.py')
        expected = json.loads(LOCK.read_text())
        changed = {path: (expected['files'].get(path), value)
                   for path, value in current['files'].items()
                   if expected['files'].get(path) != value}
        if changed:
            for path, (old, new) in changed.items():
                print(f'已变化: {path}\n  旧 {old}\n  新 {new}')
            raise SystemExit('仿真基准已被修改；请升版本号并重新记录规则基线')
        print(f"{current['version']} 未变化（{len(current['files'])} 个文件）")
        return
    LOCK.write_text(json.dumps(current, indent=2, ensure_ascii=False))
    print(f"写入 {LOCK}（{len(current['files'])} 个文件）")


if __name__ == '__main__':
    sys.exit(main())
