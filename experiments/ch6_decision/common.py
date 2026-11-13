"""ch6 决策实验共用 CLI 与记录工具（阶段 6，E5.x）。

保持与 experiments/ch4_nbv/common.py 相同的参数语义（--smoke / --config /
--output），但不依赖 ch4 模块（那边导入 NBV 相关重依赖）。
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def build_parser(description):
    """ch6 入口共用参数：冒烟、输出、回合数、种子、配置与检查点。"""
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--smoke', action='store_true', help='冒烟：≤2 回合/≤100 步，单进程')
    parser.add_argument('--output', default=None, help='结果目录（默认 results/thesis/<实验号>/<run>）')
    parser.add_argument('--episodes', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--config', default=None, help='实验配置 yaml')
    parser.add_argument('--assets', default=None, help='墙面网格目录（可选）')
    parser.add_argument('--checkpoint', default=None, help='训练产物目录（可选）')
    return parser


def resolve_params(args, experiment):
    """合并 configs/experiments/<实验号>.yaml、--smoke 覆盖与命令行覆盖。"""
    config_path = Path(args.config) if args.config else ROOT/f'configs/experiments/{experiment}.yaml'
    cfg = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    if args.smoke:
        cfg = {**cfg, **(cfg.get('smoke') or {})}
    def pick(name, cast, fallback):
        value = getattr(args, name.replace('-', '_'), None)
        if value is not None:
            return cast(value)
        value = cfg.get(name, fallback)
        return fallback if value is None else cast(value)
    run_id = 'smoke' if args.smoke else time.strftime('run_%Y%m%d_%H%M%S')
    output = args.output or cfg.get('output') or f'results/thesis/{experiment}/{run_id}'
    return {
        'experiment': experiment,
        'output': str(output),
        'episodes': int(pick('episodes', int, 3 if args.smoke else 12)),
        'max_steps': int(pick('max_steps', int, 30)),
        'seed': int(pick('seed', int, 0)),
        'assets': pick('assets', str, str(ROOT/'results/thesis/E2.5/assets')),
        'checkpoint': pick('checkpoint', str, None),
        'smoke': bool(args.smoke),
        'config_path': str(config_path),
    }


def make_manifest(experiment, params):
    """manifest：命令、配置、种子、代码哈希、git 提交（结果可复现）。"""
    code_files = [Path(__file__)]
    script = Path(sys.argv[0]).resolve()
    if script.exists():
        code_files.append(script)
    if params.get('config_path') and Path(params['config_path']).exists():
        code_files.append(Path(params['config_path']))
    digest = hashlib.sha256()
    for path in code_files:
        digest.update(path.name.encode('utf-8'))
        digest.update(path.read_bytes())
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    return {
        'experiment': experiment, 'command': sys.argv,
        'created_unix': time.time(), 'git_commit': commit,
        'code_sha256': digest.hexdigest(), 'seed': params['seed'],
        'config': {key: value for key, value in params.items()
                   if key in ('episodes', 'max_steps', 'smoke', 'checkpoint', 'assets')},
    }


def write_json(path, payload):
    """原子写 JSON（结果文件不允许半个）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float))
