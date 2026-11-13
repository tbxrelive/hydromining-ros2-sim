#!/usr/bin/env bash
# Explicit USER-RUN long experiments. This script is never launched by acceptance.
# E5.1 用法示例（正式训练由协调者启动，GPU 1–3，0 号卡不用）：
#   scripts/run_phase7_training.sh --algorithms ddpg,td3,sac --seeds 3 \
#       --timesteps 50000 --reward e5 --output results/phase7_training
# 断点恢复：同一 --output 再次运行即按 manifest/metadata 自动续训；
# 每作业日志在 <output>/logs/，训练由 phase7_training_jobs.py 调度。
set -euo pipefail
workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$workspace_dir"
set +u
source setup_env.sh
set -u
[[ -x .venv_rl/bin/python ]] || { echo 'Run scripts/setup_cuda_training.sh first' >&2; exit 1; }
exec .venv_rl/bin/python test_scripts/phase7_training_jobs.py "$@"
