#!/usr/bin/env bash
# E5.1-v2 重训：奖励尺度重标定 + 规则示范 + 更长训练，在 L0 上重训并评估。
#
# 用法：
#   bash scripts/run_e5_1_v2.sh [步数=100000] [并发作业=1] [环境数=4]
#
# 并行上限：并发作业 × 环境数 ≤ 10（项目约定，见 AGENTS.md）。
# 0 号显卡不参与计算；每个作业用独立的 CUDA_VISIBLE_DEVICES。
#
# 产物：
#   results/phase7_training_v2/{algo}/seed_{n}/          训练检查点
#   results/phase7_training_v2/{algo}/seed_{n}/evaluation_L0.json   评估（含规则/随机对照）
#   results/phase7_training_v2/demonstrations.{npz,json} 规则示范（25% 回放比例）
set -euo pipefail
cd "$(dirname "$0")/.."

STEPS=${1:-100000}
JOBS=${2:-1}
ENVS=${3:-4}
ASSETS=results/phase7_training/assets
OUT=results/phase7_training_v2
PY=.venv_rl/bin/python
DEMO="$OUT/demonstrations.npz"

if [ ! -d "$ASSETS" ]; then
  echo "缺墙面资产目录 $ASSETS" >&2
  exit 1
fi

mkdir -p "$OUT" logs

# 1) 规则示范（奖励口径必须与在线训练一致，否则 critic 学错尺度）
if [ ! -f "$DEMO" ]; then
  echo "[$(date +%H:%M:%S)] 收集规则示范"
  nice -n 10 "$PY" test_scripts/phase7_train_large.py \
    --collect-demo --assets "$ASSETS" --output "$DEMO" \
    --demo-episodes 24 --seed 0 --reward e5-v2 > logs/e5_1_v2_demo.log 2>&1
fi

# 2) 训练 + 评估
run_one() {
  # $1=算法 $2=种子 $3=GPU
  local algo=$1 seed=$2 gpu=$3
  local dest="$OUT/$algo/seed_$seed"
  local log="logs/e5_1_v2_${algo}_seed${seed}.log"
  echo "[$(date +%H:%M:%S)] 开始 $algo seed=$seed gpu=$gpu"
  local extra=()
  case "$algo" in
    ddpg_demo) extra=(--demo-path "$DEMO" --demo-fraction .25 --bc-updates 1000) ;;
    residual)  extra=(--algorithm td3 --residual --duv-limit .05 --dduration-limit 2.) ;;
  esac
  local name=$algo
  [ "$algo" = residual ] && name=residual
  CUDA_VISIBLE_DEVICES=$gpu nice -n 10 "$PY" test_scripts/phase7_train_large.py \
    --algorithm "$( [ "$algo" = residual ] && echo td3 || echo "$algo" )" \
    --seed "$seed" --assets "$ASSETS" --output "$dest" \
    --timesteps "$STEPS" --schedule-steps "$STEPS" --num-envs "$ENVS" \
    --reward e5-v2 --learning-starts 5000 --action-noise 0.4 \
    --actor-lr 3e-4 --buffer-size 100000 --net-arch 256,256 --device cuda:0 \
    "${extra[@]}" > "$log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu nice -n 10 "$PY" test_scripts/phase7_evaluate_large.py \
    --checkpoint "$dest" --assets "$ASSETS" --output "$dest/evaluation_L0.json" \
    --include-reference >> "$log" 2>&1
  echo "[$(date +%H:%M:%S)] 完成 $algo seed=$seed"
}

QUEUE=()
# E5.1-v2 实测：DDPG/TD3 的 Actor 在这套 3756 维观测上必然饱和到动作边界
# （与观测无关），SAC 的熵正则不塌缩，所以队列以 SAC 为主，另两种作对照。
for algo in sac sac_residual ddpg_demo td3; do
  for seed in 0 1 2; do
    QUEUE+=("$algo $seed")
  done
done

active=0
gpu=1
for item in "${QUEUE[@]}"; do
  read -r algo seed <<< "$item"
  run_one "$algo" "$seed" "$gpu" &
  active=$((active+1))
  gpu=$((gpu % 3 + 1))
  if [ "$active" -ge "$JOBS" ]; then
    wait -n
    active=$((active-1))
  fi
done
wait
echo "全部完成：$OUT"
