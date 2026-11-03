# ch3_perception — 阶段 3 实验索引

阶段 3（论文 A 前半）：干扰环境下的感知与效果评估。所有实验走 L2 全管线
（合成传感器快照 + `PerceptionSession`），真值来自替身网格光线求交。

## 实验与命令

| 实验 | 脚本 | 命令 | 输出 |
|---|---|---|---|
| E3.0 拟合（验证集） | `e3_0_sigma_calibration.py` | `--phase collect` | `results/thesis/E3.0/fit/` |
| E3.0 拟合（求出 σ 倍率） | 同上 | `--phase fit` | `results/thesis/E3.0/calibration.json` |
| E3.0 独立验收（测试集） | 同上 | `--phase accept` | `results/thesis/E3.0/summary.json` |
| E3.1 重建精度 | `e3_1_reconstruction_accuracy.py` | 无参数（默认测试集、四等级、两档） | `results/thesis/E3.1/collect/` |
| E3.2 消融与基线 | `e3_2_ablation.py` | 无参数（读 E3.0 校准表） | `results/thesis/E3.2/collect/` |
| E3.3 判决可靠性 | `e3_3_verdict_reliability.py` | 无参数（复用 E3.1/E3.2 记录） | `results/thesis/E3.3/` |

执行顺序：E3.1 采集（同时可跑 E3.0 `collect`）→ E3.0 `fit` → E3.0 `accept`
→ E3.2 → E3.3。

## 共用执行器（`experiments/common/perception_eval.py`）

- **断面构造**：真值缺口贪心喷射，目标 5.5 cm（1.1×required）、区域 97%；
  只构造状态，不进感知。三断面 phi 缓存在 `results/thesis/E3.cache/<split>/`，
  E3.1 与 E3.2 共用。
- **干扰**：`level.visibility_m` 与 `noise_scale × gear` 作为观测条件，
  与几何无关；同一断面在不同条件下只重做观测。
- **真值口径**：0.005 m 网格求差，`block_mean` 2×2 降到 0.01 m 感知网格。
- **落盘**：`rows.jsonl` 断面摘要；`cells/*.npz` 逐格 δ̂、σ、valid、真值、
  任务区域与面积权重（会话坐标系），供 E3.0 拟合/验收与 E3.3 离线复算。

## 注意

- `episodes.jsonl`、`rows.jsonl`、`cells/*.npz`、`assets/` 都不进 git。
- L2 单发喷射约 15–45 s、一个工况约 50 发，正式运行用 `--workers 6` 并行；
  冒烟用 `--smoke` 或 `--limit 2`。
- 不改 `configs/sim_v1.lock.json` 里的任何文件；E3 的感知改动全部默认中性。
