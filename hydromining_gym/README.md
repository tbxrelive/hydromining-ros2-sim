# `hydromining_gym` — Headless Fast Gymnasium Environment & Programmatic Baselines

A lightweight, pure-Python **Gymnasium** environment and benchmark suite for hydraulic coal mining control and reinforcement learning research, decoupled from ROS 2 / Gazebo rendering for rapid prototyping and unit testing.

## Included Modules

- `wall/` & `waterjet/`: Headless coal-wall heightfield/volume model, water-jet erosion kernel, and block detachment mechanics.
- `work/fast_env.py`: Standard `gymnasium.Env` (`FastMiningEnv`) with deterministic seeding and configurable task geometry.
- `work/wall_pool.py`: Disk-backed procedural coal-wall pool for fast episode resets.
- `work/baselines.py`: Programmatic control baselines (fixed serpentine scan and closed-loop depth-sensing control).
- `eval/metrics.py`: Unified metric calculation (target-band coverage, under/over-cut rates, protection-zone safety, spray time/volume).
- `configs/`: YAML configurations for environment, task bounds, wall generation, and baselines.
- `tests/`: Unit test suite covering erosion kernel, detachment, metrics, wall pool, Gymnasium environment, and baselines.

## Quick Start

```bash
cd hydromining_gym
pip install -r requirements.txt
pytest
```

```python
from work.fast_env import FastMiningEnv

env = FastMiningEnv()
obs, info = env.reset(seed=42)
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
```
